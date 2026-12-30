//! Explicit thread-local capabilities. No fallback to cwd, environment or process argv.
use super::{error, MAX_DEPTH, MAX_STEPS};
use crate::frontend::{Error, Program, Span, COLLECTION_LIMIT};
use std::{
    cell::RefCell,
    fs::File,
    io::{Read, Write},
    path::Path,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::Instant,
};

static NEXT_CAP_ID: AtomicU64 = AtomicU64::new(1);

/// Explicit per-operation allowlist for a scoped host capability token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostApiPermissions {
    pub allow_read: bool,
    pub allow_write: bool,
    pub allow_exists: bool,
    pub allow_remove: bool,
    pub allow_mkdir: bool,
    pub max_file_bytes: usize,
}

impl Default for HostApiPermissions {
    fn default() -> Self {
        Self {
            allow_read: true,
            allow_write: false,
            allow_exists: true,
            allow_remove: false,
            allow_mkdir: false,
            max_file_bytes: COLLECTION_LIMIT,
        }
    }
}

impl HostApiPermissions {
    pub fn read_write(max_file_bytes: usize) -> Self {
        Self {
            allow_read: true,
            allow_write: true,
            allow_exists: true,
            allow_remove: true,
            allow_mkdir: true,
            max_file_bytes,
        }
    }
}

struct CapabilityInner {
    id: u64,
    vm_id: u64,
    permissions: HostApiPermissions,
    expires_at: Option<Instant>,
    revoked: AtomicBool,
    root: Option<File>,
}

/// Thread-safe, revocable, expiring, VM-scoped host capability token (VXN-073).
#[derive(Clone)]
pub struct CapabilityToken(Arc<CapabilityInner>);

impl CapabilityToken {
    /// Mint a capability scoped to `vm_id`, `path`, `permissions`, and optional expiry.
    /// Fails closed on unsupported platforms or invalid directories.
    pub fn new(
        vm_id: u64,
        path: &Path,
        permissions: HostApiPermissions,
        expires_at: Option<Instant>,
    ) -> Result<Self, Error> {
        let root = platform::directory(path).map_err(|_| {
            error(
                &Span::default(),
                "E_CAPABILITY",
                "capability directory denied",
            )
        })?;
        Ok(Self(Arc::new(CapabilityInner {
            id: NEXT_CAP_ID.fetch_add(1, Ordering::Relaxed),
            vm_id,
            permissions,
            expires_at,
            revoked: AtomicBool::new(false),
            root: Some(root),
        })))
    }

    pub fn id(&self) -> u64 {
        self.0.id
    }

    pub fn vm_id(&self) -> u64 {
        self.0.vm_id
    }

    pub fn permissions(&self) -> HostApiPermissions {
        self.0.permissions
    }

    /// Immediately revoke this token across all threads.
    pub fn revoke(&self) {
        self.0.revoked.store(true, Ordering::SeqCst);
    }

    pub fn is_valid(&self, expected_vm: Option<u64>) -> bool {
        if self.0.revoked.load(Ordering::SeqCst) {
            return false;
        }
        if let Some(exp) = self.0.expires_at {
            if Instant::now() >= exp {
                return false;
            }
        }
        if let Some(vm) = expected_vm {
            if self.0.vm_id != vm {
                return false;
            }
        }
        self.0.root.is_some()
    }
}

/// Explicit resource budget for running the self-hosted compiler via `mn bootstrap`.
/// Default sandbox limits (`COLLECTION_LIMIT`, `MAX_STEPS`, `MAX_DEPTH`) remain
/// unchanged for all other entry points.
#[derive(Clone, Copy, Debug)]
pub struct BootstrapBudget {
    pub max_collection: usize,
    pub max_file_bytes: usize,
    pub max_steps: usize,
    pub max_depth: usize,
}

impl Default for BootstrapBudget {
    fn default() -> Self {
        Self {
            max_collection: 8 * 1024 * 1024,
            max_file_bytes: 32 * 1024 * 1024,
            max_steps: 2_000_000_000,
            max_depth: 1024,
        }
    }
}

struct BootstrapState {
    root: File,
    budget: BootstrapBudget,
}

thread_local! {
 static ROOT: RefCell<Option<File>> = const { RefCell::new(None) };
 static CAPABILITY: RefCell<Option<(u64, CapabilityToken)>> = const { RefCell::new(None) };
 static BOOTSTRAP: RefCell<Option<BootstrapState>> = const { RefCell::new(None) };
 static ARGS: RefCell<Rc<Vec<u8>>> = RefCell::default();
}

/// Execute `run` with a scoped, revocable, expiring capability bound strictly to `vm_id`.
/// The previous capability slot is unconditionally restored on return or panic (RAII).
pub fn with_capability<T>(
    vm_id: u64,
    token: &CapabilityToken,
    run: impl FnOnce() -> Result<T, Error>,
) -> Result<T, Error> {
    if !token.is_valid(Some(vm_id)) {
        return Err(error(
            &Span::default(),
            "E_CAPABILITY",
            "capability revoked, expired, or bound to another VM",
        ));
    }
    struct RestoreCap(Option<(u64, CapabilityToken)>);
    impl Drop for RestoreCap {
        fn drop(&mut self) {
            CAPABILITY.set(self.0.take());
        }
    }
    let _guard = RestoreCap(CAPABILITY.replace(Some((vm_id, token.clone()))));
    run()
}

pub(crate) fn active_collection_limit() -> usize {
    BOOTSTRAP.with_borrow(|b| {
        b.as_ref()
            .map_or(COLLECTION_LIMIT, |s| s.budget.max_collection)
    })
}

pub(crate) fn active_max_file_bytes() -> usize {
    if let Some(limit) =
        CAPABILITY.with_borrow(|c| c.as_ref().map(|(_, t)| t.0.permissions.max_file_bytes))
    {
        return limit;
    }
    BOOTSTRAP.with_borrow(|b| {
        b.as_ref()
            .map_or(COLLECTION_LIMIT, |s| s.budget.max_file_bytes)
    })
}

pub(crate) fn active_max_steps() -> usize {
    BOOTSTRAP.with_borrow(|b| b.as_ref().map_or(MAX_STEPS, |s| s.budget.max_steps))
}

pub(crate) fn active_max_depth() -> usize {
    BOOTSTRAP.with_borrow(|b| b.as_ref().map_or(MAX_DEPTH, |s| s.budget.max_depth))
}

pub(crate) fn is_bootstrap() -> bool {
    BOOTSTRAP.with_borrow(Option::is_some)
}

/// Grant this thread access to single regular filenames until revoked or replaced.
/// `import std::io as io;` names the operations but does not grant access.
/// Reads and writes are limited to 4096 bytes. Revoke before reusing a worker
/// thread for a different principal.
/// An invalid grant revokes prior access. Unsupported platforms fail closed.
pub fn set_host_directory(path: &Path) {
    ROOT.set(platform::directory(path).ok());
}
/// Revoke the current thread's directory grant.
pub fn clear_host_directory() {
    ROOT.set(None);
}
pub(super) fn args() -> Rc<Vec<u8>> {
    ARGS.with_borrow(Rc::clone)
}
/// Provide newline-separated UTF-8 arguments only for this invocation.
pub fn run_with_args(program: &Program, argv: &[String]) -> Result<String, Error> {
    with_args(argv, || super::run(program))
}

/// Execute a validated program with a pinned workspace root and explicit bootstrap budget.
pub fn run_bootstrap(
    program: &Program,
    workspace_root: &Path,
    argv: &[String],
    budget: BootstrapBudget,
) -> Result<String, Error> {
    let checked = super::validate(program)?;
    with_bootstrap(workspace_root, argv, budget, || {
        let mir = checked.mir()?;
        let executable = mir.compile(true)?;
        executable.run_bootstrap_inner(budget)
    })
}

pub(super) fn with_bootstrap(
    workspace_root: &Path,
    argv: &[String],
    budget: BootstrapBudget,
    run: impl FnOnce() -> Result<String, Error>,
) -> Result<String, Error> {
    let span = Span::default();
    let root = platform::directory(workspace_root)
        .map_err(|_| error(&span, "E_IO", "bootstrap workspace root unavailable"))?;
    struct RestoreBoot(Option<BootstrapState>);
    impl Drop for RestoreBoot {
        fn drop(&mut self) {
            BOOTSTRAP.set(self.0.take());
        }
    }
    let _restore_boot = RestoreBoot(BOOTSTRAP.replace(Some(BootstrapState { root, budget })));
    with_args_limit(argv, budget.max_file_bytes, run)
}

pub(super) fn with_args(
    argv: &[String],
    run: impl FnOnce() -> Result<String, Error>,
) -> Result<String, Error> {
    with_args_limit(argv, active_max_file_bytes(), run)
}

fn with_args_limit(
    argv: &[String],
    max_bytes: usize,
    run: impl FnOnce() -> Result<String, Error>,
) -> Result<String, Error> {
    let span = Span::default();
    let len = argv
        .iter()
        .try_fold(argv.len().saturating_sub(1), |n, s| n.checked_add(s.len()))
        .filter(|n| *n <= max_bytes)
        .ok_or_else(|| error(&span, "E_LIMIT", "argument budget exceeded"))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| error(&span, "E_ALLOCATION", "argument allocation failed"))?;
    for (i, arg) in argv.iter().enumerate() {
        if i != 0 {
            data.push(b'\n');
        }
        data.extend_from_slice(arg.as_bytes());
    }
    struct Restore(Rc<Vec<u8>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ARGS.set(self.0.clone());
        }
    }
    let _restore = Restore(ARGS.replace(Rc::new(data)));
    run()
}

fn open_with_cap(
    name: &str,
    write: bool,
    executable: bool,
    span: &Span,
) -> Option<Result<File, Error>> {
    CAPABILITY.with_borrow(|slot| {
        let (vm_id, token) = slot.as_ref()?;
        let denied = || {
            error(
                span,
                "E_CAPABILITY",
                "capability denied, revoked, or expired",
            )
        };
        if !token.is_valid(Some(*vm_id)) {
            return Some(Err(denied()));
        }
        if (write && !token.0.permissions.allow_write)
            || (!write && !token.0.permissions.allow_read)
        {
            return Some(Err(denied()));
        }
        if matches!(name, "" | "." | "..") || name.contains(['/', '\\', '\0']) || name.len() > 255 {
            return Some(Err(error(span, "E_IO", "host file unavailable or denied")));
        }
        let mode = if executable { 0o755 } else { 0o600 };
        let Some(root) = token.0.root.as_ref() else {
            return Some(Err(denied()));
        };
        Some(
            platform::open(root, name, write, mode)
                .map_err(|_| error(span, "E_IO", "host file unavailable or denied")),
        )
    })
}

fn open(name: &str, write: bool, executable: bool, span: &Span) -> Result<File, Error> {
    if let Some(res) = open_with_cap(name, write, executable, span) {
        return res;
    }
    let denied = || error(span, "E_IO", "host file unavailable or denied");
    let has_boot = is_bootstrap();
    if has_boot {
        return BOOTSTRAP.with_borrow(|b| {
            let state = b.as_ref().ok_or_else(denied)?;
            platform::open_relative(&state.root, name, write, executable).map_err(|_| denied())
        });
    }
    if matches!(name, "" | "." | "..") || name.contains(['/', '\\', '\0']) || name.len() > 255 {
        return Err(denied());
    }
    let mode = if executable { 0o755 } else { 0o600 };
    ROOT.with_borrow(|root| {
        platform::open(root.as_ref().ok_or_else(denied)?, name, write, mode).map_err(|_| denied())
    })
}

pub(super) fn read(name: &str, span: &Span) -> Result<Vec<u8>, Error> {
    let limit = active_max_file_bytes();
    let file = open(name, false, false, span)?;
    let mut buf = Vec::new();
    let cap = limit
        .checked_add(1)
        .ok_or_else(|| error(span, "E_LIMIT", "file limit overflow"))?;
    // Read incrementally for large bootstrap budgets to avoid over-allocating on small files.
    let reserve = cap.min(64 * 1024);
    buf.try_reserve(reserve)
        .map_err(|_| error(span, "E_ALLOCATION", "read allocation failed"))?;
    file.take(cap as u64)
        .read_to_end(&mut buf)
        .map_err(|_| error(span, "E_IO", "read failed"))?;
    if buf.len() > limit {
        return Err(error(span, "E_IO", "file exceeds byte limit"));
    }
    Ok(buf)
}

pub(super) fn write(name: &str, data: &[u8], span: &Span) -> Result<(), Error> {
    let limit = active_max_file_bytes();
    if data.len() > limit {
        return Err(error(span, "E_IO", "file exceeds byte limit"));
    }
    let is_elf = data.starts_with(b"\x7fELF");
    let mut file = open(name, true, is_elf, span)?;
    file.set_len(0)
        .and_then(|_| file.write_all(data))
        .map_err(|_| error(span, "E_IO", "write failed"))?;
    if is_elf {
        platform::set_executable(&file).map_err(|_| error(span, "E_IO", "chmod failed"))?;
    }
    Ok(())
}

pub(super) fn exists(name: &str, span: &Span) -> Result<bool, Error> {
    if let Some(res) = CAPABILITY.with_borrow(|slot| {
        let (vm_id, token) = slot.as_ref()?;
        if !token.is_valid(Some(*vm_id)) || !token.0.permissions.allow_exists {
            return Some(Err(error(
                span,
                "E_CAPABILITY",
                "capability denied, revoked, or expired",
            )));
        }
        if matches!(name, "" | "." | "..") || name.contains(['/', '\\', '\0']) || name.len() > 255 {
            return Some(Err(error(span, "E_IO", "host file unavailable or denied")));
        }
        Some(
            platform::exists(token.0.root.as_ref()?, name)
                .map_err(|_| error(span, "E_IO", "host file unavailable or denied")),
        )
    }) {
        return res;
    }
    let denied = || error(span, "E_IO", "host file unavailable or denied");
    if is_bootstrap() {
        return BOOTSTRAP.with_borrow(|b| {
            let state = b.as_ref().ok_or_else(denied)?;
            platform::exists_relative(&state.root, name).map_err(|_| denied())
        });
    }
    if matches!(name, "" | "." | "..") || name.contains(['/', '\\', '\0']) || name.len() > 255 {
        return Err(denied());
    }
    ROOT.with_borrow(|root| {
        platform::exists(root.as_ref().ok_or_else(denied)?, name).map_err(|_| denied())
    })
}

pub(super) fn remove(name: &str, span: &Span) -> Result<bool, Error> {
    if let Some(res) = CAPABILITY.with_borrow(|slot| {
        let (vm_id, token) = slot.as_ref()?;
        if !token.is_valid(Some(*vm_id)) || !token.0.permissions.allow_remove {
            return Some(Err(error(
                span,
                "E_CAPABILITY",
                "capability denied, revoked, or expired",
            )));
        }
        if matches!(name, "" | "." | "..") || name.contains(['/', '\\', '\0']) || name.len() > 255 {
            return Some(Err(error(span, "E_IO", "host file unavailable or denied")));
        }
        Some(
            platform::remove(token.0.root.as_ref()?, name)
                .map_err(|_| error(span, "E_IO", "host file unavailable or denied")),
        )
    }) {
        return res;
    }
    let denied = || error(span, "E_IO", "host file unavailable or denied");
    if is_bootstrap() {
        return BOOTSTRAP.with_borrow(|b| {
            let state = b.as_ref().ok_or_else(denied)?;
            platform::remove_relative(&state.root, name).map_err(|_| denied())
        });
    }
    if matches!(name, "" | "." | "..") || name.contains(['/', '\\', '\0']) || name.len() > 255 {
        return Err(denied());
    }
    ROOT.with_borrow(|root| {
        platform::remove(root.as_ref().ok_or_else(denied)?, name).map_err(|_| denied())
    })
}

pub(super) fn mkdir(name: &str, span: &Span) -> Result<bool, Error> {
    if let Some(res) = CAPABILITY.with_borrow(|slot| {
        let (vm_id, token) = slot.as_ref()?;
        if !token.is_valid(Some(*vm_id)) || !token.0.permissions.allow_mkdir {
            return Some(Err(error(
                span,
                "E_CAPABILITY",
                "capability denied, revoked, or expired",
            )));
        }
        if matches!(name, "" | "." | "..") || name.contains(['/', '\\', '\0']) || name.len() > 255 {
            return Some(Err(error(span, "E_IO", "host file unavailable or denied")));
        }
        Some(
            platform::mkdir(token.0.root.as_ref()?, name)
                .map_err(|_| error(span, "E_IO", "host file unavailable or denied")),
        )
    }) {
        return res;
    }
    let denied = || error(span, "E_IO", "host file unavailable or denied");
    if is_bootstrap() {
        return BOOTSTRAP.with_borrow(|b| {
            let state = b.as_ref().ok_or_else(denied)?;
            platform::mkdir_relative(&state.root, name).map_err(|_| denied())
        });
    }
    if matches!(name, "" | "." | "..") || name.contains(['/', '\\', '\0']) || name.len() > 255 {
        return Err(denied());
    }
    ROOT.with_borrow(|root| {
        platform::mkdir(root.as_ref().ok_or_else(denied)?, name).map_err(|_| denied())
    })
}

/// Public scoped-capability test helpers wrapping `read`/`write`/`remove`/`mkdir`/`exists`.
pub fn cap_read(name: &str, span: &Span) -> Result<Vec<u8>, Error> {
    read(name, span)
}
pub fn cap_write(name: &str, data: &[u8], span: &Span) -> Result<(), Error> {
    write(name, data, span)
}
pub fn cap_remove(name: &str, span: &Span) -> Result<bool, Error> {
    remove(name, span)
}
pub fn cap_mkdir(name: &str, span: &Span) -> Result<bool, Error> {
    mkdir(name, span)
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "x86")
))]
mod platform {
    use std::{
        fs::{self, File, OpenOptions},
        io,
        os::{
            fd::AsRawFd,
            unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
        },
        path::{Component, Path},
    };
    // Linux UAPI flags for these architectures. Resolve each component relative to
    // a live descriptor, never by re-opening a previously checked pathname.
    const NOFOLLOW: i32 = if cfg!(target_arch = "aarch64") {
        0o100000
    } else {
        0o400000
    };
    const PATH_ONLY: i32 = 0o10000000;
    fn child(parent: &File, name: &std::ffi::OsStr) -> std::path::PathBuf {
        Path::new(&format!("/proc/self/fd/{}", parent.as_raw_fd())).join(name)
    }
    fn split_relative<'a>(root: &File, name: &'a str) -> io::Result<(File, &'a str)> {
        if name.is_empty() || name.starts_with('/') || name.contains(['\\', '\0']) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut parts = Vec::new();
        for seg in name.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." || seg.len() > 255 {
                return Err(io::ErrorKind::InvalidInput.into());
            }
            parts.push(seg);
        }
        let Some((&leaf, parents)) = parts.split_last() else {
            return Err(io::ErrorKind::InvalidInput.into());
        };
        let mut dir = root.try_clone()?;
        for seg in parents {
            dir = OpenOptions::new()
                .read(true)
                .custom_flags(NOFOLLOW | PATH_ONLY)
                .open(child(&dir, seg.as_ref()))?;
            if !dir.metadata()?.is_dir() {
                return Err(io::ErrorKind::InvalidInput.into());
            }
        }
        Ok((dir, leaf))
    }
    pub fn directory(path: &Path) -> io::Result<File> {
        if path.as_os_str().is_empty() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut dir = File::open(if path.is_absolute() { "/" } else { "." })?;
        for part in path.components() {
            match part {
                Component::RootDir | Component::CurDir => continue,
                Component::Normal(name) => {
                    dir = OpenOptions::new()
                        .read(true)
                        .custom_flags(NOFOLLOW | PATH_ONLY)
                        .open(child(&dir, name))?;
                    if !dir.metadata()?.is_dir() {
                        return Err(io::ErrorKind::InvalidInput.into());
                    }
                }
                _ => return Err(io::ErrorKind::InvalidInput.into()),
            }
        }
        Ok(dir)
    }
    pub fn open(dir: &File, name: &str, write: bool, mode: u32) -> io::Result<File> {
        // Inspect the pinned inode before opening devices or FIFOs for I/O.
        let path = child(dir, name.as_ref());
        let file = match OpenOptions::new()
            .read(true)
            .custom_flags(NOFOLLOW | PATH_ONLY)
            .open(&path)
        {
            Ok(file) => file,
            Err(e) if write && e.kind() == io::ErrorKind::NotFound => {
                return OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(mode)
                    .open(path);
            }
            Err(e) => return Err(e),
        };
        let meta = file.metadata()?;
        if !meta.is_file() || meta.nlink() != 1 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        OpenOptions::new()
            .read(!write)
            .write(write)
            .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
    }
    pub fn open_relative(
        root: &File,
        name: &str,
        write: bool,
        executable: bool,
    ) -> io::Result<File> {
        let (dir, leaf) = split_relative(root, name)?;
        let mode = if executable { 0o755 } else { 0o600 };
        open(&dir, leaf, write, mode)
    }
    pub fn set_executable(file: &File) -> io::Result<()> {
        file.set_permissions(fs::Permissions::from_mode(0o755))
    }
    pub fn exists(dir: &File, name: &str) -> io::Result<bool> {
        let path = child(dir, name.as_ref());
        match fs::symlink_metadata(path) {
            Ok(_) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }
    pub fn exists_relative(root: &File, name: &str) -> io::Result<bool> {
        let (dir, leaf) = match split_relative(root, name) {
            Ok(pair) => pair,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e),
        };
        exists(&dir, leaf)
    }
    pub fn remove(dir: &File, name: &str) -> io::Result<bool> {
        let path = child(dir, name.as_ref());
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e),
        };
        if meta.file_type().is_symlink() {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        if meta.is_dir() {
            fs::remove_dir(path)?;
        } else {
            fs::remove_file(path)?;
        }
        Ok(true)
    }
    pub fn remove_relative(root: &File, name: &str) -> io::Result<bool> {
        let (dir, leaf) = match split_relative(root, name) {
            Ok(pair) => pair,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e),
        };
        remove(&dir, leaf)
    }
    pub fn mkdir(dir: &File, name: &str) -> io::Result<bool> {
        let path = child(dir, name.as_ref());
        match fs::create_dir(&path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                let meta = fs::symlink_metadata(&path)?;
                if meta.is_dir() && !meta.file_type().is_symlink() {
                    Ok(true)
                } else {
                    Err(io::ErrorKind::AlreadyExists.into())
                }
            }
            Err(e) => Err(e),
        }
    }
    pub fn mkdir_relative(root: &File, name: &str) -> io::Result<bool> {
        if name.is_empty() || name.starts_with('/') || name.contains(['\\', '\0']) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut dir = root.try_clone()?;
        let mut created_any = false;
        for seg in name.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." || seg.len() > 255 {
                return Err(io::ErrorKind::InvalidInput.into());
            }
            created_any = true;
            mkdir(&dir, seg)?;
            dir = OpenOptions::new()
                .read(true)
                .custom_flags(NOFOLLOW | PATH_ONLY)
                .open(child(&dir, seg.as_ref()))?;
            if !dir.metadata()?.is_dir() {
                return Err(io::ErrorKind::InvalidInput.into());
            }
        }
        if !created_any {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(true)
    }
}
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "x86")
)))]
mod platform {
    use std::{fs::File, io, path::Path};
    pub fn directory(_: &Path) -> io::Result<File> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn open(_: &File, _: &str, _: bool, _: u32) -> io::Result<File> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn open_relative(_: &File, _: &str, _: bool, _: bool) -> io::Result<File> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn set_executable(_: &File) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn exists(_: &File, _: &str) -> io::Result<bool> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn exists_relative(_: &File, _: &str) -> io::Result<bool> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn remove(_: &File, _: &str) -> io::Result<bool> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn remove_relative(_: &File, _: &str) -> io::Result<bool> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn mkdir(_: &File, _: &str) -> io::Result<bool> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn mkdir_relative(_: &File, _: &str) -> io::Result<bool> {
        Err(io::ErrorKind::Unsupported.into())
    }
}
#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "x86")
))]
mod tests {
    use super::*;
    use crate::{
        engine::{machine::Executable, validate},
        frontend::project::Sources,
    };
    use std::{fs, os::unix::fs::symlink};
    #[test]
    fn bootstrap_driver_and_file_bounds() {
        let dir = std::env::temp_dir().join(format!("mn-core-host-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let span = Span::default();
        let denied = |name| assert_eq!(read(name, &span).unwrap_err().code, "E_IO");
        fs::write(dir.join("input.mn"), "fn main() { print(42); }").unwrap();
        denied("input.mn");
        symlink(&dir, dir.join("redirect")).unwrap();
        set_host_directory(&dir.join("redirect"));
        denied("input.mn");
        set_host_directory(&dir);
        symlink("input.mn", dir.join("link")).unwrap();
        fs::hard_link(dir.join("input.mn"), dir.join("alias")).unwrap();
        for name in ["link", "alias", "../input.mn", "./input.mn", "/input.mn"] {
            denied(name);
            assert_eq!(write(name, b"bad", &span).unwrap_err().code, "E_IO");
        }
        fs::remove_file(dir.join("alias")).unwrap();
        denied("link");
        assert!(write("link", b"bad", &span).is_err());
        fs::write(dir.join("large"), vec![0; COLLECTION_LIMIT + 1]).unwrap();
        denied("large");
        let program = Sources::default()
            .parse(
                include_str!("../../../../bootstrap/mn/stage1.mn").into(),
                |_| Err("unexpected module".into()),
            )
            .unwrap();
        assert_eq!(
            run_with_args(&program, &["x".repeat(COLLECTION_LIMIT + 1)])
                .unwrap_err()
                .code,
            "E_LIMIT"
        );
        let argv = ["input.mn".into(), "out.c".into()];
        assert_eq!(run_with_args(&program, &argv).unwrap(), "0\n");
        let text = fs::read(dir.join("out.c")).unwrap();
        assert!(!text.is_empty());
        let checked = validate(&program).unwrap();
        assert_eq!(checked.run().unwrap(), "");
        let mir = checked.mir().unwrap();
        for opt in [false, true] {
            let mut image = mir.compile(opt).unwrap().encode().unwrap();
            let vm = Executable::decode(&image).unwrap();
            assert_eq!(vm.run().unwrap(), "");
            fs::remove_file(dir.join("out.c")).unwrap();
            assert_eq!(vm.run_with_args(&argv).unwrap(), "0\n");
            assert_eq!(fs::read(dir.join("out.c")).unwrap(), text);
            image[4] = 16;
            assert!(Executable::decode(&image).is_err());
        }
        clear_host_directory();
        denied("input.mn");
        fs::remove_dir_all(dir).unwrap();
    }
}
