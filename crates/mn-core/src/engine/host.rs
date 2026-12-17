//! Explicit thread-local capabilities. No fallback to cwd, environment or process argv.
use super::error;
use crate::frontend::{Error, Program, Span, COLLECTION_LIMIT};
use std::{
    cell::RefCell,
    fs::File,
    io::{Read, Write},
    path::Path,
    rc::Rc,
};
thread_local! {
 static ROOT: RefCell<Option<File>> = const { RefCell::new(None) };
 static ARGS: RefCell<Rc<Vec<u8>>> = RefCell::default();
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
pub(super) fn with_args(
    argv: &[String],
    run: impl FnOnce() -> Result<String, Error>,
) -> Result<String, Error> {
    let span = Span::default();
    let len = argv
        .iter()
        .try_fold(argv.len().saturating_sub(1), |n, s| n.checked_add(s.len()))
        .filter(|n| *n <= COLLECTION_LIMIT)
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
fn open(name: &str, write: bool, span: &Span) -> Result<File, Error> {
    let denied = || error(span, "E_IO", "host file unavailable or denied");
    if matches!(name, "" | "." | "..") || name.contains(['/', '\\', '\0']) || name.len() > 255 {
        return Err(denied());
    }
    ROOT.with_borrow(|root| {
        platform::open(root.as_ref().ok_or_else(denied)?, name, write).map_err(|_| denied())
    })
}
pub(super) fn read(name: &str, span: &Span) -> Result<Vec<u8>, Error> {
    let file = open(name, false, span)?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(COLLECTION_LIMIT + 1)
        .map_err(|_| error(span, "E_ALLOCATION", "read allocation failed"))?;
    file.take((COLLECTION_LIMIT + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(|_| error(span, "E_IO", "read failed"))?;
    if buf.len() > COLLECTION_LIMIT {
        return Err(error(span, "E_IO", "file exceeds byte limit"));
    }
    Ok(buf)
}
pub(super) fn write(name: &str, data: &[u8], span: &Span) -> Result<(), Error> {
    let mut file = open(name, true, span)?;
    file.set_len(0)
        .and_then(|_| file.write_all(data))
        .map_err(|_| error(span, "E_IO", "write failed"))
}
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "x86")
))]
mod platform {
    use std::{
        fs::{File, OpenOptions},
        io,
        os::{
            fd::AsRawFd,
            unix::fs::{MetadataExt, OpenOptionsExt},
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
    pub fn open(dir: &File, name: &str, write: bool) -> io::Result<File> {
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
                    .mode(0o600)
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
    pub fn open(_: &File, _: &str, _: bool) -> io::Result<File> {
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
