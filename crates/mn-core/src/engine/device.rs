//! MNG1 one-shot workers and a bounded, persistent MNG2 CUDA session.
//! Supports F64 (base ops 1-6), BF16 (ops 9-14), FP16 (ops 17-22) with buffer pooling.
use super::{error, Error, Span};
#[cfg(unix)]
use std::{cell::RefCell, os::fd::OwnedFd, os::unix::net::UnixStream};
use std::{
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

const HEADER_BYTES: usize = 16;
const ERROR_MAX_BYTES: usize = 4096;
const REQUEST_MAX_BYTES: usize = HEADER_BYTES + 2 * super::MAX_ELEMENTS * 8;
const RESPONSE_MAX_BYTES: usize = 1 + super::MAX_ELEMENTS * 8;
const DEFAULT_TIMEOUT_MS: u64 = 30_000;
const MAX_TIMEOUT_MS: u64 = 300_000;
const REAP_GRACE: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DataType {
    F64 = 0,
    BF16 = 1,
    FP16 = 2,
}

impl DataType {
    fn elem_size(self) -> usize {
        match self {
            DataType::F64 => 8,
            DataType::BF16 => 2,
            DataType::FP16 => 2,
        }
    }
    #[allow(dead_code)]
    fn base_op(self, op: usize) -> usize {
        match self {
            DataType::F64 => op,
            DataType::BF16 => op + 8,
            DataType::FP16 => op + 16,
        }
    }
    fn from_op(op: usize) -> (Self, usize) {
        if (9..=14).contains(&op) {
            (DataType::BF16, op - 8)
        } else if (17..=22).contains(&op) {
            (DataType::FP16, op - 16)
        } else {
            (DataType::F64, op)
        }
    }
}

// Existing builtin guards match Cuda(_) to reject unsupported CUDA dispatch.
#[derive(Clone, Copy)]
pub(super) enum Worker<'a> {
    Cuda(&'a Session),
    WebGpu(&'a Path),
}

impl Worker<'_> {
    /// Error for an operation with no kernel on this device. Never fall
    /// back to CPU silently: an explicit device run must either dispatch
    /// to the device or fail with that device's code.
    pub(super) fn device_error(&self, span: &Span, detail: &str) -> Error {
        match self {
            Worker::Cuda(_) => error(span, "E_CUDA", detail),
            Worker::WebGpu(_) => error(span, "E_WEBGPU", detail),
        }
    }
}

#[cfg(unix)]
struct Running {
    child: Option<Child>,
    socket: UnixStream,
    work: usize,
    detached: bool,
}

#[cfg(unix)]
impl Drop for Running {
    fn drop(&mut self) {
        if self.detached {
            // Persistent session: caller owns the worker lifetime.
            // Dropping the socket lets the worker exit on its next read;
            // we deliberately do not SIGKILL here.
            return;
        }
        let _ = self.socket.shutdown(std::net::Shutdown::Both);
        if let Some(mut child) = self.child.take() {
            if !matches!(child.try_wait(), Ok(Some(_))) {
                let _ = child.kill();
                reap(child);
            }
        }
    }
}

/// A CUDA worker process detached from a [`Session`].
/// The CUDA device context and its session-resident buffer pool stay alive,
/// so device-resident buffers survive across calls.
/// Reattach via [`Session::reattach`] to resume, or drop to release.
#[allow(dead_code)]
#[cfg(unix)]
pub(super) struct DetachedSession {
    running: Running,
    timeout: Duration,
}

// Socketpair supports safe, deadline-bound stdin/stdout without unsafe fcntl,
// dependencies, or threads stuck forever in worker pipe I/O.
#[cfg(unix)]
pub(super) struct Session {
    running: RefCell<Option<Running>>,
    timeout: Duration,
}
#[cfg(not(unix))]
pub(super) struct Session;

#[cfg(unix)]
impl Session {
    pub(super) fn new(path: &Path, span: &Span) -> Result<Self, Error> {
        Self::spawn(path, timeout(span)?, span)
    }

    fn spawn(path: &Path, timeout: Duration, span: &Span) -> Result<Self, Error> {
        let start = || -> io::Result<Running> {
            let (socket, peer) = UnixStream::pair()?;
            let input: OwnedFd = peer.try_clone()?.into();
            let output: OwnedFd = peer.into();
            let child = Command::new(path)
                .stdin(Stdio::from(input))
                .stdout(Stdio::from(output))
                .spawn()?;
            Ok(Running {
                child: Some(child),
                socket,
                work: super::MAX_STEPS,
                detached: false,
            })
        };
        let running = start().map_err(|e| cuda_error(span, e))?;
        let session = Self {
            running: RefCell::new(Some(running)),
            timeout,
        };
        session.exchange(span, |wire, _| {
            wire.write_all(b"MNG2")?;
            wire.write_all(&(HEADER_BYTES as u32).to_le_bytes())?;
            wire.write_all(&[0; HEADER_BYTES])?;
            read_response(wire, &mut [])
        })?;
        Ok(session)
    }

    /// Take the worker out of this session without closing it.
    /// The CUDA device context and its session-resident buffer pool stay alive.
    /// Reattach via [`Session::reattach`] to resume, or drop the
    /// [`DetachedSession`] to let the worker exit on its next read.
    #[allow(dead_code)]
    pub(super) fn detach(&mut self, span: &Span) -> Result<DetachedSession, Error> {
        let running = self
            .running
            .borrow_mut()
            .take()
            .ok_or_else(|| error(span, "E_CUDA", "CUDA session already stopped"))?;
        let timeout = self.timeout;
        let mut running = running;
        running.detached = true;
        Ok(DetachedSession { running, timeout })
    }

    /// Wrap a detached session back into an active [`Session`].
    /// The worker must not have been closed (no successful `finish` call).
    #[allow(dead_code)]
    pub(super) fn reattach(detached: DetachedSession) -> Self {
        let DetachedSession {
            mut running,
            timeout,
        } = detached;
        running.detached = false;
        Self {
            running: RefCell::new(Some(running)),
            timeout,
        }
    }

    /// Generic typed compute using bytemuck for zero-copy serialization.
    /// T must be Pod (Plain Old Data) for safe transmutation.
    fn compute_typed<T: bytemuck::Pod>(
        &self,
        header: [usize; 4],
        a: &[T],
        b: &[T],
        out: &mut [T],
        span: &Span,
    ) -> Result<(), Error> {
        let (header, work, dtype) = check_layout_typed(header, a.len(), b.len(), out.len())
            .map_err(|e| cuda_error(span, e))?;
        self.exchange(span, |wire, remaining| {
            *remaining = remaining
                .checked_sub(work)
                .ok_or_else(|| io::Error::other("CUDA session work limit"))?;
            let bytes = HEADER_BYTES + (a.len() + b.len()) * std::mem::size_of::<T>();
            let mut request = Vec::new();
            request
                .try_reserve_exact(4 + bytes)
                .map_err(io::Error::other)?;
            request.extend_from_slice(&(bytes as u32).to_le_bytes());
            for value in header {
                request.extend_from_slice(&value.to_le_bytes());
            }
            // Serialize inputs using bytemuck
            for value in a.iter().chain(b) {
                request.extend_from_slice(bytemuck::bytes_of(value));
            }
            wire.write_all(&request)?;
            read_response_typed(wire, out, dtype)
        })
    }

    // Legacy f64 compute for backward compatibility
    #[allow(dead_code)]
    fn compute(
        &self,
        header: [usize; 4],
        a: &[f64],
        b: &[f64],
        out: &mut [f64],
        span: &Span,
    ) -> Result<(), Error> {
        self.compute_typed(header, a, b, out, span)
    }

    fn exchange(
        &self,
        span: &Span,
        transfer: impl FnOnce(&mut Deadline<'_>, &mut usize) -> io::Result<()>,
    ) -> Result<(), Error> {
        let mut state = self.running.borrow_mut();
        let running = state
            .as_mut()
            .ok_or_else(|| error(span, "E_CUDA", "CUDA session already stopped"))?;
        let mut wire = Deadline {
            socket: &running.socket,
            end: Instant::now() + self.timeout,
        };
        let result = transfer(&mut wire, &mut running.work);
        if result.is_err() {
            // Any protocol/I/O failure poisons the session and kills/reaps now,
            // not only when run_cuda's outer scope eventually exits.
            state.take();
        }
        result.map_err(|e| cuda_error(span, e))
    }

    pub(super) fn finish(&self, span: &Span) -> Result<(), Error> {
        let mut running = self
            .running
            .borrow_mut()
            .take()
            .ok_or_else(|| error(span, "E_CUDA", "CUDA session already stopped"))?;
        let mut wire = Deadline {
            socket: &running.socket,
            end: Instant::now() + self.timeout,
        };
        let close = (|| -> io::Result<()> {
            // A zero-length request closes the session. ACK follows CUDA cleanup.
            wire.write_all(&0u32.to_le_bytes())?;
            read_response(&mut wire, &mut [])?;
            let mut extra = [0];
            if wire.read(&mut extra)? != 0 {
                return Err(io::Error::other("unexpected device worker output"));
            }
            let child = running
                .child
                .as_mut()
                .ok_or_else(|| io::Error::other("missing device process"))?;
            loop {
                if let Some(status) = child.try_wait()? {
                    return if status.success() {
                        Ok(())
                    } else {
                        Err(io::Error::other(format!("device worker {status}")))
                    };
                }
                std::thread::sleep(wire.remaining()?.min(Duration::from_millis(2)));
            }
        })();
        close.map_err(|e| cuda_error(span, e))
    }
}

#[cfg(not(unix))]
impl Session {
    pub(super) fn new(_: &Path, span: &Span) -> Result<Self, Error> {
        Err(error(span, "E_CUDA", "CUDA sessions require Unix sockets"))
    }
    fn compute<T: bytemuck::Pod>(
        &self,
        _: [usize; 4],
        _: &[T],
        _: &[T],
        _: &mut [T],
        span: &Span,
    ) -> Result<(), Error> {
        Err(error(span, "E_CUDA", "CUDA sessions require Unix sockets"))
    }
    pub(super) fn finish(&self, span: &Span) -> Result<(), Error> {
        Err(error(span, "E_CUDA", "CUDA sessions require Unix sockets"))
    }
}

#[cfg(unix)]
struct Deadline<'a> {
    socket: &'a UnixStream,
    end: Instant,
}
#[cfg(unix)]
impl Deadline<'_> {
    fn remaining(&self) -> io::Result<Duration> {
        self.end
            .checked_duration_since(Instant::now())
            .filter(|n| !n.is_zero())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "CUDA worker deadline exceeded"))
    }
}
#[cfg(unix)]
impl Read for Deadline<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.socket.set_read_timeout(Some(self.remaining()?))?;
        self.socket.read(bytes)
    }
}
#[cfg(unix)]
impl Write for Deadline<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.socket.set_write_timeout(Some(self.remaining()?))?;
        self.socket.write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn cuda_error(span: &Span, failure: io::Error) -> Error {
    let detail = if matches!(
        failure.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    ) {
        "CUDA worker deadline exceeded".to_owned()
    } else {
        failure.to_string()
    };
    error(span, "E_CUDA", format!("device worker: {detail}"))
}

// A driver stuck in uninterruptible kernel sleep cannot be synchronously reaped
// within a hard bound. Keep ownership in a last-resort reaper after SIGKILL.
fn reap(mut child: Child) {
    let end = Instant::now() + REAP_GRACE;
    while Instant::now() < end {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let _ = std::thread::Builder::new()
        .name("mn-device-reaper".into())
        .spawn(move || {
            let _ = child.wait();
        });
}

fn timeout(span: &Span) -> Result<Duration, Error> {
    let raw = std::env::var("MN_CUDA_WORKER_TIMEOUT_MS");
    let millis = match raw {
        Err(std::env::VarError::NotPresent) => DEFAULT_TIMEOUT_MS,
        Ok(ref raw) if !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) => {
            raw.parse::<u64>().unwrap_or(0)
        }
        _ => 0,
    };
    if millis == 0 || millis > MAX_TIMEOUT_MS {
        return Err(error(
            span,
            "E_CUDA",
            "MN_CUDA_WORKER_TIMEOUT_MS must be between 1 and 300000 milliseconds",
        ));
    }
    Ok(Duration::from_millis(millis))
}

/// Layout check that accounts for element size based on dtype.
fn check_layout_typed(
    header: [usize; 4],
    a_len: usize,
    b_len: usize,
    out_len: usize,
) -> io::Result<([u32; 4], usize, DataType)> {
    let mut fields = [0; 4];
    for (out, value) in fields.iter_mut().zip(header) {
        *out = u32::try_from(value).map_err(io::Error::other)?;
    }
    let [op, rows, inner, cols] = header;

    // Determine dtype from opcode
    let (dtype, base_op) = DataType::from_op(op);
    let elem_size = dtype.elem_size();

    // Valid base ops: 1=add, 2=sub, 3=mul, 4=div, 5=matmul, 6=sum
    if !(1..=6).contains(&base_op) || (base_op < 5 && cols != inner) || (base_op == 6 && cols != 1)
    {
        return Err(io::Error::other("invalid CUDA tensor operation"));
    }

    let area = |rows: usize, cols: usize| {
        rows.checked_mul(cols)
            .filter(|&n| n != 0 && n <= super::MAX_ELEMENTS)
            .ok_or_else(|| io::Error::other("invalid CUDA tensor extent"))
    };
    let left = area(rows, inner)?;
    let (right, count) = match base_op {
        6 => (0, 1),
        5 => (area(inner, cols)?, area(rows, cols)?),
        _ => (left, left),
    };
    let work = if base_op == 5 {
        count.checked_mul(inner)
    } else {
        Some(left)
    }
    .filter(|&n| n <= super::MAX_STEPS)
    .ok_or_else(|| io::Error::other("CUDA matrix work limit"))?;

    // Check payload bounds using actual element size
    if HEADER_BYTES + (left + right) * elem_size > REQUEST_MAX_BYTES
        || 1 + count * elem_size > RESPONSE_MAX_BYTES
        || (a_len, b_len, out_len) != (left, right, count)
    {
        return Err(io::Error::other("CUDA tensor payload length mismatch"));
    }
    Ok((fields, work, dtype))
}

fn read_response_typed<T: bytemuck::Pod>(
    reader: &mut impl Read,
    out: &mut [T],
    dtype: DataType,
) -> io::Result<()> {
    let mut length = [0; 4];
    reader.read_exact(&mut length)?;
    let length = u32::from_le_bytes(length) as usize;
    let elem_size = dtype.elem_size();
    if length == 0 || length > RESPONSE_MAX_BYTES {
        return Err(io::Error::other("device response exceeds transport bound"));
    }
    let mut status = [0];
    reader.read_exact(&mut status)?;
    match status[0] {
        0 if length == 1 + out.len() * elem_size => {
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(length - 1)
                .map_err(io::Error::other)?;
            bytes.resize(length - 1, 0);
            reader.read_exact(&mut bytes)?;
            // Deserialize using bytemuck
            let slice = bytemuck::cast_slice_mut(out);
            slice.copy_from_slice(&bytes);
            Ok(())
        }
        0 => Err(io::Error::other(
            "device response length does not match result",
        )),
        1 if length <= 1 + ERROR_MAX_BYTES => {
            let mut bytes = vec![0; length - 1];
            reader.read_exact(&mut bytes)?;
            let detail = String::from_utf8(bytes)
                .map_err(|_| io::Error::other("invalid UTF-8 in device error response"))?;
            Err(io::Error::other(detail))
        }
        1 => Err(io::Error::other("device error response exceeds bound")),
        _ => Err(io::Error::other("invalid device response status")),
    }
}

fn read_response(reader: &mut impl Read, out: &mut [f64]) -> io::Result<()> {
    read_response_typed(reader, out, DataType::F64)
}

// WebGPU retains the MNG1 wire format and one-shot lifecycle.
fn compute_oneshot(
    path: &Path,
    header: [usize; 4],
    a: &[f64],
    b: &[f64],
    out: &mut [f64],
    code: &'static str,
    span: &Span,
) -> Result<(), Error> {
    let mut child = Command::new(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| error(span, code, e.to_string()))?;
    let transfer = (|| -> io::Result<()> {
        let pipe = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("missing input pipe"))?;
        let mut writer = BufWriter::new(pipe);
        writer.write_all(b"MNG1")?;
        for value in header {
            writer.write_all(
                &u32::try_from(value)
                    .map_err(io::Error::other)?
                    .to_le_bytes(),
            )?;
        }
        for x in a.iter().chain(b) {
            writer.write_all(&x.to_le_bytes())?;
        }
        writer.flush()?;
        drop(writer);
        let mut reader = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| io::Error::other("missing output pipe"))?,
        );
        for x in out {
            let mut bytes = [0; 8];
            reader.read_exact(&mut bytes)?;
            *x = f64::from_le_bytes(bytes);
        }
        if reader.read(&mut [0])? != 0 {
            return Err(io::Error::other("unexpected device worker output"));
        }
        Ok(())
    })();
    if transfer.is_err() {
        let _ = child.kill();
    }
    let status = child.wait().map_err(|e| error(span, code, e.to_string()))?;
    transfer.map_err(|e| error(span, code, format!("device worker {status}: {e}")))?;
    if !status.success() {
        return Err(error(span, code, status.to_string()));
    }
    Ok(())
}

/// Public compute entry point supporting multiple dtypes via bytemuck.
pub(super) fn compute<T: bytemuck::Pod>(
    worker: Worker<'_>,
    header: [usize; 4],
    a: &[T],
    b: &[T],
    out: &mut [T],
    span: &Span,
) -> Result<(), Error> {
    match worker {
        Worker::Cuda(session) => session.compute_typed(header, a, b, out, span),
        Worker::WebGpu(path) if header[0] == 7 => {
            // WebGPU only supports f64 transpose
            let a_f64: Vec<f64> = a
                .iter()
                .map(|&x| f64::from_ne_bytes(bytemuck::bytes_of(&x).try_into().unwrap()))
                .collect();
            let b_f64: Vec<f64> = b
                .iter()
                .map(|&x| f64::from_ne_bytes(bytemuck::bytes_of(&x).try_into().unwrap()))
                .collect();
            let mut out_f64 = vec![0.0f64; out.len()];
            compute_oneshot(path, header, &a_f64, &b_f64, &mut out_f64, "E_WEBGPU", span)?;
            for (i, &val) in out_f64.iter().enumerate() {
                out[i] = bytemuck::cast_slice(&[val])[0];
            }
            Ok(())
        }
        Worker::WebGpu(_) => Err(error(
            span,
            "E_WEBGPU",
            "portable worker supports tensor transpose only",
        )),
    }
}
