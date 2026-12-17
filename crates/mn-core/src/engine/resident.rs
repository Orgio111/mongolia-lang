//! Explicit, session-local tensors. Dropping a handle does not release its slot.
use super::{error, tensor::MAX_RANK, Arg, Error, Span, MAX_ELEMENTS};
use std::{
    io::{self, Read, Write},
    os::{fd::OwnedFd, unix::net::UnixStream},
    path::Path,
    process::{Child, Command},
    sync::Arc,
    time::{Duration, Instant},
};

fn failure(detail: impl std::fmt::Display) -> Error {
    error(
        &Span { start: 0, end: 0 },
        "E_CUDA",
        format!("resident CUDA: {detail}"),
    )
}

fn area(rows: usize, cols: usize) -> Result<usize, Error> {
    rows.checked_mul(cols)
        .filter(|n| (1..=MAX_ELEMENTS).contains(n))
        .ok_or_else(|| failure("invalid tensor extent"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F64,
    BF16,
    FP16,
}

#[derive(Debug, Clone)]
pub struct TensorHandle {
    dtype: Dtype,
    owner: Arc<()>,
    id: u32,
    rows: usize,
    cols: usize,
}
impl TensorHandle {
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
}

/// Logical row-major shape over a flat MNG3 allocation. Views share one release lifetime.
#[derive(Debug, Clone)]
pub struct TensorDynHandle {
    storage: TensorHandle,
    shape: Vec<usize>,
}

impl TensorDynHandle {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

fn dyn_count(shape: &[usize]) -> Result<usize, Error> {
    if !(1..=MAX_RANK).contains(&shape.len()) {
        return Err(failure("TensorDyn rank must be 1..=4"));
    }
    shape.iter().try_fold(1, |n, &dim| area(n, dim))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Telemetry {
    pub live_bytes: u64,
    pub reserved_bytes: u64,
    pub peak_reserved_bytes: u64,
    pub allocations: u64,
    pub reuses: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub launches: u64,
    pub work: u64,
}

pub struct ResidentSession {
    owner: Arc<()>,
    live: Vec<u32>,
    last: u32,
    child: Child,
    socket: UnixStream,
    timeout: Duration,
    failed: bool,
}

// Recompute the remaining deadline even after partial socket reads/writes.
struct Wire<'a> {
    socket: &'a UnixStream,
    end: Instant,
}
impl Wire<'_> {
    fn remaining(&self) -> io::Result<Duration> {
        self.end
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| io::ErrorKind::TimedOut.into())
    }
    fn transaction(&mut self, header: &[u8], data: &[u8], out: &mut [u8]) -> io::Result<()> {
        self.write_all(header)?;
        self.write_all(data)?;
        let mut prefix = [0; 5];
        self.read_exact(&mut prefix)?;
        let [a, b, c, d, status] = prefix;
        let len = u32::from_le_bytes([a, b, c, d]) as usize;
        match status {
            0 if len == out.len() + 1 => self.read_exact(out),
            1 if (1..=4097).contains(&len) => {
                let mut msg = vec![0; len - 1];
                self.read_exact(&mut msg)?;
                Err(io::Error::other(String::from_utf8_lossy(&msg).into_owned()))
            }
            _ => Err(io::Error::other("invalid resident response")),
        }
    }
}
impl Read for Wire<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.socket.set_read_timeout(Some(self.remaining()?))?;
        self.socket.read(buf)
    }
}
impl Write for Wire<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.socket.set_write_timeout(Some(self.remaining()?))?;
        self.socket.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl ResidentSession {
    pub fn new(worker: &Path) -> Result<Self, Error> {
        let ms = match std::env::var_os("MN_CUDA_WORKER_TIMEOUT_MS") {
            None => 30000,
            Some(v) => v
                .to_str()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|n| (1..=300000).contains(n))
                .ok_or_else(|| failure("invalid MN_CUDA_WORKER_TIMEOUT_MS"))?,
        };
        let (socket, peer) = UnixStream::pair().map_err(failure)?;
        let child = Command::new(worker)
            .stdin(OwnedFd::from(peer.try_clone().map_err(failure)?))
            .stdout(OwnedFd::from(peer))
            .spawn()
            .map_err(failure)?;
        let mut s = Self {
            owner: Arc::new(()),
            live: Vec::new(),
            last: 0,
            child,
            socket,
            timeout: Duration::from_millis(ms),
            failed: false,
        };
        s.exchange(b"MNG3", &[], &mut [])?;
        Ok(s)
    }
    fn exchange(&mut self, header: &[u8], data: &[u8], out: &mut [u8]) -> Result<(), Error> {
        if self.failed {
            return Err(failure("session failed"));
        }
        let mut wire = Wire {
            socket: &self.socket,
            end: Instant::now() + self.timeout,
        };
        wire.transaction(header, data, out).map_err(|e| {
            self.abort();
            failure(e)
        })
    }
    fn abort(&mut self) {
        self.failed = true;
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
    fn check(&self, h: &TensorHandle) -> Result<(), Error> {
        if self.failed {
            return Err(failure("session failed"));
        }
        if !Arc::ptr_eq(&self.owner, &h.owner) || !self.live.contains(&h.id) {
            return Err(failure("foreign or released handle"));
        }
        Ok(())
    }
    fn create(
        &mut self,
        fields: [u32; 3],
        dtype: Dtype,
        rows: usize,
        cols: usize,
        data: &[u8],
    ) -> Result<TensorHandle, Error> {
        area(rows, cols)?;
        let [op, a, b] = fields;
        let mut id = 0u32;
        self.exchange(
            bytemuck::cast_slice(&[16 + data.len() as u32, op, a, b, 0]),
            data,
            bytemuck::bytes_of_mut(&mut id),
        )?;
        self.register(id, dtype, rows, cols)
    }
    fn register(
        &mut self,
        id: u32,
        dtype: Dtype,
        rows: usize,
        cols: usize,
    ) -> Result<TensorHandle, Error> {
        if id <= self.last {
            self.abort();
            return Err(failure("invalid handle response"));
        }
        self.last = id;
        self.live.push(id);
        Ok(TensorHandle {
            dtype,
            owner: self.owner.clone(),
            id,
            rows,
            cols,
        })
    }
    pub fn upload(
        &mut self,
        rows: usize,
        cols: usize,
        data: &[f64],
    ) -> Result<TensorHandle, Error> {
        if area(rows, cols)? != data.len() {
            return Err(failure("upload length mismatch"));
        }
        self.create(
            [1, rows as u32, cols as u32],
            Dtype::F64,
            rows,
            cols,
            bytemuck::cast_slice(data),
        )
    }
    /// Upload raw BF16 storage bits, without a host precision conversion.
    pub fn upload_bf16(
        &mut self,
        rows: usize,
        cols: usize,
        data: &[u16],
    ) -> Result<TensorHandle, Error> {
        self.upload_16(Dtype::BF16, rows, cols, data)
    }
    /// Upload raw IEEE binary16 storage bits.
    pub fn upload_fp16(
        &mut self,
        rows: usize,
        cols: usize,
        data: &[u16],
    ) -> Result<TensorHandle, Error> {
        self.upload_16(Dtype::FP16, rows, cols, data)
    }
    fn upload_16(
        &mut self,
        dtype: Dtype,
        rows: usize,
        cols: usize,
        data: &[u16],
    ) -> Result<TensorHandle, Error> {
        if area(rows, cols)? != data.len() {
            return Err(failure("upload length mismatch"));
        }
        let op = if dtype == Dtype::BF16 { 8 } else { 9 };
        self.create(
            [op, rows as u32, cols as u32],
            dtype,
            rows,
            cols,
            bytemuck::cast_slice(data),
        )
    }
    pub fn add(&mut self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle, Error> {
        self.check(a)?;
        self.check(b)?;
        if a.shape() != b.shape() {
            return Err(failure("add shape mismatch"));
        }
        if a.dtype != b.dtype {
            return Err(failure("add dtype mismatch"));
        }
        self.create([2, a.id, b.id], a.dtype, a.rows, a.cols, &[])
    }
    pub fn matmul(&mut self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle, Error> {
        self.check(a)?;
        self.check(b)?;
        if a.cols != b.rows {
            return Err(failure("matmul shape mismatch"));
        }
        if a.dtype != b.dtype {
            return Err(failure("matmul dtype mismatch"));
        }
        self.create([3, a.id, b.id], a.dtype, a.rows, b.cols, &[])
    }
    /// For Y = X W, return (dY Wᵀ, Xᵀ dY) as independent resident f64 tensors.
    pub fn linear_backward(
        &mut self,
        x: &TensorHandle,
        w: &TensorHandle,
        dy: &TensorHandle,
    ) -> Result<(TensorHandle, TensorHandle), Error> {
        for h in [x, w, dy] {
            self.check(h)?;
            if h.dtype != Dtype::F64 {
                return Err(failure("linear backward requires f64"));
            }
        }
        if x.cols != w.rows || dy.shape() != (x.rows, w.cols) {
            return Err(failure("linear backward shape mismatch"));
        }
        if area(x.rows, w.cols)? > super::MAX_STEPS / 2 / x.cols {
            return Err(failure("linear backward work limit"));
        }
        let mut ids = [0u32; 2];
        self.exchange(
            bytemuck::cast_slice(&[20, 12, x.id, w.id, 0, dy.id]),
            &[],
            bytemuck::cast_slice_mut(&mut ids),
        )?;
        if ids == [0, 0] {
            return Err(failure("nonfinite linear gradient"));
        }
        let dx = self.register(ids[0], Dtype::F64, x.rows, x.cols)?;
        let dw = self.register(ids[1], Dtype::F64, w.rows, w.cols)?;
        Ok((dx, dw))
    }

    /// Transactionally update f64 weights and their device-owned moments. All aliases
    /// observe the new values. Returns the number of committed steps for this handle.
    pub fn adamw_step(
        &mut self,
        weights: &TensorHandle,
        gradient: &TensorHandle,
        rate: f64,
    ) -> Result<u32, Error> {
        self.check(weights)?;
        self.check(gradient)?;
        if weights.id == gradient.id
            || weights.dtype != Dtype::F64
            || gradient.dtype != Dtype::F64
            || weights.shape() != gradient.shape()
        {
            return Err(failure(
                "AdamW requires distinct same-shape f64 weights and gradient",
            ));
        }
        if !(rate > 0.0 && rate <= 1.0) {
            return Err(failure("AdamW rate must be in (0, 1]"));
        }
        let mut step = 0u32;
        self.exchange(
            bytemuck::cast_slice(&[24, 13, weights.id, gradient.id, 0]),
            &rate.to_le_bytes(),
            bytemuck::bytes_of_mut(&mut step),
        )?;
        if step == 0 {
            return Err(failure("nonfinite AdamW update"));
        }
        Ok(step)
    }

    /// Explicit inspection after at least one successful AdamW step.
    pub fn download_adamw_moments(
        &mut self,
        weights: &TensorHandle,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        self.check(weights)?;
        if weights.dtype != Dtype::F64 {
            return Err(failure("AdamW requires f64"));
        }
        let mut read = |which: u32| -> Result<Vec<f64>, Error> {
            let mut out = vec![0.; area(weights.rows, weights.cols)?];
            self.exchange(
                bytemuck::cast_slice(&[16, 14, weights.id, which, 0]),
                &[],
                bytemuck::cast_slice_mut(&mut out),
            )?;
            Ok(out)
        };
        Ok((read(1)?, read(2)?))
    }

    pub fn download(&mut self, h: &TensorHandle) -> Result<Vec<f64>, Error> {
        self.download_typed(h, Dtype::F64)
    }
    pub fn download_bf16(&mut self, h: &TensorHandle) -> Result<Vec<u16>, Error> {
        self.download_typed(h, Dtype::BF16)
    }
    pub fn download_fp16(&mut self, h: &TensorHandle) -> Result<Vec<u16>, Error> {
        self.download_typed(h, Dtype::FP16)
    }
    fn download_typed<T: bytemuck::Pod>(
        &mut self,
        h: &TensorHandle,
        dtype: Dtype,
    ) -> Result<Vec<T>, Error> {
        self.check(h)?;
        if h.dtype != dtype {
            return Err(failure("download dtype mismatch"));
        }
        let mut out = vec![T::zeroed(); area(h.rows, h.cols)?];
        self.exchange(
            bytemuck::cast_slice(&[16, 4, h.id, 0, 0]),
            &[],
            bytemuck::cast_slice_mut(&mut out),
        )?;
        Ok(out)
    }
    pub fn release(&mut self, h: &TensorHandle) -> Result<(), Error> {
        self.check(h)?;
        self.exchange(bytemuck::cast_slice(&[16, 5, h.id, 0, 0]), &[], &mut [])?;
        self.live.retain(|id| *id != h.id);
        Ok(())
    }
    fn upload_dense_dyn(
        &mut self,
        shape: &[usize],
        data: &[f64],
    ) -> Result<TensorDynHandle, Error> {
        Ok(TensorDynHandle {
            storage: self.upload(1, dyn_count(shape)?, data)?,
            shape: shape.to_vec(),
        })
    }

    pub fn upload_dyn(&mut self, tensor: &Arg) -> Result<TensorDynHandle, Error> {
        let Arg::TensorDyn { shape, data } = tensor else {
            return Err(failure("expected f64 TensorDyn"));
        };
        self.upload_dense_dyn(shape, data)
    }

    /// Pack a host view in logical row-major order. Offset and strides are in f64 elements.
    pub fn upload_dyn_strided(
        &mut self,
        shape: &[usize],
        strides: &[usize],
        offset: usize,
        data: &[f64],
    ) -> Result<TensorDynHandle, Error> {
        let count = dyn_count(shape)?;
        if strides.len() != shape.len() {
            return Err(failure("TensorDyn stride rank mismatch"));
        }
        // Nonnegative strides make the last logical coordinate the largest address.
        let last = shape
            .iter()
            .zip(strides)
            .try_fold(offset, |index, (&dim, &stride)| {
                index.checked_add((dim - 1).checked_mul(stride)?)
            });
        if !matches!(last, Some(i) if i < data.len()) {
            return Err(failure("TensorDyn view exceeds backing storage"));
        }
        let mut dense = Vec::with_capacity(count);
        for mut flat in 0..count {
            let mut index = offset;
            for (&dim, &stride) in shape.iter().zip(strides).rev() {
                index += (flat % dim) * stride;
                flat /= dim;
            }
            dense.push(data[index]);
        }
        self.upload_dense_dyn(shape, &dense)
    }

    /// Return an alias without allocating or transferring device storage.
    pub fn reshape_dyn(
        &self,
        h: &TensorDynHandle,
        shape: &[usize],
    ) -> Result<TensorDynHandle, Error> {
        self.check(&h.storage)?;
        if dyn_count(shape)? != h.storage.cols {
            return Err(failure("TensorDyn reshape changes element count"));
        }
        Ok(TensorDynHandle {
            storage: h.storage.clone(),
            shape: shape.to_vec(),
        })
    }

    pub fn add_dyn(
        &mut self,
        a: &TensorDynHandle,
        b: &TensorDynHandle,
    ) -> Result<TensorDynHandle, Error> {
        if a.shape != b.shape {
            return Err(failure("TensorDyn add shape mismatch"));
        }
        Ok(TensorDynHandle {
            storage: self.add(&a.storage, &b.storage)?,
            shape: a.shape.clone(),
        })
    }

    /// Multiply the last two axes of contiguous resident tensors, without broadcasting.
    pub fn matmul_dyn(
        &mut self,
        a: &TensorDynHandle,
        b: &TensorDynHandle,
    ) -> Result<TensorDynHandle, Error> {
        self.check(&a.storage)?;
        self.check(&b.storage)?;
        let ([left @ .., m, k], [right @ .., inner, n]) = (a.shape(), b.shape()) else {
            return Err(failure("TensorDyn matmul requires rank >= 2"));
        };
        if left != right || k != inner {
            return Err(failure("TensorDyn matmul shape mismatch"));
        }
        let batches = left.iter().try_fold(1, |acc, &dim| area(acc, dim))?;
        let count = area(batches, area(*m, *n)?)?;
        if count > super::MAX_STEPS / k {
            return Err(failure("TensorDyn matmul work limit"));
        }
        // Every dimension is positive and bounded by MAX_ELEMENTS at upload/reshape.
        let dims = [batches as u32, *m as u32, *k as u32, *n as u32];
        let storage = self.create(
            [7, a.storage.id, b.storage.id],
            Dtype::F64,
            1,
            count,
            bytemuck::cast_slice(&dims),
        )?;
        let mut shape = left.to_vec();
        shape.extend([*m, *n]);
        Ok(TensorDynHandle { storage, shape })
    }

    /// Strict row-major f64 sum, returned as a resident 1 x 1 tensor.
    pub fn sum(&mut self, h: &TensorHandle) -> Result<TensorHandle, Error> {
        self.reduce(h, &[h.rows, h.cols], None).map(|v| v.storage)
    }

    pub fn sum_axis(&mut self, h: &TensorHandle, axis: usize) -> Result<TensorHandle, Error> {
        self.reduce(h, &[h.rows, h.cols], Some(axis))
            .map(|v| v.storage)
    }

    /// Reduce one axis or all axes, keeping reduced dimensions at extent one.
    pub fn sum_dyn(
        &mut self,
        h: &TensorDynHandle,
        axis: Option<usize>,
    ) -> Result<TensorDynHandle, Error> {
        self.reduce(&h.storage, h.shape(), axis)
    }

    fn reduce(
        &mut self,
        h: &TensorHandle,
        shape: &[usize],
        axis: Option<usize>,
    ) -> Result<TensorDynHandle, Error> {
        self.check(h)?;
        if h.dtype != Dtype::F64 {
            return Err(failure("sum requires f64"));
        }
        let mut shape = shape.to_vec();
        let (width, stride) = if let Some(i) = axis {
            if i >= shape.len() {
                return Err(failure("sum axis out of range"));
            }
            let width = std::mem::replace(&mut shape[i], 1);
            let stride = shape[i + 1..].iter().try_fold(1, |n, &d| area(n, d))?;
            (width, stride)
        } else {
            shape.fill(1);
            (area(h.rows, h.cols)?, 1)
        };
        let count = dyn_count(&shape)?;
        // Dynamic storage is always flat; static rows survive only a column reduction.
        let rows = if axis == Some(1) { h.rows } else { 1 };
        let dims = [(count / stride) as u32, width as u32, stride as u32];
        let storage = self.create(
            [10, h.id, rows as u32],
            Dtype::F64,
            rows,
            count / rows,
            bytemuck::cast_slice(&dims),
        )?;
        Ok(TensorDynHandle { storage, shape })
    }

    pub fn broadcast_add(
        &mut self,
        a: &TensorHandle,
        b: &TensorHandle,
    ) -> Result<TensorHandle, Error> {
        self.broadcast(a, &[a.rows, a.cols], b, &[b.rows, b.cols])
            .map(|v| v.storage)
    }

    pub fn broadcast_add_dyn(
        &mut self,
        a: &TensorDynHandle,
        b: &TensorDynHandle,
    ) -> Result<TensorDynHandle, Error> {
        self.broadcast(&a.storage, a.shape(), &b.storage, b.shape())
    }

    fn broadcast(
        &mut self,
        a: &TensorHandle,
        left: &[usize],
        b: &TensorHandle,
        right: &[usize],
    ) -> Result<TensorDynHandle, Error> {
        self.check(a)?;
        self.check(b)?;
        if a.dtype != Dtype::F64 || b.dtype != Dtype::F64 {
            return Err(failure("broadcast add requires f64"));
        }
        let mut dims = [[1u32; MAX_RANK]; 2];
        for (dst, src) in dims.iter_mut().zip([left, right]) {
            for (d, &s) in dst.iter_mut().rev().zip(src.iter().rev()) {
                *d = s as u32;
            }
        }
        let mut shape = Vec::new();
        let padding = MAX_RANK - left.len().max(right.len());
        for (m, n) in dims[0].into_iter().zip(dims[1]).skip(padding) {
            if m != n && m != 1 && n != 1 {
                return Err(failure("broadcast shape mismatch"));
            }
            shape.push(m.max(n) as usize);
        }
        let count = dyn_count(&shape)?;
        let rows = a.rows.max(b.rows);
        let storage = self.create(
            [11, a.id, b.id],
            Dtype::F64,
            rows,
            count / rows,
            bytemuck::cast_slice(&dims),
        )?;
        Ok(TensorDynHandle { storage, shape })
    }

    pub fn transpose(&mut self, h: &TensorHandle) -> Result<TensorHandle, Error> {
        self.check(h)?;
        if h.dtype != Dtype::F64 {
            return Err(failure("transpose requires f64"));
        }
        let _cells = area(h.rows, h.cols)?;
        let mut id = 0u32;
        let header_arr = [16u32, 15, h.id, 0, 0];
        let header = bytemuck::cast_slice(&header_arr);
        self.exchange(header, &[], bytemuck::bytes_of_mut(&mut id))?;
        if id == 0 {
            return Err(failure("transpose failed"));
        }
        self.register(id, Dtype::F64, h.cols, h.rows)
    }

    /// Device-resident elementwise `a - b` (f64). Mirrors `transpose`.
    pub fn sub(&mut self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle, Error> {
        self.check(a)?;
        self.check(b)?;
        if a.shape() != b.shape() {
            return Err(failure("sub shape mismatch"));
        }
        if a.dtype != Dtype::F64 || b.dtype != Dtype::F64 {
            return Err(failure("sub requires f64"));
        }
        let mut id = 0u32;
        let header_arr = [16u32, 24, a.id, b.id, 0];
        let header = bytemuck::cast_slice(&header_arr);
        self.exchange(header, &[], bytemuck::bytes_of_mut(&mut id))?;
        if id == 0 {
            return Err(failure("sub failed"));
        }
        self.register(id, Dtype::F64, a.rows, a.cols)
    }

    /// Device-resident elementwise `a * b` (f64). Mirrors `transpose`.
    pub fn mul(&mut self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle, Error> {
        self.check(a)?;
        self.check(b)?;
        if a.shape() != b.shape() {
            return Err(failure("mul shape mismatch"));
        }
        if a.dtype != Dtype::F64 || b.dtype != Dtype::F64 {
            return Err(failure("mul requires f64"));
        }
        let mut id = 0u32;
        let header_arr = [16u32, 25, a.id, b.id, 0];
        let header = bytemuck::cast_slice(&header_arr);
        self.exchange(header, &[], bytemuck::bytes_of_mut(&mut id))?;
        if id == 0 {
            return Err(failure("mul failed"));
        }
        self.register(id, Dtype::F64, a.rows, a.cols)
    }

    /// Device-resident sigmoid (f64). Mirrors `transpose`.
    pub fn sigmoid(&mut self, h: &TensorHandle) -> Result<TensorHandle, Error> {
        self.check(h)?;
        if h.dtype != Dtype::F64 {
            return Err(failure("sigmoid requires f64"));
        }
        let mut id = 0u32;
        let header_arr = [16u32, 30, h.id, 0, 0];
        let header = bytemuck::cast_slice(&header_arr);
        self.exchange(header, &[], bytemuck::bytes_of_mut(&mut id))?;
        if id == 0 {
            return Err(failure("sigmoid failed"));
        }
        self.register(id, Dtype::F64, h.rows, h.cols)
    }

    /// Device-resident tanh (f64). Mirrors `transpose`.
    pub fn tanh(&mut self, h: &TensorHandle) -> Result<TensorHandle, Error> {
        self.check(h)?;
        if h.dtype != Dtype::F64 {
            return Err(failure("tanh requires f64"));
        }
        let mut id = 0u32;
        let header_arr = [16u32, 31, h.id, 0, 0];
        let header = bytemuck::cast_slice(&header_arr);
        self.exchange(header, &[], bytemuck::bytes_of_mut(&mut id))?;
        if id == 0 {
            return Err(failure("tanh failed"));
        }
        self.register(id, Dtype::F64, h.rows, h.cols)
    }

    pub fn download_dyn(&mut self, h: &TensorDynHandle) -> Result<Arg, Error> {
        Ok(Arg::TensorDyn {
            shape: h.shape.clone(),
            data: self.download(&h.storage)?,
        })
    }

    pub fn release_dyn(&mut self, h: &TensorDynHandle) -> Result<(), Error> {
        self.release(&h.storage)
    }

    pub fn telemetry(&mut self) -> Result<Telemetry, Error> {
        let mut stats = [0u64; 9];
        self.exchange(
            bytemuck::cast_slice(&[16u32, 6, 0, 0, 0]),
            &[],
            bytemuck::cast_slice_mut(&mut stats),
        )?;
        let [live_bytes, reserved_bytes, peak_reserved_bytes, allocations, reuses, h2d_bytes, d2h_bytes, launches, work] =
            stats;
        Ok(Telemetry {
            live_bytes,
            reserved_bytes,
            peak_reserved_bytes,
            allocations,
            reuses,
            h2d_bytes,
            d2h_bytes,
            launches,
            work,
        })
    }
    pub fn close(mut self) -> Result<(), Error> {
        self.exchange(&[0; 4], &[], &mut [])?;
        let end = Instant::now() + self.timeout;
        while Instant::now() < end {
            if let Some(status) = self.child.try_wait().map_err(failure)? {
                return if status.success() {
                    Ok(())
                } else {
                    Err(failure(status))
                };
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Err(failure("worker exit timeout"))
    }

    /// Switch to MNG4 protocol (ReverseArena) for VJP operations.
    /// Returns a handle to the VJP arena session.
    pub fn enter_vjp(&mut self) -> Result<VjpArena<'_>, Error> {
        self.exchange(b"MNG4", &[], &mut [])?;
        Ok(VjpArena { session: self })
    }
}

/// Handle for MNG4 ReverseArena operations.
/// The arena is bound to the parent ResidentSession lifetime.
pub struct VjpArena<'a> {
    session: &'a mut ResidentSession,
}

impl<'a> VjpArena<'a> {
    /// Upload a float matrix for VJP (op 1).
    pub fn upload(
        &mut self,
        rows: usize,
        cols: usize,
        data: &[f32],
    ) -> Result<TensorHandle, Error> {
        if rows == 0 || cols == 0 {
            return Err(failure("VJP upload requires positive dimensions"));
        }
        if rows > 3 * 2048 || cols > 2048 {
            return Err(failure("VJP extent limit exceeded"));
        }
        let count = rows * cols;
        if count != data.len() {
            return Err(failure("VJP upload length mismatch"));
        }
        for &v in data {
            if !v.is_finite() {
                return Err(failure("nonfinite VJP input"));
            }
        }
        let mut id = 0u32;
        let payload_len = (count * 4) as u32;
        let header_arr = [16 + payload_len, 1, rows as u32, cols as u32, 0];
        let header = bytemuck::cast_slice(&header_arr);
        self.session.exchange(
            header,
            bytemuck::cast_slice(data),
            bytemuck::bytes_of_mut(&mut id),
        )?;
        if id == 0 {
            return Err(failure("invalid VJP upload response"));
        }
        self.session.register(id, Dtype::F64, rows, cols)
    }

    /// Download a float matrix from VJP (op 2).
    pub fn download(&mut self, h: &TensorHandle) -> Result<Vec<f32>, Error> {
        self.session.check(h)?;
        let mut out = vec![0.0f32; h.rows * h.cols];
        let header_arr = [16u32, 2, h.id, 0, 0];
        let header = bytemuck::cast_slice(&header_arr);
        self.session
            .exchange(header, &[], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Cross-entropy VJP (op 3).
    /// `logits` is [T, C], `targets` is [T] with class indices.
    /// Returns gradient dL/dlogits [T, C].
    pub fn cross_entropy_vjp(
        &mut self,
        logits: &TensorHandle,
        targets: &[u8],
    ) -> Result<TensorHandle, Error> {
        self.session.check(logits)?;
        let t = logits.rows;
        let c = logits.cols;
        if targets.len() != t {
            return Err(failure("CE VJP target length mismatch"));
        }
        if c > 1024 {
            return Err(failure("CE VJP class limit exceeded"));
        }
        let mut id = 0u32;
        let payload_len = t as u32;
        let header_arr = [16 + payload_len, 3, logits.id, 0, 0];
        let header = bytemuck::cast_slice(&header_arr);
        self.session
            .exchange(header, targets, bytemuck::bytes_of_mut(&mut id))?;
        if id == 0 {
            return Err(failure("nonfinite CE gradient"));
        }
        self.session.register(id, Dtype::F64, t, c)
    }

    /// Affine VJP: Y = X W + b (op 4).
    /// `x` is [T, E], `w` is [H, E], `dy` is [T, H].
    /// Returns (dx [T, E], dw [H, E], db [H]).
    pub fn affine_vjp(
        &mut self,
        x: &TensorHandle,
        w: &TensorHandle,
        dy: &TensorHandle,
    ) -> Result<(TensorHandle, TensorHandle, TensorHandle), Error> {
        self.session.check(x)?;
        self.session.check(w)?;
        self.session.check(dy)?;
        let t = x.rows;
        let e = x.cols;
        let h = w.rows;
        if w.cols != e || dy.rows != t || dy.cols != h {
            return Err(failure("affine VJP shape mismatch"));
        }
        if h > 1024 {
            return Err(failure("affine VJP hidden limit exceeded"));
        }
        let mut ids = [0u32; 3];
        let header_arr = [16u32, 4, x.id, w.id, dy.id];
        let header = bytemuck::cast_slice(&header_arr);
        self.session
            .exchange(header, &[], bytemuck::cast_slice_mut(&mut ids))?;
        if ids == [0, 0, 0] {
            return Err(failure("nonfinite affine gradient"));
        }
        let dx = self.session.register(ids[0], Dtype::F64, t, e)?;
        let dw = self.session.register(ids[1], Dtype::F64, h, e)?;
        let db = self.session.register(ids[2], Dtype::F64, 1, h)?;
        Ok((dx, dw, db))
    }

    /// GRU VJP (op 5).
    /// `x` is [T, E], `hs` is [T, H], `df` is [T, H].
    /// `z`, `r`, `n` are [T, H]. `wi` is [3H, E], `wh` is [3H, H].
    /// Returns (dx [T, E], dwi [3H, E], dwh [3H, H], db [3H]).
    /// GRU VJP (op 5).
    /// `x` is [T, E], `hs` is [T, H], `df` is [T, H].
    /// `z`, `r`, `n` are [T, H]. `wi` is [3H, E], `wh` is [3H, H].
    /// Returns (dx [T, E], dwi [3H, E], dwh [3H, H], db [3H]).
    pub fn gru_vjp(
        &mut self,
        x: &TensorHandle,
        hs: &TensorHandle,
        df: &TensorHandle,
        gates: (&TensorHandle, &TensorHandle, &TensorHandle), // (z, r, n)
        wi: &TensorHandle,
        wh: &TensorHandle,
    ) -> Result<(TensorHandle, TensorHandle, TensorHandle, TensorHandle), Error> {
        let (z, r, n) = gates;
        for h in [x, hs, df, z, r, n, wi, wh] {
            self.session.check(h)?;
        }
        let t = hs.rows;
        let h_dim = hs.cols;
        let e = x.cols;
        if x.rows != t || df.rows != t || df.cols != h_dim {
            return Err(failure("GRU VJP shape mismatch"));
        }
        for gate in [z, r, n] {
            if gate.rows != t || gate.cols != h_dim {
                return Err(failure("GRU VJP gate shape mismatch"));
            }
        }
        if wi.rows != 3 * h_dim || wi.cols != e {
            return Err(failure("GRU VJP wi shape mismatch"));
        }
        if wh.rows != 3 * h_dim || wh.cols != h_dim {
            return Err(failure("GRU VJP wh shape mismatch"));
        }
        if e > 512 || h_dim > 2048 {
            return Err(failure("GRU VJP extent limit exceeded"));
        }
        let mut ids = [0u32; 4];
        let extra = [z.id, r.id, n.id, wi.id, wh.id];
        let header_arr = [36u32, 5, x.id, hs.id, df.id];
        let header = bytemuck::cast_slice(&header_arr);
        let mut payload = Vec::with_capacity(20);
        payload.extend_from_slice(bytemuck::cast_slice(&extra));
        self.session
            .exchange(header, &payload, bytemuck::cast_slice_mut(&mut ids))?;
        if ids == [0, 0, 0, 0] {
            return Err(failure("nonfinite GRU gradient"));
        }
        let dx = self.session.register(ids[0], Dtype::F64, t, e)?;
        let dwi = self.session.register(ids[1], Dtype::F64, 3 * h_dim, e)?;
        let dwh = self
            .session
            .register(ids[2], Dtype::F64, 3 * h_dim, h_dim)?;
        let db = self.session.register(ids[3], Dtype::F64, 1, 3 * h_dim)?;
        Ok((dx, dwi, dwh, db))
    }

    /// Patch VJP (op 6).
    /// `df` is [T, 1] (dctx per step), `patch_size` = b, `decay` in [0,1].
    /// Returns dlatent [num_patches, 1].
    pub fn patch_vjp(
        &mut self,
        df: &TensorHandle,
        patch_size: usize,
        decay: f32,
    ) -> Result<TensorHandle, Error> {
        self.session.check(df)?;
        let t = df.rows;
        if df.cols != 1 || patch_size == 0 || patch_size > t || !(0.0..=1.0).contains(&decay) {
            return Err(failure("patch VJP invalid parameters"));
        }
        let mut id = 0u32;
        let decay_bits = decay.to_bits();
        let header_arr = [16u32, 6, df.id, patch_size as u32, decay_bits];
        let header = bytemuck::cast_slice(&header_arr);
        self.session
            .exchange(header, &[], bytemuck::bytes_of_mut(&mut id))?;
        if id == 0 {
            return Err(failure("nonfinite patch gradient"));
        }
        let num_patches = t.div_ceil(patch_size);
        self.session.register(id, Dtype::F64, num_patches, 1)
    }

    /// Embedding VJP (op 7).
    /// `dx` is [T, E], `path` is [T] byte indices, `vocab` = C.
    /// Returns demb [C, E].
    pub fn embedding_vjp(
        &mut self,
        dx: &TensorHandle,
        path: &TensorHandle,
        vocab: usize,
    ) -> Result<TensorHandle, Error> {
        self.session.check(dx)?;
        self.session.check(path)?;
        let t = dx.rows;
        let e = dx.cols;
        if path.rows != t || path.cols != 1 || vocab == 0 || vocab > 1024 || e > 512 {
            return Err(failure("embedding VJP shape mismatch"));
        }
        let mut id = 0u32;
        let payload_len = t as u32;
        let header_arr = [16 + payload_len, 7, dx.id, path.id, vocab as u32];
        let header = bytemuck::cast_slice(&header_arr);
        let payload = vec![0u8; payload_len as usize];
        self.session
            .exchange(header, &payload, bytemuck::bytes_of_mut(&mut id))?;
        if id == 0 {
            return Err(failure("nonfinite embedding gradient"));
        }
        self.session.register(id, Dtype::F64, vocab, e)
    }
}

impl Drop for ResidentSession {
    fn drop(&mut self) {
        self.abort();
    }
}
