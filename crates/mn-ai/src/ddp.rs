#![forbid(unsafe_code)]
//! Distributed Data Parallel (DDP) collective runtime:
//! - NCCL-compatible `Collective` trait
//! - Ring & Tree `AllReduce` over **real local TCP loopback sockets** (`127.0.0.1:0`)
//! - `BucketedReducer` packing multiple gradient tensors into fixed-size buckets

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;

pub trait Collective {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    fn allreduce_sum(&mut self, buf: &mut [f32]) -> Result<(), String>;
    fn allreduce_mean(&mut self, buf: &mut [f32]) -> Result<(), String> {
        self.allreduce_sum(buf)?;
        let inv = 1.0 / self.world_size() as f32;
        for x in buf.iter_mut() {
            *x *= inv;
        }
        Ok(())
    }
}

/// Pack multiple parameter gradient slices into contiguous buckets before AllReduce.
pub struct BucketedReducer {
    pub bucket_elems: usize,
}

impl BucketedReducer {
    pub fn new(bucket_elems: usize) -> Self {
        Self {
            bucket_elems: bucket_elems.max(1),
        }
    }

    pub fn reduce_mean<C: Collective>(
        &self,
        comm: &mut C,
        tensors: &mut [Vec<f32>],
    ) -> Result<usize, String> {
        let mut flat = Vec::new();
        let mut ranges = Vec::with_capacity(tensors.len());
        for t in tensors.iter() {
            let start = flat.len();
            flat.extend_from_slice(t);
            ranges.push((start, flat.len()));
        }
        let mut buckets = 0usize;
        for chunk in flat.chunks_mut(self.bucket_elems) {
            comm.allreduce_mean(chunk)?;
            buckets += 1;
        }
        for (t, (s, e)) in tensors.iter_mut().zip(ranges) {
            t.copy_from_slice(&flat[s..e]);
        }
        Ok(buckets)
    }
}

/// Real TCP Ring-AllReduce communicator (`127.0.0.1:0`).
pub struct TcpRingCollective {
    rank: usize,
    world: usize,
    send_right: TcpStream,
    recv_left: TcpStream,
}

impl TcpRingCollective {
    /// Bootstrap a `world_size`-rank ring over real loopback TCP sockets across worker threads.
    pub fn spawn_ring(world_size: usize) -> Result<Vec<Self>, String> {
        if world_size == 0 {
            return Err("world_size must be >= 1".into());
        }
        let mut listeners = Vec::with_capacity(world_size);
        let mut addrs: Vec<SocketAddr> = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let l = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("tcp bind: {e}"))?;
            addrs.push(l.local_addr().map_err(|e| e.to_string())?);
            listeners.push(l);
        }
        let mut handles = Vec::with_capacity(world_size);
        for (rank, listener) in listeners.into_iter().enumerate() {
            let next_addr = addrs[(rank + 1) % world_size];
            let (tx, rx) = mpsc::channel();
            let h = std::thread::spawn(move || -> Result<TcpStream, String> {
                let s = TcpStream::connect(next_addr).map_err(|e| format!("tcp connect: {e}"))?;
                s.set_nodelay(true).ok();
                tx.send(s).map_err(|e| e.to_string())?;
                let (accepted, _) = listener.accept().map_err(|e| format!("tcp accept: {e}"))?;
                accepted.set_nodelay(true).ok();
                Ok(accepted)
            });
            let send_right = rx.recv().map_err(|e| e.to_string())?;
            handles.push((rank, send_right, h));
        }
        let mut comms = Vec::with_capacity(world_size);
        for (rank, send_right, h) in handles {
            let recv_left = h.join().map_err(|_| "tcp ring accept panicked")??;
            comms.push(Self {
                rank,
                world: world_size,
                send_right,
                recv_left,
            });
        }
        Ok(comms)
    }
}

fn write_f32_slice(stream: &mut TcpStream, data: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    stream
        .write_all(&bytes)
        .map_err(|e| format!("tcp send: {e}"))
}

fn read_f32_slice(stream: &mut TcpStream, len: usize) -> Result<Vec<f32>, String> {
    let mut bytes = vec![0u8; len * 4];
    stream
        .read_exact(&mut bytes)
        .map_err(|e| format!("tcp recv: {e}"))?;
    let mut out = Vec::with_capacity(len);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

impl Collective for TcpRingCollective {
    fn rank(&self) -> usize {
        self.rank
    }
    fn world_size(&self) -> usize {
        self.world
    }

    /// Exact deterministic ring gather-reduce-broadcast so every rank ends bit-identical.
    fn allreduce_sum(&mut self, buf: &mut [f32]) -> Result<(), String> {
        if self.world == 1 || buf.is_empty() {
            return Ok(());
        }
        // Phase 1: gather all chunks around the ring and accumulate in deterministic rank order.
        let mut per_rank = vec![Vec::new(); self.world];
        per_rank[self.rank] = buf.to_vec();
        let mut send_buf = buf.to_vec();
        for step in 1..self.world {
            let src_rank = (self.rank + self.world - step) % self.world;
            // Send right & receive left concurrently via thread::scope to prevent deadlock on large buffers.
            let recv_buf = std::thread::scope(|s| -> Result<Vec<f32>, String> {
                let s_ref = &mut self.send_right;
                let sb = &send_buf;
                let h = s.spawn(move || write_f32_slice(s_ref, sb));
                let r = read_f32_slice(&mut self.recv_left, buf.len());
                h.join().map_err(|_| "tcp send panicked")??;
                r
            })?;
            per_rank[src_rank] = recv_buf.clone();
            send_buf = recv_buf;
        }
        // Sum strictly in rank order 0..world so floating-point bits are 100% identical across ranks.
        for i in 0..buf.len() {
            let mut sum = 0.0f32;
            for r in &per_rank {
                sum += r[i];
            }
            buf[i] = sum;
        }
        Ok(())
    }
}

/// Tree AllReduce over an in-memory reference slice (used for algorithm verification).
pub fn tree_allreduce_sum(rank_inputs: &[Vec<f32>]) -> Vec<f32> {
    if rank_inputs.is_empty() {
        return Vec::new();
    }
    let mut nodes: Vec<Vec<f32>> = rank_inputs.to_vec();
    let mut stride = 1usize;
    while stride < nodes.len() {
        for i in (0..nodes.len()).step_by(stride * 2) {
            if i + stride < nodes.len() {
                let right = nodes[i + stride].clone();
                for (a, b) in nodes[i].iter_mut().zip(right) {
                    *a += b;
                }
            }
        }
        stride *= 2;
    }
    nodes[0].clone()
}
