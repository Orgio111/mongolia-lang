//! Local multi-worker Ring-AllReduce Data Distributed Parallel (DDP) engine
//! using real OS threads (`std::thread::scope`) and `mpsc` ring channels.

use std::sync::mpsc;

/// Partition `len` elements across `world_size` contiguous chunks.
fn chunk_range(len: usize, world_size: usize, chunk_idx: usize) -> (usize, usize) {
    let base = len / world_size;
    let rem = len % world_size;
    let start = chunk_idx * base + chunk_idx.min(rem);
    let size = base + usize::from(chunk_idx < rem);
    (start, start + size)
}

/// Run real `(world_size - 1)` scatter-reduce + `(world_size - 1)` all-gather
/// Ring-AllReduce over OS threads and divide by `world_size`.
pub fn ring_allreduce_mean(
    world_size: usize,
    local_grads: Vec<Vec<f64>>,
) -> Result<Vec<Vec<f64>>, String> {
    if world_size == 0 || local_grads.len() != world_size {
        return Err("DDP world_size mismatch".into());
    }
    let len = local_grads[0].len();
    if local_grads.iter().any(|g| g.len() != len) {
        return Err("DDP gradient lengths must match across ranks".into());
    }
    if world_size == 1 || len == 0 {
        return Ok(local_grads);
    }
    let mut txs = Vec::with_capacity(world_size);
    let mut rxs = Vec::with_capacity(world_size);
    for _ in 0..world_size {
        let (tx, rx) = mpsc::channel::<Vec<f64>>();
        txs.push(tx);
        rxs.push(Some(rx));
    }
    // Each rank r sends to (r + 1) % world_size and receives from its own rx[r].
    let ring_txs: Vec<mpsc::Sender<Vec<f64>>> = (0..world_size)
        .map(|r| txs[(r + 1) % world_size].clone())
        .collect();
    drop(txs);

    let mut results: Vec<Option<Vec<f64>>> = vec![None; world_size];
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(world_size);
        for (rank, (tx, mut buf)) in ring_txs.into_iter().zip(local_grads).enumerate() {
            let rx = rxs[rank].take().expect("receiver present");
            handles.push(scope.spawn(move || -> Result<Vec<f64>, String> {
                // Phase 1: Scatter-reduce.
                for step in 0..(world_size - 1) {
                    let send_idx = (rank + world_size - step) % world_size;
                    let recv_idx = (rank + world_size - step - 1) % world_size;
                    let (ss, se) = chunk_range(len, world_size, send_idx);
                    tx.send(buf[ss..se].to_vec())
                        .map_err(|_| "DDP ring send closed".to_string())?;
                    let incoming = rx.recv().map_err(|_| "DDP ring recv closed".to_string())?;
                    let (rs, re) = chunk_range(len, world_size, recv_idx);
                    for (dst, src) in buf[rs..re].iter_mut().zip(incoming) {
                        *dst += src;
                    }
                }
                // Phase 2: All-gather.
                for step in 0..(world_size - 1) {
                    let send_idx = (rank + 1 + world_size - step) % world_size;
                    let recv_idx = (rank + world_size - step) % world_size;
                    let (ss, se) = chunk_range(len, world_size, send_idx);
                    tx.send(buf[ss..se].to_vec())
                        .map_err(|_| "DDP ring send closed".to_string())?;
                    let incoming = rx.recv().map_err(|_| "DDP ring recv closed".to_string())?;
                    let (rs, re) = chunk_range(len, world_size, recv_idx);
                    buf[rs..re].copy_from_slice(&incoming);
                }
                let inv = 1.0 / world_size as f64;
                for v in &mut buf {
                    *v *= inv;
                }
                Ok(buf)
            }));
        }
        for (rank, h) in handles.into_iter().enumerate() {
            let joined = h
                .join()
                .map_err(|_| "DDP worker thread panicked".to_string())??;
            results[rank] = Some(joined);
        }
        Ok::<(), String>(())
    })?;
    Ok(results
        .into_iter()
        .map(|r| r.expect("rank output"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_allreduce_two_and_four_workers_match_exact_mean() {
        for world_size in [2usize, 4usize] {
            let dim = 37usize; // intentionally not divisible by world_size
            let grads: Vec<Vec<f64>> = (0..world_size)
                .map(|r| {
                    (0..dim)
                        .map(|i| ((r * 13 + i * 7) as f64) * 0.125 - (r as f64))
                        .collect()
                })
                .collect();
            let expected: Vec<f64> = (0..dim)
                .map(|i| grads.iter().map(|g| g[i]).sum::<f64>() / world_size as f64)
                .collect();
            let synced = ring_allreduce_mean(world_size, grads).unwrap();
            for rank_g in &synced {
                let max_diff = rank_g
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_diff < 1e-12,
                    "world_size={world_size} max_diff={max_diff}"
                );
            }
            // Identical synced weights after an SGD step across ranks.
            let mut weights: Vec<Vec<f64>> = vec![vec![1.0; dim]; world_size];
            for (w, g) in weights.iter_mut().zip(&synced) {
                for (wi, &gi) in w.iter_mut().zip(g) {
                    *wi -= 0.05 * gi;
                }
            }
            for w in &weights[1..] {
                assert_eq!(w, &weights[0]);
            }
        }
    }
}
