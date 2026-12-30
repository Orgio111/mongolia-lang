//! Multi-parameter reverse-mode N-D computation graph (tape) for AI & scientific AD.
//! Supports arbitrary-rank N-D broadcasting (`add`, `mul`), batched/2D `matmul`,
//! `rmsnorm`, numerically stable `softmax`, `silu`, `gelu`, and stable `cross_entropy`.

use crate::shape::{broadcast_shapes, compute_strides, matmul_shapes};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

#[derive(Clone, Debug)]
enum TapeOp {
    Input,
    Add(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Matmul(NodeId, NodeId),
    RmsNorm { x: NodeId, w: NodeId },
    Softmax(NodeId),
    Silu(NodeId),
    Gelu(NodeId),
    CrossEntropy { logits: NodeId, target: usize },
    Sum(NodeId),
}

#[derive(Clone, Debug)]
struct TapeNode {
    shape: Vec<usize>,
    data: Vec<f64>,
    op: TapeOp,
    /// Cached intermediates for exact analytical VJPs.
    cache: Vec<f64>,
}

/// Multi-parameter reverse-mode differentiation tape operating in strict `f64`.
#[derive(Clone, Debug, Default)]
pub struct Tape {
    nodes: Vec<TapeNode>,
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}

fn broadcast_index(
    out_idx: usize,
    out_shape: &[usize],
    in_shape: &[usize],
    in_strides: &[usize],
) -> usize {
    let mut rem = out_idx;
    let rank_diff = out_shape.len() - in_shape.len();
    let mut in_flat = 0usize;
    for d in (0..out_shape.len()).rev() {
        let coord = rem % out_shape[d];
        rem /= out_shape[d];
        if d >= rank_diff {
            let id = d - rank_diff;
            if in_shape[id] != 1 {
                in_flat += coord * in_strides[id];
            }
        }
    }
    in_flat
}

#[inline]
fn gelu_scalar(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let inner = c * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
fn gelu_deriv(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let inner = c * (x + 0.044_715 * x * x * x);
    let t = inner.tanh();
    let sech2 = 1.0 - t * t;
    let d_inner = c * (1.0 + 3.0 * 0.044_715 * x * x);
    0.5 * (1.0 + t) + 0.5 * x * sech2 * d_inner
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Numerically stable softmax over the last axis (row-wise).
pub fn stable_softmax_f64(logits: &[f64], last_dim: usize) -> Vec<f64> {
    assert!(last_dim > 0 && logits.len().is_multiple_of(last_dim));
    let mut out = vec![0.0f64; logits.len()];
    for (src, dst) in logits.chunks(last_dim).zip(out.chunks_mut(last_dim)) {
        let m = src.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0f64;
        for (o, &x) in dst.iter_mut().zip(src.iter()) {
            let e = (x - m).exp();
            *o = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for o in dst.iter_mut() {
            *o *= inv;
        }
    }
    out
}

/// Numerically stable cross-entropy loss for a single logit row and target class index.
pub fn stable_cross_entropy_f64(logits: &[f64], target: usize) -> Result<f64, String> {
    if target >= logits.len() || logits.is_empty() {
        return Err("E_SHAPE: cross_entropy target out of bounds".into());
    }
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = m + logits.iter().map(|&x| (x - m).exp()).sum::<f64>().ln();
    Ok(lse - logits[target])
}

impl Tape {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn value(&self, id: NodeId) -> &[f64] {
        &self.nodes[id.0].data
    }

    pub fn shape(&self, id: NodeId) -> &[usize] {
        &self.nodes[id.0].shape
    }

    pub fn param(&mut self, shape: Vec<usize>, data: Vec<f64>) -> Result<NodeId, String> {
        if shape.is_empty() || shape.contains(&0) || numel(&shape) != data.len() {
            return Err("E_SHAPE: param shape does not match data length".into());
        }
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            shape,
            data,
            op: TapeOp::Input,
            cache: Vec::new(),
        });
        Ok(id)
    }

    pub fn add(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, String> {
        let out_shape = broadcast_shapes(&self.nodes[a.0].shape, &self.nodes[b.0].shape)?;
        let sa = compute_strides(&self.nodes[a.0].shape);
        let sb = compute_strides(&self.nodes[b.0].shape);
        let n = numel(&out_shape);
        let mut out = vec![0.0f64; n];
        for (i, dst) in out.iter_mut().enumerate() {
            let ia = broadcast_index(i, &out_shape, &self.nodes[a.0].shape, &sa);
            let ib = broadcast_index(i, &out_shape, &self.nodes[b.0].shape, &sb);
            *dst = self.nodes[a.0].data[ia] + self.nodes[b.0].data[ib];
        }
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            shape: out_shape,
            data: out,
            op: TapeOp::Add(a, b),
            cache: Vec::new(),
        });
        Ok(id)
    }

    pub fn mul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, String> {
        let out_shape = broadcast_shapes(&self.nodes[a.0].shape, &self.nodes[b.0].shape)?;
        let sa = compute_strides(&self.nodes[a.0].shape);
        let sb = compute_strides(&self.nodes[b.0].shape);
        let n = numel(&out_shape);
        let mut out = vec![0.0f64; n];
        for (i, dst) in out.iter_mut().enumerate() {
            let ia = broadcast_index(i, &out_shape, &self.nodes[a.0].shape, &sa);
            let ib = broadcast_index(i, &out_shape, &self.nodes[b.0].shape, &sb);
            *dst = self.nodes[a.0].data[ia] * self.nodes[b.0].data[ib];
        }
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            shape: out_shape,
            data: out,
            op: TapeOp::Mul(a, b),
            cache: Vec::new(),
        });
        Ok(id)
    }

    /// Batched or 2D matmul `[..., M, K] @ [..., K, N] -> [..., M, N]`.
    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, String> {
        let ash = &self.nodes[a.0].shape;
        let bsh = &self.nodes[b.0].shape;
        let out_shape = matmul_shapes(ash, bsh)?;
        let m = ash[ash.len() - 2];
        let k = ash[ash.len() - 1];
        let n = bsh[bsh.len() - 1];
        let out_batch_shape = &out_shape[..out_shape.len() - 2];
        let batches = if out_batch_shape.is_empty() {
            1
        } else {
            numel(out_batch_shape)
        };
        let a_bsh = &ash[..ash.len() - 2];
        let b_bsh = &bsh[..bsh.len() - 2];
        let a_bs = compute_strides(a_bsh);
        let b_bs = compute_strides(b_bsh);
        let mut out = vec![0.0f64; batches * m * n];
        for bi in 0..batches {
            let ai = if a_bsh.is_empty() {
                0
            } else {
                broadcast_index(bi, out_batch_shape, a_bsh, &a_bs)
            };
            let bj = if b_bsh.is_empty() {
                0
            } else {
                broadcast_index(bi, out_batch_shape, b_bsh, &b_bs)
            };
            let a_off = ai * m * k;
            let b_off = bj * k * n;
            let o_off = bi * m * n;
            for i in 0..m {
                for kk in 0..k {
                    let av = self.nodes[a.0].data[a_off + i * k + kk];
                    for j in 0..n {
                        out[o_off + i * n + j] += av * self.nodes[b.0].data[b_off + kk * n + j];
                    }
                }
            }
        }
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            shape: out_shape,
            data: out,
            op: TapeOp::Matmul(a, b),
            cache: Vec::new(),
        });
        Ok(id)
    }

    pub fn rmsnorm(&mut self, x: NodeId, w: NodeId, eps: f64) -> Result<NodeId, String> {
        let xsh = self.nodes[x.0].shape.clone();
        let d = *xsh
            .last()
            .ok_or_else(|| "E_SHAPE: empty shape".to_owned())?;
        if self.nodes[w.0].shape != [d] {
            return Err("E_SHAPE: rmsnorm weight must have shape [last_dim]".into());
        }
        let rows = self.nodes[x.0].data.len() / d;
        let mut out = vec![0.0f64; rows * d];
        let mut rstd = vec![0.0f64; rows];
        for r in 0..rows {
            let row = &self.nodes[x.0].data[r * d..(r + 1) * d];
            let ms = row.iter().map(|&v| v * v).sum::<f64>() / d as f64;
            let inv = 1.0 / (ms + eps).sqrt();
            rstd[r] = inv;
            for j in 0..d {
                out[r * d + j] = row[j] * inv * self.nodes[w.0].data[j];
            }
        }
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            shape: xsh,
            data: out,
            op: TapeOp::RmsNorm { x, w },
            cache: rstd,
        });
        Ok(id)
    }

    pub fn softmax(&mut self, x: NodeId) -> Result<NodeId, String> {
        let xsh = self.nodes[x.0].shape.clone();
        let d = *xsh
            .last()
            .ok_or_else(|| "E_SHAPE: empty shape".to_owned())?;
        let out = stable_softmax_f64(&self.nodes[x.0].data, d);
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            shape: xsh,
            data: out,
            op: TapeOp::Softmax(x),
            cache: Vec::new(),
        });
        Ok(id)
    }

    pub fn silu(&mut self, x: NodeId) -> NodeId {
        let xsh = self.nodes[x.0].shape.clone();
        let out: Vec<f64> = self.nodes[x.0]
            .data
            .iter()
            .map(|&v| v * sigmoid(v))
            .collect();
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            shape: xsh,
            data: out,
            op: TapeOp::Silu(x),
            cache: Vec::new(),
        });
        id
    }

    pub fn gelu(&mut self, x: NodeId) -> NodeId {
        let xsh = self.nodes[x.0].shape.clone();
        let out: Vec<f64> = self.nodes[x.0]
            .data
            .iter()
            .map(|&v| gelu_scalar(v))
            .collect();
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            shape: xsh,
            data: out,
            op: TapeOp::Gelu(x),
            cache: Vec::new(),
        });
        id
    }

    pub fn cross_entropy(&mut self, logits: NodeId, target: usize) -> Result<NodeId, String> {
        let sh = &self.nodes[logits.0].shape;
        if sh.len() != 1 && !(sh.len() == 2 && sh[0] == 1) {
            return Err("E_SHAPE: cross_entropy expects [C] or [1, C] logits".into());
        }
        let loss = stable_cross_entropy_f64(&self.nodes[logits.0].data, target)?;
        let probs = stable_softmax_f64(&self.nodes[logits.0].data, self.nodes[logits.0].data.len());
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            shape: vec![1],
            data: vec![loss],
            op: TapeOp::CrossEntropy { logits, target },
            cache: probs,
        });
        Ok(id)
    }

    pub fn sum(&mut self, x: NodeId) -> NodeId {
        let s: f64 = self.nodes[x.0].data.iter().sum();
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            shape: vec![1],
            data: vec![s],
            op: TapeOp::Sum(x),
            cache: Vec::new(),
        });
        id
    }

    /// Reverse-mode backpropagation returning gradients for every node on the tape.
    pub fn backward(&self, loss: NodeId) -> Result<Vec<Vec<f64>>, String> {
        if numel(&self.nodes[loss.0].shape) != 1 {
            return Err("E_AD: backward requires scalar loss node".into());
        }
        let mut grads: Vec<Vec<f64>> = self
            .nodes
            .iter()
            .map(|n| vec![0.0f64; n.data.len()])
            .collect();
        grads[loss.0][0] = 1.0;

        for idx in (0..=loss.0).rev() {
            let dout = grads[idx].clone();
            if dout.iter().all(|&g| g == 0.0) {
                continue;
            }
            let node = &self.nodes[idx];
            match node.op {
                TapeOp::Input => {}
                TapeOp::Sum(x) => {
                    let g = dout[0];
                    for gx in grads[x.0].iter_mut() {
                        *gx += g;
                    }
                }
                TapeOp::Add(a, b) => {
                    let ash = &self.nodes[a.0].shape;
                    let bsh = &self.nodes[b.0].shape;
                    let sa = compute_strides(ash);
                    let sb = compute_strides(bsh);
                    for (i, &g) in dout.iter().enumerate() {
                        let ia = broadcast_index(i, &node.shape, ash, &sa);
                        let ib = broadcast_index(i, &node.shape, bsh, &sb);
                        grads[a.0][ia] += g;
                        grads[b.0][ib] += g;
                    }
                }
                TapeOp::Mul(a, b) => {
                    let ash = &self.nodes[a.0].shape;
                    let bsh = &self.nodes[b.0].shape;
                    let sa = compute_strides(ash);
                    let sb = compute_strides(bsh);
                    for (i, &g) in dout.iter().enumerate() {
                        let ia = broadcast_index(i, &node.shape, ash, &sa);
                        let ib = broadcast_index(i, &node.shape, bsh, &sb);
                        grads[a.0][ia] += g * self.nodes[b.0].data[ib];
                        grads[b.0][ib] += g * self.nodes[a.0].data[ia];
                    }
                }
                TapeOp::Matmul(a, b) => {
                    let ash = &self.nodes[a.0].shape;
                    let bsh = &self.nodes[b.0].shape;
                    let m = ash[ash.len() - 2];
                    let k = ash[ash.len() - 1];
                    let n = bsh[bsh.len() - 1];
                    let out_bsh = &node.shape[..node.shape.len() - 2];
                    let batches = if out_bsh.is_empty() {
                        1
                    } else {
                        numel(out_bsh)
                    };
                    let a_bsh = &ash[..ash.len() - 2];
                    let b_bsh = &bsh[..bsh.len() - 2];
                    let a_bs = compute_strides(a_bsh);
                    let b_bs = compute_strides(b_bsh);
                    for bi in 0..batches {
                        let ai = if a_bsh.is_empty() {
                            0
                        } else {
                            broadcast_index(bi, out_bsh, a_bsh, &a_bs)
                        };
                        let bj = if b_bsh.is_empty() {
                            0
                        } else {
                            broadcast_index(bi, out_bsh, b_bsh, &b_bs)
                        };
                        let a_off = ai * m * k;
                        let b_off = bj * k * n;
                        let o_off = bi * m * n;
                        for i in 0..m {
                            for j in 0..n {
                                let g = dout[o_off + i * n + j];
                                for kk in 0..k {
                                    grads[a.0][a_off + i * k + kk] +=
                                        g * self.nodes[b.0].data[b_off + kk * n + j];
                                    grads[b.0][b_off + kk * n + j] +=
                                        self.nodes[a.0].data[a_off + i * k + kk] * g;
                                }
                            }
                        }
                    }
                }
                TapeOp::RmsNorm { x, w } => {
                    let d = *self.nodes[x.0].shape.last().unwrap();
                    let rows = self.nodes[x.0].data.len() / d;
                    for r in 0..rows {
                        let inv = node.cache[r];
                        let xrow = &self.nodes[x.0].data[r * d..(r + 1) * d];
                        let dy = &dout[r * d..(r + 1) * d];
                        let mut dot = 0.0f64;
                        for j in 0..d {
                            let dxhat = dy[j] * self.nodes[w.0].data[j];
                            dot += dxhat * xrow[j] * inv;
                            grads[w.0][j] += dy[j] * xrow[j] * inv;
                        }
                        let mean_dot = dot / d as f64;
                        for j in 0..d {
                            let dxhat = dy[j] * self.nodes[w.0].data[j];
                            let xhat = xrow[j] * inv;
                            grads[x.0][r * d + j] += inv * (dxhat - xhat * mean_dot);
                        }
                    }
                }
                TapeOp::Softmax(x) => {
                    let d = *self.nodes[x.0].shape.last().unwrap();
                    let rows = node.data.len() / d;
                    for r in 0..rows {
                        let y = &node.data[r * d..(r + 1) * d];
                        let dy = &dout[r * d..(r + 1) * d];
                        let dot: f64 = y.iter().zip(dy.iter()).map(|(&a, &b)| a * b).sum();
                        for j in 0..d {
                            grads[x.0][r * d + j] += y[j] * (dy[j] - dot);
                        }
                    }
                }
                TapeOp::Silu(x) => {
                    for i in 0..node.data.len() {
                        let xv = self.nodes[x.0].data[i];
                        let s = sigmoid(xv);
                        grads[x.0][i] += dout[i] * (s + xv * s * (1.0 - s));
                    }
                }
                TapeOp::Gelu(x) => {
                    for i in 0..node.data.len() {
                        grads[x.0][i] += dout[i] * gelu_deriv(self.nodes[x.0].data[i]);
                    }
                }
                TapeOp::CrossEntropy { logits, target } => {
                    let g = dout[0];
                    for (j, &p) in node.cache.iter().enumerate() {
                        let t = if j == target { 1.0 } else { 0.0 };
                        grads[logits.0][j] += g * (p - t);
                    }
                }
            }
        }
        Ok(grads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_fd<F>(params: &[Vec<f64>], anal_grads: &[Vec<f64>], f: F, label: &str)
    where
        F: Fn(&[Vec<f64>]) -> f64,
    {
        let eps = 1e-6f64;
        let mut max_err = 0.0f64;
        for (pi, p) in params.iter().enumerate() {
            for j in 0..p.len() {
                let mut plus = params.to_vec();
                let mut minus = params.to_vec();
                plus[pi][j] += eps;
                minus[pi][j] -= eps;
                let fd = (f(&plus) - f(&minus)) / (2.0 * eps);
                let err = (fd - anal_grads[pi][j]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(
            max_err < 1e-7,
            "{label}: central finite-diff max_abs_err={max_err:.3e} >= 1e-7"
        );
    }

    #[test]
    fn multiparam_graph_finite_difference_all_ops() {
        let x0 = vec![0.4, -0.7, 1.1, -0.2, 0.5, 0.3]; // [2, 3]
        let w0 = vec![0.3, -0.5, 0.2, 0.8, -0.4, 0.6]; // [3, 2]
        let b0 = vec![0.1, -0.2]; // [2] broadcast add
        let g0 = vec![1.2, 0.9]; // [2] rmsnorm gamma
        let s0 = vec![0.7, -0.3]; // [2] broadcast mul
        let c0 = vec![0.5, -0.8, 0.2, 0.4, -0.1, 0.9]; // [2, 3]
        let params = vec![x0, w0, b0, g0, s0, c0];

        let run = |ps: &[Vec<f64>]| {
            let mut tape = Tape::new();
            let x = tape.param(vec![2, 3], ps[0].clone()).unwrap();
            let w = tape.param(vec![3, 2], ps[1].clone()).unwrap();
            let b = tape.param(vec![2], ps[2].clone()).unwrap();
            let g = tape.param(vec![2], ps[3].clone()).unwrap();
            let s = tape.param(vec![2], ps[4].clone()).unwrap();
            let c = tape.param(vec![2, 3], ps[5].clone()).unwrap();
            let h1 = tape.matmul(x, w).unwrap();
            let h2 = tape.add(h1, b).unwrap();
            let h3 = tape.rmsnorm(h2, g, 1e-5).unwrap();
            let h4 = tape.silu(h3);
            let h5 = tape.gelu(h4);
            let h6 = tape.mul(h5, s).unwrap();
            let h7 = tape.softmax(h6).unwrap();
            let h8 = tape.matmul(h7, c).unwrap();
            let loss = tape.sum(h8);
            let grads = tape.backward(loss).unwrap();
            (tape.value(loss)[0], grads)
        };

        let (_, all_grads) = run(&params);
        let p_grads: Vec<Vec<f64>> = (0..6).map(|i| all_grads[i].clone()).collect();
        check_fd(&params, &p_grads, |ps| run(ps).0, "multiparam_full_graph");
    }

    #[test]
    fn cross_entropy_extreme_logits_stability_and_grad() {
        for logits in [
            vec![1000.0, 1001.0, 999.0],
            vec![-1000.0, -1001.0, -999.0],
            vec![0.2, -0.5, 1.3],
        ] {
            let mut tape = Tape::new();
            let l = tape.param(vec![3], logits.clone()).unwrap();
            let loss = tape.cross_entropy(l, 1).unwrap();
            let val = tape.value(loss)[0];
            assert!(val.is_finite(), "nonfinite CE loss for {logits:?}: {val}");
            let grads = tape.backward(loss).unwrap();
            assert!(
                grads[l.0].iter().all(|g| g.is_finite()),
                "nonfinite CE grad for {logits:?}: {:?}",
                grads[l.0]
            );
            check_fd(
                &[logits],
                &[grads[l.0].clone()],
                |ps| {
                    let mut t = Tape::new();
                    let n = t.param(vec![3], ps[0].clone()).unwrap();
                    let lo = t.cross_entropy(n, 1).unwrap();
                    t.value(lo)[0]
                },
                "cross_entropy_fd",
            );
        }
        let p = stable_softmax_f64(&[1000.0, 1001.0, 999.0], 3);
        assert!(p.iter().all(|x| x.is_finite()));
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn batched_matmul_grad_check() {
        let a = vec![
            0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.2, -0.1, 0.3, 0.7, -0.2, 0.4,
        ]; // [2, 2, 3]
        let b = vec![0.3, -0.4, 0.5, 0.2, -0.1, 0.6]; // [1, 3, 2] broadcast batch
        let params = vec![a, b];
        let run = |ps: &[Vec<f64>]| {
            let mut tape = Tape::new();
            let na = tape.param(vec![2, 2, 3], ps[0].clone()).unwrap();
            let nb = tape.param(vec![1, 3, 2], ps[1].clone()).unwrap();
            let c = tape.matmul(na, nb).unwrap();
            let loss = tape.sum(c);
            let grads = tape.backward(loss).unwrap();
            (tape.value(loss)[0], grads)
        };
        let (_, grads) = run(&params);
        check_fd(
            &params,
            &[grads[0].clone(), grads[1].clone()],
            |ps| run(ps).0,
            "batched_matmul",
        );
    }
}
