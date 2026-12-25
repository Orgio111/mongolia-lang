#![forbid(unsafe_code)]
//! Unified Training Graph (`mn_ai::graph`):
//! - DAG execution nodes over `mn_ir::Device`
//! - Operator fusion (`MatMul + Bias + SiLU -> FusedLinearBiasSilu`, `RmsNorm + MatMul -> FusedRmsNormLinear`)
//! - Activation checkpointing markers (recompute segment during backward)
//! - Greedy interval-coloring liveness memory planner reducing peak activation buffer count

use mn_ir::Device;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphOp {
    MatMul,
    Bias,
    Silu,
    RmsNorm,
    CrossEntropy,
    FusedLinearBiasSilu,
    FusedRmsNormLinear,
}

#[derive(Clone, Debug)]
pub struct GraphNode {
    pub id: usize,
    pub op: GraphOp,
    pub inputs: Vec<usize>,
    pub output_bytes: usize,
    pub device: Device,
    pub checkpoint: bool,
}

#[derive(Clone, Debug, Default)]
pub struct TrainingGraph {
    pub nodes: Vec<GraphNode>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    pub naive_total_bytes: usize,
    pub planned_peak_bytes: usize,
    pub buffer_count: usize,
    pub assignments: Vec<usize>,
}

impl TrainingGraph {
    pub fn add_node(
        &mut self,
        op: GraphOp,
        inputs: Vec<usize>,
        output_bytes: usize,
        device: Device,
        checkpoint: bool,
    ) -> usize {
        let id = self.nodes.len();
        self.nodes.push(GraphNode {
            id,
            op,
            inputs,
            output_bytes,
            device,
            checkpoint,
        });
        id
    }

    /// Operator fusion pass reducing materialized intermediate buffers.
    pub fn fuse_ops(&self) -> (TrainingGraph, usize) {
        let mut out = TrainingGraph::default();
        let mut fused = 0usize;
        let mut skip = vec![false; self.nodes.len()];
        let mut remap = vec![0usize; self.nodes.len()];

        let mut i = 0usize;
        while i < self.nodes.len() {
            if skip[i] {
                i += 1;
                continue;
            }
            if i + 2 < self.nodes.len()
                && self.nodes[i].op == GraphOp::MatMul
                && self.nodes[i + 1].op == GraphOp::Bias
                && self.nodes[i + 2].op == GraphOp::Silu
                && self.nodes[i + 1].inputs == [self.nodes[i].id]
                && self.nodes[i + 2].inputs == [self.nodes[i + 1].id]
            {
                let inputs = self.nodes[i]
                    .inputs
                    .iter()
                    .map(|&x| remap.get(x).copied().unwrap_or(x))
                    .collect();
                let nid = out.add_node(
                    GraphOp::FusedLinearBiasSilu,
                    inputs,
                    self.nodes[i + 2].output_bytes,
                    self.nodes[i].device,
                    self.nodes[i].checkpoint || self.nodes[i + 2].checkpoint,
                );
                remap[i] = nid;
                remap[i + 1] = nid;
                remap[i + 2] = nid;
                skip[i + 1] = true;
                skip[i + 2] = true;
                fused += 1;
                i += 3;
                continue;
            }
            if i + 1 < self.nodes.len()
                && self.nodes[i].op == GraphOp::RmsNorm
                && self.nodes[i + 1].op == GraphOp::MatMul
                && self.nodes[i + 1].inputs.contains(&self.nodes[i].id)
            {
                let mut inputs = self.nodes[i].inputs.clone();
                for &x in &self.nodes[i + 1].inputs {
                    if x != self.nodes[i].id {
                        inputs.push(remap.get(x).copied().unwrap_or(x));
                    }
                }
                let nid = out.add_node(
                    GraphOp::FusedRmsNormLinear,
                    inputs,
                    self.nodes[i + 1].output_bytes,
                    self.nodes[i].device,
                    self.nodes[i].checkpoint,
                );
                remap[i] = nid;
                remap[i + 1] = nid;
                skip[i + 1] = true;
                fused += 1;
                i += 2;
                continue;
            }
            let inputs = self.nodes[i]
                .inputs
                .iter()
                .map(|&x| remap.get(x).copied().unwrap_or(x))
                .collect();
            let nid = out.add_node(
                self.nodes[i].op.clone(),
                inputs,
                self.nodes[i].output_bytes,
                self.nodes[i].device,
                self.nodes[i].checkpoint,
            );
            remap[i] = nid;
            i += 1;
        }
        (out, fused)
    }

    /// Greedy interval-coloring memory planner reusing dead activation buffers.
    pub fn plan_memory(&self) -> MemoryPlan {
        let n = self.nodes.len();
        let mut last_use = (0..n).collect::<Vec<_>>();
        for (idx, node) in self.nodes.iter().enumerate() {
            for &inp in &node.inputs {
                if inp < n {
                    last_use[inp] = last_use[inp].max(idx);
                }
            }
        }
        let naive_total_bytes: usize = self.nodes.iter().map(|nd| nd.output_bytes).sum();
        let mut buf_sizes: Vec<usize> = Vec::new();
        let mut buf_free_after: Vec<usize> = Vec::new();
        let mut assignments = vec![0usize; n];

        for (idx, node) in self.nodes.iter().enumerate() {
            let mut chosen = None;
            for b in 0..buf_sizes.len() {
                if buf_free_after[b] < idx && buf_sizes[b] >= node.output_bytes {
                    chosen = Some(b);
                    break;
                }
            }
            let b = if let Some(b) = chosen {
                b
            } else {
                buf_sizes.push(node.output_bytes);
                buf_free_after.push(0);
                buf_sizes.len() - 1
            };
            assignments[idx] = b;
            // Checkpointed boundary nodes only live until next step; interior nodes expire immediately after last use.
            buf_free_after[b] = if node.checkpoint { idx } else { last_use[idx] };
        }
        let planned_peak_bytes: usize = buf_sizes.iter().sum();
        MemoryPlan {
            naive_total_bytes,
            planned_peak_bytes,
            buffer_count: buf_sizes.len(),
            assignments,
        }
    }
}
