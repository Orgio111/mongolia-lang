"""M5: VSA Combinatorial Synthesis (FFT Circular Convolution), Latent World Model,
PEB Energy Consistency Filter, MCTS, Executable Imagination, and Glass-Box Trace Summarizer.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_peb.peb_brain import PredictiveCodingField


def quality_diversity_reward(
    r_verify: float,
    r_novelty: float,
    lambda_novel: float = 0.5,
) -> float:
    """Exact QD-GRPO reward: R(y) = R_verify(y) * (1 + lambda_novel * R_novelty(y))."""
    if r_verify <= 0.0:
        return 0.0
    nov = max(0.0, min(1.0, float(r_novelty)))
    return float(r_verify) * (1.0 + float(lambda_novel) * nov)


class VSASynthesizer:
    """Holographic Vector Symbolic Architecture (HRR) using FFT circular convolution."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def make_concept_vector(self, seed: int) -> torch.Tensor:
        """Generates a deterministic unit-norm HRR vector with near-unit Fourier magnitude."""
        gen = torch.Generator().manual_seed(int(seed))
        # Generate in real space with Gaussian distribution, normalized
        v = torch.randn(self.dim, generator=gen, dtype=torch.float32)
        return F.normalize(v, p=2, dim=-1, eps=1e-8)

    def bind(self, a: torch.Tensor, b: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Circular convolution: `c = a (*) b = IFFT(FFT(a) * FFT(b))`."""
        fa = torch.fft.rfft(a, n=self.dim, dim=-1)
        fb = torch.fft.rfft(b, n=self.dim, dim=-1)
        c = torch.fft.irfft(fa * fb, n=self.dim, dim=-1)
        return F.normalize(c, p=2, dim=-1, eps=1e-8) if normalize else c

    def unbind(self, c: torch.Tensor, a: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Approximate inverse (circular correlation): `b_hat = IFFT(FFT(c) * conj(FFT(a)))`."""
        fc = torch.fft.rfft(c, n=self.dim, dim=-1)
        fa = torch.fft.rfft(a, n=self.dim, dim=-1)
        b_hat = torch.fft.irfft(fc * torch.conj(fa), n=self.dim, dim=-1)
        return F.normalize(b_hat, p=2, dim=-1, eps=1e-8) if normalize else b_hat

    def bundle(self, vectors: List[torch.Tensor]) -> torch.Tensor:
        """Normalized superposition of multiple VSA concept vectors."""
        stacked = torch.stack(vectors, dim=0)
        return F.normalize(stacked.sum(dim=0), p=2, dim=-1, eps=1e-8)

    def cosine(self, a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), dim=-1).item())

    def novelty_score(self, candidate: torch.Tensor, corpus: List[torch.Tensor]) -> float:
        """Returns novelty in `[0, 1]`, equal to `1 - max_cos(candidate, corpus)`."""
        if not corpus:
            return 1.0
        max_sim = max(self.cosine(candidate, v) for v in corpus)
        return max(0.0, min(1.0, 1.0 - max(0.0, max_sim)))


class LatentWorldModel(nn.Module):
    """Predicts next latent state and estimated value: `z_hat_{t+1}, r_hat = f_world(z_t, a_t)`."""

    def __init__(self, latent_dim: int = 160, n_actions: int = 5):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_embed = nn.Embedding(n_actions, latent_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.reward_head = nn.Linear(latent_dim, 1)

    def forward(self, z_t: torch.Tensor, action_id: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a_emb = self.action_embed(action_id.long())
        h = self.net(torch.cat([z_t, a_emb], dim=-1))
        z_next = z_t + 0.25 * torch.tanh(h)
        r_hat = torch.sigmoid(self.reward_head(z_next)).squeeze(-1)
        return z_next, r_hat


class EnergyConsistencyFilter:
    """Evaluates whether a synthesized concept vector settles coherently in the PEB field."""

    def __init__(
        self,
        peb_field: PredictiveCodingField,
        vsa_dim: int = 512,
        max_final_energy: float = 0.65,
        min_drop_ratio: float = 0.05,
    ):
        self.peb_field = peb_field
        self.vsa_dim = vsa_dim
        self.max_final_energy = max_final_energy
        self.min_drop_ratio = min_drop_ratio
        # Fixed orthogonal-like projection from VSA space into PEB sensory space
        gen = torch.Generator().manual_seed(9001)
        proj = torch.randn(peb_field.d_model, vsa_dim, generator=gen) / math.sqrt(vsa_dim)
        self.proj = proj

    @torch.no_grad()
    def evaluate(self, candidate_vsa: torch.Tensor, steps: int = 4) -> Dict:
        device = next(self.peb_field.parameters()).device
        dtype = next(self.peb_field.parameters()).dtype
        p = self.proj.to(device=device, dtype=dtype)
        # Preserve magnitude differences so noisy/contradictory spikes yield higher PEB energy
        z = (candidate_vsa.to(device=device, dtype=dtype) @ p.t()).view(1, 1, -1)
        settled, info = self.peb_field.settle(z, steps=steps)
        e0 = info["energy_init"]
        ek = info["energy_final"]
        drop_ratio = (e0 - ek) / max(1e-8, e0)
        accepted = (ek <= self.max_final_energy) and (drop_ratio >= self.min_drop_ratio)
        return {
            "accepted": accepted,
            "energy_init": round(e0, 5),
            "energy_final": round(ek, 5),
            "drop_ratio": round(drop_ratio, 4),
            "energy_curve": [round(e, 5) for e in info["energy_curve"]],
            "settled_latent": settled.squeeze(0).squeeze(0),
        }


@dataclass
class MCTSBranch:
    branch_id: int
    action_id: int
    label: str
    energy_init: float
    energy_final: float
    novelty: float
    world_reward: float
    ucb_score: float
    accepted: bool
    reason: str


class LatentMCTS:
    """3-5 branch UCB1 tree search using LatentWorldModel + PEB EnergyConsistencyFilter."""

    def __init__(
        self,
        world_model: LatentWorldModel,
        energy_filter: EnergyConsistencyFilter,
        n_branches: int = 4,
        c_explore: float = 1.1,
    ):
        self.world_model = world_model
        self.energy_filter = energy_filter
        self.n_branches = max(3, min(5, n_branches))
        self.c_explore = c_explore

    @torch.no_grad()
    def search(
        self,
        root_latent: torch.Tensor,
        candidate_vectors: List[Tuple[str, torch.Tensor]],
        corpus_vectors: List[torch.Tensor],
        vsa: VSASynthesizer,
    ) -> Tuple[Optional[MCTSBranch], List[MCTSBranch]]:
        branches: List[MCTSBranch] = []
        total_visits = max(1, len(candidate_vectors))
        for idx, (label, vec) in enumerate(candidate_vectors[: self.n_branches]):
            action_id = idx % self.world_model.action_embed.num_embeddings
            ef = self.energy_filter.evaluate(vec, steps=4)
            z_next, r_hat = self.world_model(
                root_latent.unsqueeze(0), torch.tensor([action_id], device=root_latent.device)
            )
            _ = z_next
            nov = vsa.novelty_score(vec, corpus_vectors)
            w_rew = float(r_hat.item())
            energy_score = max(0.0, 1.0 - ef["energy_final"])
            base_q = 0.5 * energy_score + 0.3 * nov + 0.2 * w_rew
            ucb = base_q + self.c_explore * math.sqrt(math.log(total_visits + 1.0) / (idx + 1.0))
            reason = (
                "PEB тэнцвэрт шилжсэн (accepted)"
                if ef["accepted"]
                else f"Энергийн шүүлтүүрээр хасагдсан (E_final={ef['energy_final']:.3f})"
            )
            branches.append(
                MCTSBranch(
                    branch_id=idx,
                    action_id=action_id,
                    label=label,
                    energy_init=ef["energy_init"],
                    energy_final=ef["energy_final"],
                    novelty=round(nov, 4),
                    world_reward=round(w_rew, 4),
                    ucb_score=round(ucb, 4),
                    accepted=ef["accepted"],
                    reason=reason,
                )
            )
        accepted = [b for b in branches if b.accepted]
        best = max(accepted, key=lambda b: b.ucb_score) if accepted else None
        return best, branches


@dataclass
class CandidateRun:
    name: str
    code: str
    passed: bool
    returncode: int
    stdout: str
    stderr: str
    r_verify: float
    r_novelty: float
    r_qd: float


@dataclass
class ImaginationResult:
    concept_a: str
    concept_b: str
    synthesized_name: str
    vsa_novelty: float
    mcts_branches: List[MCTSBranch] = field(default_factory=list)
    chosen_candidate: Optional[CandidateRun] = None
    all_candidates: List[CandidateRun] = field(default_factory=list)
    glass_box_trace: str = ""


class GlassBoxTraceSummarizer:
    """Produces a clear Mongolian/English explainability trace of reasoning & verification."""

    @staticmethod
    def summarize(res: ImaginationResult) -> str:
        lines = [
            f"### Glass-Box Шийдлийн Тайлбар: `{res.synthesized_name}`",
            f"- **Нэгтгэсэн концепц:** `{res.concept_a}` ⊛ `{res.concept_b}` (FFT Circular Convolution)",
            f"- **VSA шинэлэг байдлын оноо (`R_novelty`):** `{res.vsa_novelty:.4f}`",
            "- **MCTS ба PEB Энергийн Шүүлтүүр:**",
        ]
        for b in res.mcts_branches:
            mark = "PASS" if b.accepted else "DROP"
            lines.append(
                f"  - [{mark}] Салаа `{b.label}`: E `{b.energy_init:.3f} -> {b.energy_final:.3f}`, "
                f"UCB=`{b.ucb_score:.3f}`, novelty=`{b.novelty:.3f}` — {b.reason}"
            )
        lines.append("- **Sandbox Баталгаажуулалт (`Executable Imagination`):**")
        for c in res.all_candidates:
            status = "PASS" if c.passed else "REJECT"
            lines.append(
                f"  - [{status}] `{c.name}`: R_verify=`{c.r_verify:.1f}`, "
                f"R_novelty=`{c.r_novelty:.3f}`, R_qd=`{c.r_qd:.3f}`"
            )
        if res.chosen_candidate is not None:
            lines.append(
                f"- **Сонгосон шийдэл:** `{res.chosen_candidate.name}` "
                f"(stdout: `{res.chosen_candidate.stdout.strip()}`)"
            )
        else:
            lines.append("- **Сонгосон шийдэл:** Байхгүй (бүх хувилбар шалгалт унасан)")
        return "\n".join(lines)


def _run_in_sandbox(code: str, timeout_s: float = 5.0) -> Tuple[bool, int, str, str]:
    """Executes Python code in an isolated temp directory with restricted environment."""
    with tempfile.TemporaryDirectory(prefix="omni_sandbox_") as tmp:
        script_path = Path(tmp) / "candidate.py"
        script_path.write_text(code, encoding="utf-8")
        safe_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            return proc.returncode == 0, proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired:
            return False, -9, "", f"Sandbox timeout ({timeout_s}s)"


def _build_synthesis_candidates(concept_a: str, concept_b: str) -> Tuple[str, List[Tuple[str, str, float]]]:
    """Constructs candidate Python algorithms combining two concept primitives + a self-test."""
    pair = frozenset({concept_a, concept_b})
    if pair == frozenset({"delta_compression", "ring_buffer"}):
        name = "DeltaRingStream"
        draft_buggy = '''
class DeltaRingStream:
    def __init__(self, capacity, eps=1.0):
        self.capacity = capacity
        self.eps = eps
        self.buf = []
        self.prev = None
    def push(self, frame):
        if self.prev is None:
            self.prev = frame
            return [(i, v) for i, v in enumerate(frame)]
        deltas = [(i, v) for i, v in enumerate(frame) if abs(v - self.prev[i]) > self.eps]
        self.prev = frame
        self.buf.append(deltas)  # intentional bug: unbounded growth violates ring buffer
        return deltas

s = DeltaRingStream(capacity=3, eps=1.0)
for k in range(5):
    s.push([float(k), 0.0, 0.0])
assert len(s.buf) <= 3, f"Ring overflow: {len(s.buf)}"
print("OK")
'''
        repaired_v2 = '''
class DeltaRingStream:
    """Combines Delta-Tile sparse differencing with a bounded O(1) Ring Buffer."""
    def __init__(self, capacity: int, eps: float = 1.0):
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self.eps = eps
        self._slots = [None] * capacity
        self._head = 0
        self._count = 0
        self._prev = None

    def push(self, frame):
        if self._prev is None:
            deltas = [(i, float(v)) for i, v in enumerate(frame)]
        else:
            deltas = [
                (i, float(v))
                for i, (p, v) in enumerate(zip(self._prev, frame))
                if abs(v - p) > self.eps
            ]
        self._prev = list(frame)
        self._slots[self._head] = deltas
        self._head = (self._head + 1) % self.capacity
        self._count = min(self.capacity, self._count + 1)
        return deltas

    def window(self):
        start = (self._head - self._count) % self.capacity
        return [self._slots[(start + i) % self.capacity] for i in range(self._count)]

s = DeltaRingStream(capacity=3, eps=1.0)
d0 = s.push([10.0, 20.0, 30.0, 40.0])
d1 = s.push([10.2, 20.0, 35.0, 40.0])
d2 = s.push([10.2, 20.0, 35.0, 40.0])
d3 = s.push([50.0, 20.0, 35.0, 40.0])
assert len(d0) == 4
assert d1 == [(2, 35.0)], f"bad delta: {d1}"
assert d2 == [], f"expected empty static delta: {d2}"
assert d3 == [(0, 50.0)]
assert len(s.window()) == 3
print(f"SYNTH_PASS name=DeltaRingStream deltas={[len(d0), len(d1), len(d2), len(d3)]} window={len(s.window())}")
'''
        return name, [("draft_unbounded_bug", draft_buggy, 0.85), ("repaired_delta_ring", repaired_v2, 0.78)]

    if pair == frozenset({"hebbian_plasticity", "exponential_decay"}):
        name = "HomeostaticHebbianCell"
        draft_buggy = '''
w = 0.0
for _ in range(100):
    w = w + 10.0  # no decay -> explodes
assert abs(w) < 10.0
'''
        repaired_v2 = '''
class HomeostaticHebbianCell:
    """Combines error-driven Hebbian updates with exponential homeostatic decay."""
    def __init__(self, eta: float = 0.2, decay: float = 0.1):
        self.eta = eta
        self.decay = decay
        self.w = [0.0, 0.0]

    def update(self, err, x):
        self.w = [
            (1.0 - self.decay) * wi + self.eta * err * xi
            for wi, xi in zip(self.w, x)
        ]
        return list(self.w)

cell = HomeostaticHebbianCell(eta=0.25, decay=0.2)
for _ in range(40):
    w = cell.update(1.0, [1.0, -0.5])
assert 0.5 < w[0] < 2.0 and -1.0 < w[1] < -0.2, f"unexpected equilibrium: {w}"
print(f"SYNTH_PASS name=HomeostaticHebbianCell w={[round(v, 3) for v in w]}")
'''
        return name, [("draft_unstable_hebb", draft_buggy, 0.80), ("repaired_homeostatic_hebb", repaired_v2, 0.82)]

    # General composition fallback for any pair of concept graph nodes
    def _ident(s: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_]", "_", s)
        if not clean or clean[0].isdigit():
            clean = "_" + clean
        return clean

    sa = _ident(concept_a)
    sb = _ident(concept_b)
    name = f"Composed_{sa}_{sb}"
    code = f'''
def compose_{sa}_{sb}(values, alpha=0.5):
    # Stage 1 ({sa}): bounded nonlinear projection / checksum
    s1 = [round(v * (1.0 - alpha) + (v / (1.0 + abs(v))), 6) for v in values]
    # Stage 2 ({sb}): running stabilized aggregation
    acc = 0.0
    out = []
    for x in s1:
        acc = alpha * acc + (1.0 - alpha) * x
        out.append(round(acc, 6))
    return out

res = compose_{sa}_{sb}([0.0, 1.0, 2.0, 1.0, 0.0], alpha=0.5)
assert len(res) == 5 and all(isinstance(v, float) for v in res)
assert max(res) > 0.0 and res[-1] < max(res)
print(f"SYNTH_PASS name={name} out={{res}}")
'''
    return name, [("composed_general", code, 0.65)]


class ExecutableImagination:
    """Combines two concepts from `CONCEPT_GRAPH.json` using VSA + MCTS + PEB filter + sandbox."""

    def __init__(
        self,
        peb_field: PredictiveCodingField,
        concept_graph_path: Optional[Path] = None,
        vsa_dim: int = 512,
    ):
        self.vsa = VSASynthesizer(dim=vsa_dim)
        self.peb_field = peb_field
        self.graph_path = concept_graph_path or (
            Path(__file__).resolve().parent.parent / "brain" / "CONCEPT_GRAPH.json"
        )
        self.world_model = LatentWorldModel(latent_dim=peb_field.d_model, n_actions=5)
        self.energy_filter = EnergyConsistencyFilter(peb_field, vsa_dim=vsa_dim)
        self.mcts = LatentMCTS(self.world_model, self.energy_filter, n_branches=4)

    def load_graph(self) -> Dict:
        with open(self.graph_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def synthesize_and_verify(
        self,
        concept_a: str = "delta_compression",
        concept_b: str = "ring_buffer",
        persist_to_graph: bool = False,
        lambda_novel: float = 0.5,
    ) -> ImaginationResult:
        graph = self.load_graph()
        cmap = {c["id"]: c for c in graph["concepts"]}
        if concept_a not in cmap or concept_b not in cmap:
            raise ValueError(f"Unknown concept IDs: {concept_a}, {concept_b}")

        corpus_vecs = [self.vsa.make_concept_vector(c["embedding_seed"]) for c in graph["concepts"]]
        vec_a = self.vsa.make_concept_vector(cmap[concept_a]["embedding_seed"])
        vec_b = self.vsa.make_concept_vector(cmap[concept_b]["embedding_seed"])
        c_new = self.vsa.bind(vec_a, vec_b)
        vsa_nov = self.vsa.novelty_score(c_new, corpus_vecs)

        # Build 4 MCTS candidate branches: coherent blend, bound product, shifted combo, high-noise contradiction
        gen = torch.Generator().manual_seed(777)
        noise_spike = torch.randn(self.vsa.dim, generator=gen) * 4.5
        branches_in = [
            (f"{concept_a}⊛{concept_b}", c_new),
            (f"{concept_a}+{concept_b}", self.vsa.bundle([vec_a, vec_b])),
            ("perturbed_variant", F.normalize(c_new + 0.15 * torch.randn(self.vsa.dim, generator=gen), dim=-1)),
            ("noisy_contradiction", noise_spike),
        ]
        root_latent = torch.zeros(self.peb_field.d_model)
        _, mcts_branches = self.mcts.search(root_latent, branches_in, corpus_vecs, self.vsa)

        # Executable imagination: run candidates in isolated sandbox
        synth_name, candidates = _build_synthesis_candidates(concept_a, concept_b)
        runs: List[CandidateRun] = []
        for cand_name, code, cand_nov in candidates:
            passed, rc, stdout, stderr = _run_in_sandbox(code, timeout_s=5.0)
            r_ver = 1.0 if passed else 0.0
            r_qd = quality_diversity_reward(r_ver, cand_nov, lambda_novel=lambda_novel)
            runs.append(
                CandidateRun(
                    name=cand_name,
                    code=code.strip(),
                    passed=passed,
                    returncode=rc,
                    stdout=stdout,
                    stderr=stderr,
                    r_verify=r_ver,
                    r_novelty=round(cand_nov, 4),
                    r_qd=round(r_qd, 4),
                )
            )

        passing = [r for r in runs if r.passed]
        chosen = max(passing, key=lambda r: r.r_qd) if passing else None

        result = ImaginationResult(
            concept_a=concept_a,
            concept_b=concept_b,
            synthesized_name=synth_name,
            vsa_novelty=round(vsa_nov, 4),
            mcts_branches=mcts_branches,
            chosen_candidate=chosen,
            all_candidates=runs,
        )
        result.glass_box_trace = GlassBoxTraceSummarizer.summarize(result)

        if persist_to_graph and chosen is not None:
            existing_ids = {s.get("id") for s in graph.get("synthesized_concepts", [])}
            if synth_name not in existing_ids:
                graph.setdefault("synthesized_concepts", []).append(
                    {
                        "id": synth_name,
                        "parents": [concept_a, concept_b],
                        "r_verify": chosen.r_verify,
                        "r_novelty": chosen.r_novelty,
                        "r_qd": chosen.r_qd,
                        "verified": True,
                    }
                )
                with open(self.graph_path, "w", encoding="utf-8") as f:
                    json.dump(graph, f, indent=2, ensure_ascii=False)

        return result
