"""M7: Sleep Cycle Continual Learner (50% Replay + rsLoRA + Schulman k3 Reverse KL + QD-GRPO),
Automated Regression & Rollback Gate, and low-power Homeostatic Heartbeat.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from omni_peb.bitnet import BitLinear158
from omni_peb.model import OmniPebModel
from omni_peb.optim_math import (
    clone_state_dict,
    grpo_loss,
    restore_state_dict,
    rsLoRALinear,
    schulman_k3_kl,
    stable_log_softmax,
)
from omni_peb.syncslot import EOC_TOKEN, PAD_TOKEN, encode_syncslot
from omni_peb.vsa_imagination import quality_diversity_reward


@dataclass
class VerifiedMemoryItem:
    label: str
    raw_bytes: bytes
    slots: np.ndarray
    r_verify: float = 1.0
    r_novelty: float = 0.5
    source: str = "tier2_verified"


@dataclass
class SleepCycleResult:
    decision: str  # "commit" or "rollback"
    reason: str
    label: str
    steps_run: int
    pre_target_bpb: float
    post_target_bpb: float
    pre_anchor_bpb: float
    post_anchor_bpb: float
    mean_kl: float
    qd_reward: float
    mix_new_frac: float
    mix_replay_frac: float
    n_adapters: int
    log_entries: List[str] = field(default_factory=list)


class ReplayBuffer:
    """Stores verified prior SyncSlot sequences and constructs exact 50/50 mixed batches."""

    def __init__(self, max_items: int = 128):
        self.max_items = max_items
        self.items: List[VerifiedMemoryItem] = []

    def add(self, item: VerifiedMemoryItem) -> None:
        if item.r_verify <= 0.0:
            raise ValueError("Refusing to add unverified item to ReplayBuffer")
        self.items.append(item)
        if len(self.items) > self.max_items:
            self.items = self.items[-self.max_items :]

    def build_50_50_batch(
        self,
        new_item: VerifiedMemoryItem,
        seq_len: int = 16,
        total_batch: int = 4,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        """Builds `[B, seq_len, 12]` batch with exact 50% new verified + 50% replay."""
        dev = device or torch.device("cpu")
        if total_batch < 2 or total_batch % 2 != 0:
            total_batch = 4
        half = total_batch // 2

        def _window(arr: np.ndarray, offset: int) -> Tuple[np.ndarray, np.ndarray]:
            need = seq_len + 1
            if arr.shape[0] < need:
                reps = (need // max(1, arr.shape[0])) + 1
                arr = np.tile(arr, (reps, 1))
            max_start = arr.shape[0] - need
            s = offset % max(1, max_start + 1)
            return arr[s : s + seq_len], arr[s + 1 : s + 1 + seq_len]

        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        # 50% new verified data
        for i in range(half):
            xw, yw = _window(new_item.slots, i)
            xs.append(xw)
            ys.append(yw)

        # 50% replay data (if empty, duplicate fallback is still recorded explicitly)
        replay_pool = self.items if self.items else [new_item]
        for i in range(half):
            rep_item = replay_pool[i % len(replay_pool)]
            xw, yw = _window(rep_item.slots, i)
            xs.append(xw)
            ys.append(yw)

        x_t = torch.from_numpy(np.stack(xs, axis=0).astype(np.int64)).to(dev)
        y_t = torch.from_numpy(np.stack(ys, axis=0).astype(np.int64)).to(dev)
        return x_t, y_t, 0.5, 0.5


def _eval_bpb(model: OmniPebModel, slots: np.ndarray, seq_len: int = 16, device: Optional[torch.device] = None) -> float:
    dev = device or next(model.parameters()).device
    need = seq_len + 1
    arr = slots
    if arr.shape[0] < need:
        reps = (need // max(1, arr.shape[0])) + 1
        arr = np.tile(arr, (reps, 1))
    x = torch.from_numpy(arr[:seq_len].astype(np.int64)).unsqueeze(0).to(dev)
    y = torch.from_numpy(arr[1 : 1 + seq_len].astype(np.int64)).unsqueeze(0).to(dev)
    with torch.no_grad():
        was_training = model.training
        model.eval()
        out = model(x, target_slots=y, k_max=1, peb_steps=2)
        if was_training:
            model.train()
    return float(out["bpb"])


class RegressionRollbackGate:
    """Automated safety gate: commits verified non-regressing updates, rolls back bit-for-bit otherwise."""

    def __init__(
        self,
        max_bpb_regression: float = 0.25,
        max_kl: float = 1.5,
        require_verified: bool = True,
        brain_log_path: Optional[Path] = None,
    ):
        self.max_bpb_regression = max_bpb_regression
        self.max_kl = max_kl
        self.require_verified = require_verified
        self.brain_log_path = brain_log_path

    def decide(
        self,
        *,
        r_verify: float,
        pre_target_bpb: float,
        post_target_bpb: float,
        pre_anchor_bpb: float,
        post_anchor_bpb: float,
        mean_kl: float,
    ) -> Tuple[str, str]:
        if self.require_verified and r_verify <= 0.0:
            return "rollback", f"Unverified/poisoned candidate rejected (R_verify={r_verify})"
        vals = (pre_target_bpb, post_target_bpb, pre_anchor_bpb, post_anchor_bpb, mean_kl)
        if not all(math.isfinite(v) for v in vals):
            return "rollback", "Non-finite metric (NaN/Inf) detected"
        if mean_kl > self.max_kl:
            return "rollback", f"Schulman k3 KL exceeded limit ({mean_kl:.4f} > {self.max_kl})"
        reg = post_anchor_bpb - pre_anchor_bpb
        if reg > self.max_bpb_regression:
            return "rollback", f"Anchor BPB regression exceeded limit (+{reg:.4f} > {self.max_bpb_regression})"
        return "commit", f"All gates passed (anchor ΔBPB={reg:+.4f}, target ΔBPB={post_target_bpb - pre_target_bpb:+.4f}, KL={mean_kl:.4f})"

    def log_commit(self, res: SleepCycleResult) -> None:
        if self.brain_log_path is None or not self.brain_log_path.exists():
            return
        entry = (
            f"\n- **[SleepCycle COMMIT]** `{res.label}`: "
            f"target BPB `{res.pre_target_bpb:.3f} -> {res.post_target_bpb:.3f}`, "
            f"anchor BPB `{res.pre_anchor_bpb:.3f} -> {res.post_anchor_bpb:.3f}`, "
            f"k3 KL=`{res.mean_kl:.4f}`, QD=`{res.qd_reward:.3f}`"
        )
        with open(self.brain_log_path, "a", encoding="utf-8") as f:
            f.write(entry)


class SleepConsolidator:
    """Consolidates Tier-2 verified knowledge via rsLoRA + Schulman k3 Reverse KL + QD-GRPO."""

    def __init__(
        self,
        model: OmniPebModel,
        replay_buffer: ReplayBuffer,
        anchor_slots: np.ndarray,
        *,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        kl_beta: float = 0.15,
        grpo_weight: float = 0.05,
        lr: float = 2e-3,
        steps: int = 12,
        seq_len: int = 16,
        gate: Optional[RegressionRollbackGate] = None,
    ):
        self.model = model
        self.replay_buffer = replay_buffer
        self.anchor_slots = anchor_slots
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.kl_beta = kl_beta
        self.grpo_weight = grpo_weight
        self.lr = lr
        self.steps = steps
        self.seq_len = seq_len
        self.gate = gate or RegressionRollbackGate()

    def _attach_rslora(self) -> List[Tuple[nn.Module, str, nn.Module, rsLoRALinear]]:
        wrapped: List[Tuple[nn.Module, str, nn.Module, rsLoRALinear]] = []
        for blk in self.model.backbone.blocks:
            mixer = blk.mixer
            for attr in ("q_proj", "o_proj"):
                if hasattr(mixer, attr):
                    orig = getattr(mixer, attr)
                    if isinstance(orig, (nn.Linear, BitLinear158)):
                        adapter = rsLoRALinear(orig, rank=self.lora_rank, alpha=self.lora_alpha)
                        setattr(mixer, attr, adapter)
                        wrapped.append((mixer, attr, orig, adapter))
        return wrapped

    @staticmethod
    def _detach_rslora(
        wrapped: List[Tuple[nn.Module, str, nn.Module, rsLoRALinear]],
        merge: bool,
    ) -> None:
        for parent, attr, orig, adapter in wrapped:
            if merge:
                adapter.merge()
            # Re-enable grads on base parameters cleanly
            for p in orig.parameters():
                p.requires_grad_(True)
            setattr(parent, attr, orig)

    def consolidate(
        self,
        candidate: VerifiedMemoryItem,
        *,
        persist_log: bool = False,
    ) -> SleepCycleResult:
        device = next(self.model.parameters()).device
        was_training = self.model.training
        orig_req_grad = {id(p): p.requires_grad for p in self.model.parameters()}
        pre_snapshot = clone_state_dict(self.model)
        pre_target_bpb = _eval_bpb(self.model, candidate.slots, seq_len=self.seq_len, device=device)
        pre_anchor_bpb = _eval_bpb(self.model, self.anchor_slots, seq_len=self.seq_len, device=device)
        qd_rew = quality_diversity_reward(candidate.r_verify, candidate.r_novelty, lambda_novel=0.5)

        # Hard pre-check for unverified/poisoned candidate: never pollute weights!
        if self.gate.require_verified and candidate.r_verify <= 0.0:
            restore_state_dict(self.model, pre_snapshot)
            self.model.train(was_training)
            return SleepCycleResult(
                decision="rollback",
                reason=f"Poisoned/unverified batch blocked pre-training (R_verify={candidate.r_verify})",
                label=candidate.label,
                steps_run=0,
                pre_target_bpb=round(pre_target_bpb, 4),
                post_target_bpb=round(pre_target_bpb, 4),
                pre_anchor_bpb=round(pre_anchor_bpb, 4),
                post_anchor_bpb=round(pre_anchor_bpb, 4),
                mean_kl=0.0,
                qd_reward=0.0,
                mix_new_frac=0.5,
                mix_replay_frac=0.5,
                n_adapters=0,
            )

        x_mix, y_mix, new_frac, rep_frac = self.replay_buffer.build_50_50_batch(
            candidate, seq_len=self.seq_len, total_batch=4, device=device
        )
        n_total = x_mix.shape[0]
        n_new = max(1, min(n_total, round(n_total * new_frac)))
        n_rep = n_total - n_new

        # Freeze reference logits prior to wrapping
        with torch.no_grad():
            self.model.eval()
            ref_out = self.model(x_mix, target_slots=y_mix, k_max=1, peb_steps=2)
            ref_logp_all = stable_log_softmax(ref_out["logits"].detach(), dim=-1)
            safe_y = y_mix.clamp(0, ref_logp_all.shape[-1] - 1)
            ref_tok_logp = ref_logp_all.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)

        wrapped: List[Tuple[nn.Module, str, nn.Module, rsLoRALinear]] = []
        wrapped_detached = False
        last_kl = 0.0
        steps_done = 0
        try:
            # Wrap backbone projections with rsLoRA (alpha / sqrt(r))
            for p in self.model.parameters():
                p.requires_grad_(False)
            wrapped = self._attach_rslora()
            lora_params: List[nn.Parameter] = []
            for _, _, _, ad in wrapped:
                ad.lora_a.requires_grad_(True)
                ad.lora_b.requires_grad_(True)
                lora_params.extend([ad.lora_a, ad.lora_b])

            opt = torch.optim.AdamW(lora_params, lr=self.lr, weight_decay=0.0)
            self.model.train()

            for _ in range(self.steps):
                opt.zero_grad(set_to_none=True)
                out = self.model(x_mix, target_slots=y_mix, k_max=1, peb_steps=2)
                logp_all = stable_log_softmax(out["logits"], dim=-1)
                cur_tok_logp = logp_all.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
                valid_mask = (y_mix != PAD_TOKEN).to(cur_tok_logp.dtype)

                kl_elem = schulman_k3_kl(cur_tok_logp, ref_tok_logp)
                kl_loss = (kl_elem * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)

                # QD-GRPO reward weighting over the mixed trajectories (new + replay)
                flat_new = cur_tok_logp.reshape(n_total, -1)
                flat_ref = ref_tok_logp.reshape(n_total, -1)
                flat_mask = valid_mask.reshape(n_total, -1)
                rewards = torch.tensor(
                    [qd_rew] * n_new + [1.0] * n_rep, device=device, dtype=flat_new.dtype
                )
                g_loss, _ = grpo_loss(flat_new, flat_ref, flat_ref, rewards, mask=flat_mask, kl_beta=0.04)

                loss = out["loss_ce"] + self.kl_beta * kl_loss + self.grpo_weight * g_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
                opt.step()
                last_kl = float(kl_loss.detach().item())
                steps_done += 1

            # Merge into base weights FIRST so post-gate BPB matches the actual merged model
            # (including BitLinear158 ternary re-quantization when ternary_alpha > 0).
            self._detach_rslora(wrapped, merge=True)
            wrapped_detached = True

            post_target_bpb = _eval_bpb(self.model, candidate.slots, seq_len=self.seq_len, device=device)
            post_anchor_bpb = _eval_bpb(self.model, self.anchor_slots, seq_len=self.seq_len, device=device)

            decision, reason = self.gate.decide(
                r_verify=candidate.r_verify,
                pre_target_bpb=pre_target_bpb,
                post_target_bpb=post_target_bpb,
                pre_anchor_bpb=pre_anchor_bpb,
                post_anchor_bpb=post_anchor_bpb,
                mean_kl=last_kl,
            )

            if decision == "commit":
                self.replay_buffer.add(candidate)
            else:
                restore_state_dict(self.model, pre_snapshot)
        finally:
            if not wrapped_detached:
                if wrapped:
                    self._detach_rslora(wrapped, merge=False)
                restore_state_dict(self.model, pre_snapshot)
            for p in self.model.parameters():
                p.requires_grad_(orig_req_grad.get(id(p), True))
            self.model.train(was_training)

        res = SleepCycleResult(
            decision=decision,
            reason=reason,
            label=candidate.label,
            steps_run=steps_done,
            pre_target_bpb=round(pre_target_bpb, 4),
            post_target_bpb=round(post_target_bpb, 4),
            pre_anchor_bpb=round(pre_anchor_bpb, 4),
            post_anchor_bpb=round(post_anchor_bpb, 4),
            mean_kl=round(last_kl, 5),
            qd_reward=round(qd_rew, 4),
            mix_new_frac=new_frac,
            mix_replay_frac=rep_frac,
            n_adapters=len(wrapped),
        )
        if decision == "commit" and persist_log:
            self.gate.log_commit(res)
        return res


class HomeostaticHeartbeat:
    """Low-power idle tick loop applying homeostatic W_plastic decay and triggering Sleep Cycles."""

    def __init__(
        self,
        consolidator: SleepConsolidator,
        decay_factor: float = 0.90,
        trigger_threshold: int = 1,
    ):
        self.consolidator = consolidator
        self.decay_factor = decay_factor
        self.trigger_threshold = trigger_threshold
        self.pending_queue: List[VerifiedMemoryItem] = []
        self.history: List[Dict] = []

    def enqueue(self, item: VerifiedMemoryItem) -> None:
        self.pending_queue.append(item)

    def run_ticks(self, n_ticks: int = 3, interval_s: float = 0.0) -> List[Dict]:
        results: List[Dict] = []
        for tick in range(n_ticks):
            pre_norm = self.consolidator.model.peb_field.plastic_norm()
            post_norm = self.consolidator.model.peb_field.apply_homeostatic_decay(
                self.decay_factor
            )
            sleep_decision = None
            if len(self.pending_queue) >= self.trigger_threshold:
                item = self.pending_queue.pop(0)
                s_res = self.consolidator.consolidate(item, persist_log=False)
                sleep_decision = {
                    "label": s_res.label,
                    "decision": s_res.decision,
                    "post_target_bpb": s_res.post_target_bpb,
                }
            rec = {
                "tick": tick + 1,
                "plastic_norm_before": round(pre_norm, 5),
                "plastic_norm_after": round(post_norm, 5),
                "queue_remaining": len(self.pending_queue),
                "sleep_cycle": sleep_decision,
            }
            results.append(rec)
            self.history.append(rec)
            if interval_s > 0.0 and tick < n_ticks - 1:
                time.sleep(interval_s)
        return results


def make_memory_item(
    label: str,
    text: str,
    r_verify: float = 1.0,
    r_novelty: float = 0.6,
) -> VerifiedMemoryItem:
    raw = text.encode("utf-8")
    return VerifiedMemoryItem(
        label=label,
        raw_bytes=raw,
        slots=encode_syncslot(raw),
        r_verify=r_verify,
        r_novelty=r_novelty,
    )
