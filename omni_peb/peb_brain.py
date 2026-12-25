"""PEB (Predictive Equilibrium Brain): Predictive Coding Field, Fast-Weight Memory, and Looped Reasoning Core."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from omni_peb.backbone import Hybrid3to1Stack
from omni_peb.optim_math import RMSNorm


class FastWeightAssociativeMemory(nn.Module):
    """Online delta-rule fast-weight associative memory (`M_holo`).

    Update: `M_t = alpha_t * M_{t-1} + beta_t * (v_t - M_{t-1} k_t) k_t^T`
    """

    def __init__(self, d_model: int, mem_dim: int = 48):
        super().__init__()
        self.d_model = d_model
        self.mem_dim = mem_dim
        self.k_proj = nn.Linear(d_model, mem_dim, bias=False)
        self.v_proj = nn.Linear(d_model, mem_dim, bias=False)
        self.q_proj = nn.Linear(d_model, mem_dim, bias=False)
        self.out_proj = nn.Linear(mem_dim, d_model, bias=False)
        self.alpha_logit = nn.Parameter(torch.tensor(2.2))  # ~0.90 retention
        self.beta_logit = nn.Parameter(torch.tensor(-0.4))  # ~0.40 write rate
        self.register_buffer("memory", torch.zeros(mem_dim, mem_dim), persistent=False)

    @torch.no_grad()
    def reset_memory(self) -> None:
        self.memory.zero_()

    def read(self, x: torch.Tensor) -> torch.Tensor:
        q = F.normalize(self.q_proj(x), p=2, dim=-1, eps=1e-6)
        mem = self.memory.to(device=x.device, dtype=x.dtype)
        recalled = torch.matmul(q, mem.t())
        return self.out_proj(recalled)

    @torch.no_grad()
    def write_online(self, x: torch.Tensor, alpha_override: Optional[float] = None, beta_override: Optional[float] = None) -> float:
        """Backprop-free online delta-rule write into `M_holo`. Returns mean recall error norm."""
        flat = x.reshape(-1, self.d_model)
        k = F.normalize(self.k_proj(flat), p=2, dim=-1, eps=1e-6)
        v = self.v_proj(flat)
        alpha = float(torch.sigmoid(self.alpha_logit).item()) if alpha_override is None else alpha_override
        beta = float(torch.sigmoid(self.beta_logit).item()) if beta_override is None else beta_override
        mem = self.memory.to(device=x.device, dtype=x.dtype)
        err_sum = 0.0
        for t in range(k.shape[0]):
            kt = k[t]
            vt = v[t]
            pred = mem @ kt
            err = vt - pred
            err_sum += float(err.norm().item())
            mem = alpha * mem + beta * torch.outer(err, kt)
        # Keep memory norm bounded
        m_norm = float(mem.norm().item())
        if m_norm > 20.0:
            mem = mem * (20.0 / m_norm)
        self.memory.copy_(mem.to(self.memory.dtype))
        return err_sum / max(1, k.shape[0])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sequence-level differentiable fast-weight pass returning `(recalled, final_mem)`."""
        bsz, seq_len, _ = x.shape
        q = F.normalize(self.q_proj(x), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(x), p=2, dim=-1, eps=1e-6)
        v = self.v_proj(x)
        alpha = torch.sigmoid(self.alpha_logit)
        beta = torch.sigmoid(self.beta_logit)

        mem = self.memory.to(device=x.device, dtype=x.dtype).unsqueeze(0).expand(bsz, -1, -1).clone()
        outs: List[torch.Tensor] = []
        for t in range(seq_len):
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            pred = torch.bmm(mem, kt.unsqueeze(-1)).squeeze(-1)
            err = vt - pred
            mem = alpha * mem + beta * torch.bmm(err.unsqueeze(-1), kt.unsqueeze(1))
            outs.append(torch.bmm(mem, qt.unsqueeze(-1)).squeeze(-1))
        out = self.out_proj(torch.stack(outs, dim=1))
        return out, mem


class PredictiveCodingField(nn.Module):
    """Multi-level energy-equilibrium Predictive Coding Field with amortized warm-start
    and backprop-free local Hebbian plasticity (`W_plastic`).

    Energy:
        E(s) = 0.5 * sum_l (||e_l||_2^2 / sigma_l^2) + lambda_sp * sum_{l>=1} sqrt(s_l^2 + eps)
    Prediction error:
        e_l = s_l - tanh((W_core_l + W_plastic_l) s_{l+1})
    """

    def __init__(
        self,
        d_model: int,
        n_levels: int = 3,
        settle_steps: int = 4,
        step_size: float = 0.25,
        sparsity_lambda: float = 0.01,
        eps_skip: float = 1e-3,
    ):
        super().__init__()
        if n_levels < 2:
            raise ValueError("n_levels must be >= 2")
        self.d_model = d_model
        self.n_levels = n_levels
        self.settle_steps = settle_steps
        self.step_size = step_size
        self.sparsity_lambda = sparsity_lambda
        self.eps_skip = eps_skip

        # Top-down generative weights W_core_l predicting s_l from s_{l+1}
        self.w_core = nn.ParameterList(
            [
                nn.Parameter(torch.randn(d_model, d_model) * (1.0 / (d_model**0.5)))
                for _ in range(n_levels - 1)
            ]
        )
        # Local Hebbian plastic matrices (updated without backprop)
        for l in range(n_levels - 1):
            self.register_buffer(f"w_plastic_{l}", torch.zeros(d_model, d_model), persistent=True)

        # Bottom-up amortized warm-start predictor mapping s_l -> s_{l+1}
        self.warm_encoders = nn.ModuleList(
            [nn.Linear(d_model, d_model, bias=False) for _ in range(n_levels - 1)]
        )
        self.log_sigma = nn.Parameter(torch.zeros(n_levels - 1))
        self.out_norm = RMSNorm(d_model)

    def _effective_w(self, level: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        w_p = getattr(self, f"w_plastic_{level}").to(device=device, dtype=dtype)
        return self.w_core[level].to(dtype) + w_p

    def _sigmas_sq(self, dtype: torch.dtype, device: torch.device) -> List[torch.Tensor]:
        return [torch.exp(2.0 * self.log_sigma[l].clamp(-2.0, 2.0)).to(device=device, dtype=dtype) for l in range(self.n_levels - 1)]

    def _free_energy(
        self,
        states: List[torch.Tensor],
        sigmas_sq: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        errors: List[torch.Tensor] = []
        f_primes: List[torch.Tensor] = []
        energy = torch.zeros((), device=states[0].device, dtype=states[0].dtype)
        n_tok = float(states[0].shape[0] * states[0].shape[1])

        for l in range(self.n_levels - 1):
            w = self._effective_w(l, states[0].dtype, states[0].device)
            pre = F.linear(states[l + 1], w)
            pred = torch.tanh(pre)
            e = states[l] - pred
            errors.append(e)
            f_primes.append(1.0 - pred * pred)
            energy = energy + 0.5 * (e.pow(2).sum() / (sigmas_sq[l] * n_tok))

        # Smooth L1 sparsity penalty on latent levels l >= 1
        for l in range(1, self.n_levels):
            energy = energy + self.sparsity_lambda * (torch.sqrt(states[l].pow(2) + 1e-6).sum() / n_tok)

        return energy, errors, f_primes

    def settle(
        self,
        sensory_z: torch.Tensor,
        steps: Optional[int] = None,
        enable_plastic_update: bool = False,
        eta: float = 0.05,
        gamma_decay: float = 0.01,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Runs amortized warm-start + iterative equilibrium settling reducing Free Energy E(s)."""
        n_steps = self.settle_steps if steps is None else steps
        dtype, device = sensory_z.dtype, sensory_z.device
        sigmas_sq = self._sigmas_sq(dtype, device)

        # Amortized warm-start
        states: List[torch.Tensor] = [sensory_z]
        for l in range(self.n_levels - 1):
            states.append(torch.tanh(self.warm_encoders[l](states[-1])))

        e_init, errors, f_primes = self._free_energy(states, sigmas_sq)
        energy_curve = [float(e_init.detach().item())]
        cur_energy = e_init
        skipped_ops = 0
        total_ops = 0

        for _ in range(n_steps):
            grads: List[Optional[torch.Tensor]] = [None]  # sensory level 0 is clamped
            active_any = False

            for l in range(1, self.n_levels):
                total_ops += 1
                # Bottom-up error term from level l-1
                w_down = self._effective_w(l - 1, dtype, device)
                err_down = errors[l - 1]
                err_norm = float(err_down.detach().norm().item() / max(1.0, err_down.numel() ** 0.5))

                # Skip update when error is negligible
                top_err_norm = (
                    float(errors[l].detach().norm().item() / max(1.0, errors[l].numel() ** 0.5))
                    if l < self.n_levels - 1
                    else 0.0
                )
                if err_norm < self.eps_skip and top_err_norm < self.eps_skip:
                    skipped_ops += 1
                    grads.append(None)
                    continue

                active_any = True
                g = -F.linear(err_down * f_primes[l - 1], w_down.t()) / sigmas_sq[l - 1]
                if l < self.n_levels - 1:
                    g = g + errors[l] / sigmas_sq[l]
                g = g + self.sparsity_lambda * (states[l] / torch.sqrt(states[l].pow(2) + 1e-6))
                grads.append(g)

            if not active_any:
                break

            # Backtracking line search ensures strictly monotonic free-energy descent
            alpha = self.step_size
            accepted = False
            best_states = states
            best_e = cur_energy
            best_err = errors
            best_fp = f_primes
            for _bt in range(4):
                cand = [states[0]]
                for l in range(1, self.n_levels):
                    gl = grads[l]
                    if gl is None:
                        cand.append(states[l])
                    else:
                        cand.append(states[l] - alpha * gl)
                cand_e, cand_err, cand_fp = self._free_energy(cand, sigmas_sq)
                if float(cand_e.detach().item()) <= float(cur_energy.detach().item()):
                    best_states, best_e, best_err, best_fp = cand, cand_e, cand_err, cand_fp
                    accepted = True
                    break
                alpha *= 0.4

            if not accepted:
                break
            states, cur_energy, errors, f_primes = best_states, best_e, best_err, best_fp
            energy_curve.append(float(cur_energy.detach().item()))

        if enable_plastic_update:
            self.update_plasticity(states, errors, f_primes, eta=eta, gamma_decay=gamma_decay)

        # Fuse sensory input with settled latent belief states (residual)
        top_fused = self.out_norm(states[0] + 0.5 * states[1] + 0.25 * states[-1])
        info = {
            "energy_init": energy_curve[0],
            "energy_final": energy_curve[-1],
            "energy_drop": energy_curve[0] - energy_curve[-1],
            "energy_curve": energy_curve,
            "skipped_fraction": skipped_ops / max(1, total_ops),
            "n_steps_run": max(0, len(energy_curve) - 1),
        }
        return top_fused, info

    @torch.no_grad()
    def update_plasticity(
        self,
        states: List[torch.Tensor],
        errors: List[torch.Tensor],
        f_primes: List[torch.Tensor],
        eta: float = 0.05,
        gamma_decay: float = 0.01,
        max_norm: float = 5.0,
    ) -> float:
        """Backprop-free local Hebbian update: `dW = eta * e @ (f' * s_up)^T - gamma * W`."""
        total_delta = 0.0
        n_tok = float(states[0].shape[0] * states[0].shape[1])
        for l in range(self.n_levels - 1):
            w_p = getattr(self, f"w_plastic_{l}")
            e_flat = (errors[l].detach() * f_primes[l].detach()).reshape(-1, self.d_model)
            s_up = states[l + 1].detach().reshape(-1, self.d_model)
            delta = (eta / max(1.0, n_tok)) * (e_flat.t() @ s_up)
            w_new = (1.0 - gamma_decay) * w_p + delta.to(w_p.dtype)
            norm = float(w_new.norm().item())
            if norm > max_norm:
                w_new = w_new * (max_norm / norm)
            w_p.copy_(w_new)
            total_delta += float(delta.norm().item())
        return total_delta

    @torch.no_grad()
    def apply_homeostatic_decay(self, decay_factor: float = 0.95) -> float:
        """Gentle homeostatic decay on plastic synapses during idle heartbeat."""
        total_norm = 0.0
        for l in range(self.n_levels - 1):
            w_p = getattr(self, f"w_plastic_{l}")
            w_p.mul_(decay_factor)
            total_norm += float(w_p.norm().item())
        return total_norm

    @torch.no_grad()
    def reset_plasticity(self) -> None:
        for l in range(self.n_levels - 1):
            getattr(self, f"w_plastic_{l}").zero_()

    @torch.no_grad()
    def plastic_norm(self) -> float:
        return sum(float(getattr(self, f"w_plastic_{l}").norm().item()) for l in range(self.n_levels - 1))


class LoopedReasoningCore(nn.Module):
    """Weight-tied Hybrid 3:1 backbone looped `k in {1..k_max}` steps via ACT Halting Gate."""

    def __init__(self, backbone: Hybrid3to1Stack, d_model: int, default_k_max: int = 2):
        super().__init__()
        self.backbone = backbone
        self.default_k_max = default_k_max
        self.halt_gate = nn.Linear(d_model, 1, bias=True)
        self.step_embed = nn.Embedding(16, d_model)
        nn.init.constant_(self.halt_gate.bias, -1.0)

    def forward(
        self,
        x: torch.Tensor,
        pos_t: Optional[torch.Tensor] = None,
        pos_y: Optional[torch.Tensor] = None,
        pos_x: Optional[torch.Tensor] = None,
        k_max: Optional[int] = None,
        energy_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        max_loops = self.default_k_max if k_max is None else max(1, min(16, k_max))
        bsz, seq_len, d_model = x.shape

        h = x
        remaining = torch.ones(bsz, seq_len, 1, device=x.device, dtype=x.dtype)
        accum = torch.zeros_like(x)
        total_aux = torch.zeros((), device=x.device, dtype=x.dtype)
        total_z = torch.zeros((), device=x.device, dtype=x.dtype)
        expected_steps = torch.zeros(bsz, seq_len, 1, device=x.device, dtype=x.dtype)

        steps_run = 0
        for step in range(max_loops):
            steps_run += 1
            step_vec = self.step_embed.weight[step].to(h.dtype).view(1, 1, d_model)
            h_next, _, stats = self.backbone(
                h + 0.1 * step_vec,
                pos_t=pos_t,
                pos_y=pos_y,
                pos_x=pos_x,
                energy_gate=energy_gate,
            )
            total_aux = total_aux + stats["aux_loss"]
            total_z = total_z + stats["z_loss"]
            p_halt = torch.sigmoid(self.halt_gate(h_next))
            halt_now = (step == max_loops - 1) or (
                float((remaining * (1.0 - p_halt)).max().item()) < 0.02
            )
            if halt_now:
                weight = remaining
                remaining = torch.zeros_like(remaining)
            else:
                weight = remaining * p_halt
                remaining = remaining - weight
            accum = accum + weight * h_next
            expected_steps = expected_steps + weight * float(step + 1)
            h = h_next
            if halt_now:
                break

        denom = max(1, steps_run)
        return accum, {
            "aux_loss": total_aux / denom,
            "z_loss": total_z / denom,
            "mean_loops": expected_steps.mean(),
        }
