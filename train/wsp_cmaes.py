"""
Weight-Space Programming (WSP) + GPU-Batched Direct Weight-Space Optimization (Sep-CMA-ES).

Zero backpropagation, zero critic, zero discount-horizon (gamma) bias:
  1. Reclaims the 12 lowest-impact neurons in fc1 & fc2 of best.pt (proven zero degradation).
  2. Compiles 3 sparse semantic WSP circuits directly into those reclaimed neuron registers:
       - Circuit 1 (4 neurons): Lap-2 Fuel-Banking & Cut-Boost-Release
       - Circuit 2 (4 neurons): High & Mid-Tide Cut-0/1/2 Entry Steering
       - Circuit 3 (4 neurons): Buoy-Dodge & Hull-Conditioned Drift Carving
  3. Jointly optimizes those 12 WSP neurons + top-96 steering/boost readout weights in actor_head
     (562 surgical parameters = 0.56% of the actor) via GPU-batched Sep-CMA-ES directly on
     EXACT 3-lap race time across all 3 hulls:
       - Phase WSP-1: Fast solo 3-lap dynamic-tide races (P=256 x 3 hulls = 768 parallel races/gen)
       - Phase WSP-2: Live 6-boat Fierce pack races from P5 (P=128 x 3 hulls = 384 parallel races/gen)
  4. Writes winning weights cleanly back into standard LagoonActorCritic format (no arch changes!).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import torch
import torch.nn.functional as F

sys.path.insert(0, str(ROOT / "env"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from sim_torch import CourseData, LagoonSim, OBS_DIM, PRIV_DIM
from networks import LagoonActorCritic
from benchmark import evaluate_policy, print_full_table

# Reclaimed lowest-impact neuron registers (empirically verified zero loss when zeroed)
LOW_FC1 = [54, 75, 85, 14, 33, 48, 214, 144, 105, 73, 199, 194]
LOW_FC2 = [156, 162, 55, 159, 148, 175, 165, 190, 138, 254, 174, 12]

# Sparse semantic input masks for the 3 WSP circuits (12 reclaimed fc1 neurons)
# Circuit 1 (4 neurons): Fuel-Banking & Cut-Boost-Release
C1_INPUTS = [0, 3, 4, 5, 9, 10, 18, 19, 21, 100, 104, 105]
# Circuit 2 (4 neurons): High/Mid-Tide Cut-0/1/2 Entry Steering (includes fuel, tide, cut vecs, front radar)
C2_INPUTS = [0, 1, 2, 4, 18, 21, 22, 23, 100, 101, 102, 103, 104, 105, 75, 82, 89, 96]
# Circuit 3 (4 neurons): Buoy-Dodge & Hull-Conditioned Drift Carving
C3_INPUTS = [0, 1, 2, 3, 4, 14, 16, 17, 26, 27, 124, 125, 126, 127]

CIRCUIT_INPUTS = [C1_INPUTS] * 4 + [C2_INPUTS] * 4 + [C3_INPUTS] * 4


class WSPSubspace:
    """Maps a flat unit-scaled parameter vector u [P, D] into exact batched LagoonActorCritic weights."""

    def __init__(self, base_policy: LagoonActorCritic, top_head_k: int = 96, device: torch.device | str = "cuda"):
        self.device = torch.device(device)
        self.base = copy.deepcopy(base_policy).to(self.device).eval()

        # Identify top-K active fc2 neurons for steering (row 0) and boost (row 2), excluding LOW_FC2
        Wh = self.base.actor_head.weight.detach()  # [3, 256]
        low_set = set(LOW_FC2)
        rem_idx = [i for i in range(256) if i not in low_set]
        rem_t = torch.tensor(rem_idx, dtype=torch.long, device=self.device)
        st_order = rem_t[torch.argsort(Wh[0, rem_t].abs(), descending=True)[:top_head_k]]
        bo_order = rem_t[torch.argsort(Wh[2, rem_t].abs(), descending=True)[:top_head_k]]
        self.top_st_idx = st_order
        self.top_bo_idx = bo_order
        self.low_fc1_t = torch.tensor(LOW_FC1, dtype=torch.long, device=self.device)
        self.low_fc2_t = torch.tensor(LOW_FC2, dtype=torch.long, device=self.device)

        # Build frozen base matrices with LOW_FC1 & LOW_FC2 cleanly decoupled
        self.W1_base = self.base.actor_fc1.weight.detach().clone()
        self.b1_base = self.base.actor_fc1.bias.detach().clone()
        self.W1_base[self.low_fc1_t] = 0.0
        self.b1_base[self.low_fc1_t] = 0.0

        self.W2_base = self.base.actor_fc2.weight.detach().clone()
        self.b2_base = self.base.actor_fc2.bias.detach().clone()
        self.W2_base[self.low_fc2_t, :] = 0.0
        self.W2_base[:, self.low_fc1_t] = 0.0
        self.b2_base[self.low_fc2_t] = 0.0

        self.Wh_base = self.base.actor_head.weight.detach().clone()
        self.bh_base = self.base.actor_head.bias.detach().clone()
        self.Wh_base[:, self.low_fc2_t] = 0.0

        # Build sparse index layout for flat parameter vector u
        self.fc1_slices = []
        scales = []
        init_vals = []

        # Helper to compute approximate LayerNorm coordinate for hand-compiled WSP seed
        inv_std = torch.rsqrt(torch.clamp(self.base.obs_rms.var, min=self.base.obs_rms.min_var) + self.base.obs_rms.eps)
        ln_w = self.base.actor_ln.weight.detach()
        ln_b = self.base.actor_ln.bias.detach()
        rms_m = self.base.obs_rms.mean.detach()
        s_approx = 1.25

        def xln_val(idx: int, raw_v: float) -> float:
            on = (raw_v - float(rms_m[idx])) * float(inv_std[idx])
            return (on / s_approx) * float(ln_w[idx]) + float(ln_b[idx])

        def xln_slope(idx: int) -> float:
            return (float(inv_std[idx]) / s_approx) * float(ln_w[idx])

        # Precompute gentle WSP prior weights for fc1 neurons (non-zero feature detectors; head starts at 0 so u=0 == baseline!)
        fc1_prior_w = torch.zeros((12, 128), dtype=torch.float32)
        fc1_prior_b = torch.zeros(12, dtype=torch.float32)

        # C1 neuron 0: mid-tide + approach cut + low fuel -> fuel-bank trigger
        fc1_prior_w[0, 18] = -2.0 / xln_slope(18)
        fc1_prior_w[0, 4] = -3.0 / xln_slope(4)
        fc1_prior_w[0, 105] = -2.0 / xln_slope(105)
        fc1_prior_b[0] = -(fc1_prior_w[0, 18]*xln_val(18, 0.72) + fc1_prior_w[0, 4]*xln_val(4, 0.35) + fc1_prior_w[0, 105]*xln_val(105, 0.45)) - 0.5
        # C1 neuron 1: dry-tide veto (tide < 0.25)
        fc1_prior_w[1, 18] = -4.0 / xln_slope(18)
        fc1_prior_b[1] = -fc1_prior_w[1, 18] * xln_val(18, 0.25)
        # C1 neuron 2: in-cut boost release (cut_dist < 0.16)
        fc1_prior_w[2, 105] = -5.0 / xln_slope(105)
        fc1_prior_b[2] = -fc1_prior_w[2, 105] * xln_val(105, 0.16)
        # C1 neuron 3: shallow water detector (thin > 0.05)
        fc1_prior_w[3, 10] = +4.0 / xln_slope(10)
        fc1_prior_b[3] = -fc1_prior_w[3, 10] * xln_val(10, 0.05)

        # C2 neurons 4,5: push-pull high/mid-tide cut entry steering (+cut_ey / -cut_ey gated by cut_dist & tide+fuel)
        for k_n, sgn in [(4, +1.0), (5, -1.0)]:
            fc1_prior_w[k_n, 18] = +3.0 / xln_slope(18)
            fc1_prior_w[k_n, 4] = +2.5 / xln_slope(4)
            fc1_prior_w[k_n, 105] = -4.0 / xln_slope(105)
            fc1_prior_w[k_n, 101] = sgn * 3.0 / xln_slope(101)
            fc1_prior_b[k_n] = -(fc1_prior_w[k_n, 18]*xln_val(18, 0.50) + fc1_prior_w[k_n, 4]*xln_val(4, 0.15) + fc1_prior_w[k_n, 105]*xln_val(105, 0.22) + fc1_prior_w[k_n, 101]*xln_val(101, 0.0)) - 1.0
        # C2 neurons 6,7: Cut-0 phase detector (sin_p > 0.7, cut_dist < 0.22, tide > 0.3)
        for k_n, sgn in [(6, +1.0), (7, -1.0)]:
            fc1_prior_w[k_n, 22] = +3.0 / xln_slope(22)
            fc1_prior_w[k_n, 105] = -4.0 / xln_slope(105)
            fc1_prior_w[k_n, 101] = sgn * 3.0 / xln_slope(101)
            fc1_prior_b[k_n] = -(fc1_prior_w[k_n, 22]*xln_val(22, 0.70) + fc1_prior_w[k_n, 105]*xln_val(105, 0.22)) - 1.0

        # C3 neurons 8..11: buoy proximity detectors (b1_y positive / negative when b1_x > 0)
        for k_n, sgn in [(8, +1.0), (9, -1.0)]:
            fc1_prior_w[k_n, 124] = +2.5 / xln_slope(124)
            fc1_prior_w[k_n, 125] = sgn * 2.5 / xln_slope(125)
            fc1_prior_b[k_n] = -1.0
        # Neurons 10, 11 start near zero for free hull/drift discovery

        # 1. Pack fc1 sparse weights + biases
        offset = 0
        for row_i, cols in enumerate(CIRCUIT_INPUTS):
            n_c = len(cols)
            self.fc1_slices.append((row_i, torch.tensor(cols, dtype=torch.long, device=self.device), offset, offset + n_c))
            for col in cols:
                init_vals.append(float(fc1_prior_w[row_i, col]))
                scales.append(0.35)
            offset += n_c
        self.fc1_b_slice = (offset, offset + 12)
        for row_i in range(12):
            init_vals.append(float(fc1_prior_b[row_i]))
            scales.append(0.35)
        offset += 12

        # 2. Pack fc2 [12, 12] weights + 12 biases (init identity-like wiring so signals flow cleanly)
        self.fc2_w_slice = (offset, offset + 144)
        fc2_init = torch.eye(12, dtype=torch.float32) * 0.8
        fc2_init[0, 1] = -1.5; fc2_init[0, 2] = -1.5   # C1[0] = AND(bank, NOT dry, NOT in-cut)
        fc2_init[2, 1] = -2.0                          # C1[2] = AND(in-cut, NOT dry)
        for v in fc2_init.reshape(-1).tolist():
            init_vals.append(v)
            scales.append(0.25)
        offset += 144

        self.fc2_b_slice = (offset, offset + 12)
        for _ in range(12):
            init_vals.append(-0.3)
            scales.append(0.25)
        offset += 12

        # 3. Pack head readout weights for the 12 reclaimed fc2 neurons into st (row 0) & bo (row 2) -> init 0.0!
        self.wh_wsp_slice = (offset, offset + 24)
        for _ in range(24):
            init_vals.append(0.0)
            scales.append(0.18)
        offset += 24

        # 4. Pack top-K existing fc2 readout deltas for st (row 0) & bo (row 2) + biases [0, 2] -> init 0.0!
        self.wh_st_slice = (offset, offset + top_head_k)
        for _ in range(top_head_k):
            init_vals.append(0.0)
            scales.append(0.035)
        offset += top_head_k

        self.wh_bo_slice = (offset, offset + top_head_k)
        for _ in range(top_head_k):
            init_vals.append(0.0)
            scales.append(0.06)
        offset += top_head_k

        self.bh_slice = (offset, offset + 2)
        for _ in range(2):
            init_vals.append(0.0)
            scales.append(0.12)
        offset += 2

        self.dim = offset
        self.theta0 = torch.tensor(init_vals, dtype=torch.float32, device=self.device)
        self.scales = torch.tensor(scales, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def unpack_batched(self, u: torch.Tensor):
        """
        u: [P, D] unit-scaled vectors.
        Returns batched tensors for fast GPU evaluation:
          W1_wsp [P, 12, 128], b1_wsp [P, 12],
          W2_wsp [P, 12, 12],  b2_wsp [P, 12],
          Wh     [P, 3, 256],  bh     [P, 3]
        """
        P = u.shape[0]
        dev = self.device
        th = self.theta0.unsqueeze(0) + u * self.scales.unsqueeze(0)  # [P, D]

        W1_wsp = torch.zeros((P, 12, 128), dtype=torch.float32, device=dev)
        for row_i, cols_t, s0, s1 in self.fc1_slices:
            W1_wsp[:, row_i, cols_t] = th[:, s0:s1]
        b1_wsp = th[:, self.fc1_b_slice[0]:self.fc1_b_slice[1]]

        W2_wsp = th[:, self.fc2_w_slice[0]:self.fc2_w_slice[1]].reshape(P, 12, 12)
        b2_wsp = th[:, self.fc2_b_slice[0]:self.fc2_b_slice[1]]

        Wh = self.Wh_base.unsqueeze(0).expand(P, 3, 256).clone()
        bh = self.bh_base.unsqueeze(0).expand(P, 3).clone()

        wh_wsp = th[:, self.wh_wsp_slice[0]:self.wh_wsp_slice[1]].reshape(P, 2, 12)
        Wh[:, 0, self.low_fc2_t] = wh_wsp[:, 0, :]
        Wh[:, 2, self.low_fc2_t] = wh_wsp[:, 1, :]

        Wh[:, 0, self.top_st_idx] = Wh[:, 0, self.top_st_idx] + th[:, self.wh_st_slice[0]:self.wh_st_slice[1]]
        Wh[:, 2, self.top_bo_idx] = Wh[:, 2, self.top_bo_idx] + th[:, self.wh_bo_slice[0]:self.wh_bo_slice[1]]

        bh_d = th[:, self.bh_slice[0]:self.bh_slice[1]]
        bh[:, 0] = bh[:, 0] + bh_d[:, 0]
        bh[:, 2] = bh[:, 2] + bh_d[:, 1]

        return W1_wsp, b1_wsp, W2_wsp, b2_wsp, Wh, bh

    @torch.no_grad()
    def forward_batched(self, obs_p_h: torch.Tensor, mats) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        obs_p_h: [P, H, 128]
        Returns deterministic (st, th, bo) each of shape [P, H].
        Bit-identical to folding weights back into LagoonActorCritic!
        """
        W1_wsp, b1_wsp, W2_wsp, b2_wsp, Wh, bh = mats
        x_ln = self.base.actor_ln(self.base.obs_rms(obs_p_h))  # [P, H, 128]

        # Base 244 neurons + 12 WSP neurons in fc1
        h1_base = F.silu(F.linear(x_ln, self.W1_base, self.b1_base))  # [P, H, 256]
        h1_wsp = F.silu(torch.bmm(x_ln, W1_wsp.transpose(1, 2)) + b1_wsp.unsqueeze(1))  # [P, H, 12]

        # Base 244 neurons + 12 WSP neurons in fc2 (W2_base[:, LOW_FC1] == 0 so no cross-talk!)
        h2 = F.silu(F.linear(h1_base, self.W2_base, self.b2_base))  # [P, H, 256]
        h2_wsp = F.silu(torch.bmm(h1_wsp, W2_wsp.transpose(1, 2)) + b2_wsp.unsqueeze(1))  # [P, H, 12]
        h2[:, :, self.low_fc2_t] = h2_wsp

        raw = torch.bmm(h2, Wh.transpose(1, 2)) + bh.unsqueeze(1)  # [P, H, 3]
        mu = 5.0 * torch.tanh(raw[..., :2] / 5.0)
        act_c = torch.tanh(mu)
        return act_c[..., 0], act_c[..., 1], raw[..., 2] > 0.0

    @torch.no_grad()
    def materialize_policy(self, u_single: torch.Tensor) -> LagoonActorCritic:
        """Fold a single vector u [D] back into a standard LagoonActorCritic with zero architecture changes."""
        pol = copy.deepcopy(self.base)
        W1_wsp, b1_wsp, W2_wsp, b2_wsp, Wh, bh = self.unpack_batched(u_single.unsqueeze(0))

        W1 = self.W1_base.clone()
        b1 = self.b1_base.clone()
        W1[self.low_fc1_t] = W1_wsp[0]
        b1[self.low_fc1_t] = b1_wsp[0]

        W2 = self.W2_base.clone()
        b2 = self.b2_base.clone()
        # Write [12, 12] into rows LOW_FC2, cols LOW_FC1
        for i_r, r_idx in enumerate(LOW_FC2):
            W2[r_idx, self.low_fc1_t] = W2_wsp[0, i_r]
        b2[self.low_fc2_t] = b2_wsp[0]

        pol.actor_fc1.weight.copy_(W1)
        pol.actor_fc1.bias.copy_(b1)
        pol.actor_fc2.weight.copy_(W2)
        pol.actor_fc2.bias.copy_(b2)
        pol.actor_head.weight.copy_(Wh[0])
        pol.actor_head.bias.copy_(bh[0])
        return pol


class SepCMAES:
    """Separable CMA-ES with antithetic sampling & elitism for ~500-dim surgical weight spaces."""

    def __init__(self, dim: int, pop_size: int, sigma0: float = 0.25, device: torch.device | str = "cuda"):
        assert pop_size % 2 == 0, "pop_size must be even for antithetic sampling"
        self.dim = dim
        self.lam = pop_size
        self.mu = pop_size // 4
        self.device = torch.device(device)

        w = torch.tensor([math.log(self.mu + 0.5) - math.log(i + 1) for i in range(self.mu)], dtype=torch.float32, device=self.device)
        self.weights = w / w.sum()
        self.mueff = float((self.weights.sum() ** 2 / (self.weights ** 2).sum()).item())

        # Standard Sep-CMA-ES learning rates (Ros & Hansen 2008)
        n = float(dim)
        self.cc = (4.0 + self.mueff / n) / (n + 4.0 + 2.0 * self.mueff / n)
        self.cs = (self.mueff + 2.0) / (n + self.mueff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((n + 2.0) ** 2 + self.mueff))
        # Sep-CMA-ES scales covariance rates up cleanly for diagonal C
        scale_diag = min(1.0, (n + 2.0) / 3.0)
        self.c1 = min(0.5, self.c1 * scale_diag)
        self.cmu = min(0.5, self.cmu * scale_diag)
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chiN = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.mean = torch.zeros(dim, dtype=torch.float32, device=self.device)
        self.C_diag = torch.ones(dim, dtype=torch.float32, device=self.device)
        self.ps = torch.zeros(dim, dtype=torch.float32, device=self.device)
        self.pc = torch.zeros(dim, dtype=torch.float32, device=self.device)
        self.sigma = sigma0
        self.gen = 0

    @torch.no_grad()
    def ask(self, include_mean_and_elite: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.lam // 2
        z_half = torch.randn((half, self.dim), device=self.device)
        z = torch.cat([z_half, -z_half], dim=0)  # antithetic mirrored pairs [lam, D]
        if include_mean_and_elite is not None:
            # Slot 0 = current mean (z=0), Slot 1 = all-time elite (exact delta)
            z[0] = 0.0
            d_inv = torch.rsqrt(self.C_diag + 1e-12)
            z[1] = (include_mean_and_elite - self.mean) * d_inv / max(1e-8, self.sigma)
        D_std = torch.sqrt(self.C_diag)
        x = self.mean.unsqueeze(0) + self.sigma * (z * D_std.unsqueeze(0))
        return x, z

    @torch.no_grad()
    def tell(self, x: torch.Tensor, z: torch.Tensor, fitness: torch.Tensor):
        self.gen += 1
        order = torch.argsort(fitness, descending=False)
        top = order[:self.mu]

        x_sel = x[top]
        z_sel = z[top]
        D_std = torch.sqrt(self.C_diag)
        old_mean = self.mean.clone()
        self.mean = (self.weights.unsqueeze(1) * x_sel).sum(dim=0)

        y_w = (self.mean - old_mean) / max(1e-8, self.sigma)
        z_w = y_w / (D_std + 1e-12)

        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * z_w
        ps_norm = float(self.ps.norm().item())
        hsig = 1.0 if ps_norm / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen)) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chiN else 0.0
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        # Diagonal covariance update
        y_sel = (x_sel - old_mean.unsqueeze(0)) / max(1e-8, self.sigma)
        rank_mu = (self.weights.unsqueeze(1) * (y_sel ** 2)).sum(dim=0)
        self.C_diag = (
            (1.0 - self.c1 - self.cmu) * self.C_diag
            + self.c1 * (self.pc ** 2 + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C_diag)
            + self.cmu * rank_mu
        )
        self.C_diag = torch.clamp(self.C_diag, 0.02, 25.0)
        self.sigma = float(min(1.5, max(0.015, self.sigma * math.exp((self.cs / self.damps) * (ps_norm / self.chiN - 1.0)))))


@torch.no_grad()
def eval_population(
    subspace: WSPSubspace,
    course: CourseData,
    u_pop: torch.Tensor,
    *,
    num_boats: int = 1,
    seed: int = 100,
    max_steps: int = 1700,  # 85s cap (all good policies finish in ~72-78s!)
) -> tuple[torch.Tensor, dict]:
    """Evaluate all P candidates x 3 hulls simultaneously on GPU."""
    P = u_pop.shape[0]
    H = 3
    B = P * H
    dev = course.device

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    mats = subspace.unpack_batched(u_pop)
    sim = LagoonSim(course, num_envs=B, num_boats=num_boats, frame_skip=6, device=dev)
    bt = torch.arange(3, dtype=torch.long, device=dev).repeat(P)  # [0,1,2, 0,1,2, ...]
    pa = torch.full((B,), 2, dtype=torch.long, device=dev)        # Fierce pace
    sim.reset(boat_types=bt, paces=pa)

    p_slot = sim.player_slot
    for step_i in range(max_steps):
        obs_raw, _ = sim.get_obs(slots=[p_slot])
        obs_ph = obs_raw[:, 0, :].reshape(P, H, OBS_DIM)
        st_ph, th_ph, bo_ph = subspace.forward_batched(obs_ph, mats)
        sim.step(st_ph.reshape(B), th_ph.reshape(B), bo_ph.reshape(B), control_all=False)
        if step_i >= 1400 and step_i % 20 == 0:
            # Early stop once 95% finished (avoids wasting steps on crashed outliers)
            if (sim.fin[:, p_slot] > 0.0).float().mean().item() > 0.98:
                break

    fin_t = sim.fin[:, p_slot].reshape(P, H)
    dnf = (fin_t <= 0.0).to(torch.float32)
    # Smooth DNF penalty using remaining progress so CMA-ES always gets a clean gradient
    rem_prog = torch.clamp(3.0 * course.LEN - sim.prog[:, p_slot].reshape(P, H), min=0.0)
    eff_time = torch.where(fin_t > 0.0, fin_t, 85.0 + rem_prog / 200.0)

    rescues = sim.total_rescues[:, p_slot].reshape(P, H).to(torch.float32)
    grd_sec = sim.total_ground_ticks[:, p_slot].reshape(P, H).to(torch.float32) / 120.0
    ranks = sim.rank[:, p_slot].reshape(P, H).to(torch.float32)
    cuts = sim.in_cut_flags[:, p_slot].reshape(P, H, 3, 3).to(torch.float32)  # [P, H, 3 laps, 3 cuts]
    best_lap = sim.best_lap[:, p_slot].reshape(P, H)
    buoys = sim.total_buoy_hits[:, p_slot].reshape(P, H).to(torch.float32)

    fitness = (
        eff_time.mean(dim=1)
        + 15.0 * rescues.mean(dim=1)
        + 1.5 * grd_sec.mean(dim=1)
        + 30.0 * dnf.mean(dim=1)
    )
    if num_boats == 6:
        fitness = fitness + 15.0 * (ranks - 1.0).mean(dim=1)

    best_idx = int(torch.argmin(fitness).item())
    info = {
        "best_idx": best_idx,
        "best_fit": float(fitness[best_idx].item()),
        "best_times": [round(float(eff_time[best_idx, h].item()), 2) for h in range(3)],
        "best_avg_time": float(eff_time[best_idx].mean().item()),
        "best_laps": [round(float(best_lap[best_idx, h].item()), 2) for h in range(3)],
        "best_cuts_l123": [round(float(100.0 * cuts[best_idx, :, lp, :].mean().item()), 1) for lp in range(3)],
        "best_grd": float(grd_sec[best_idx].mean().item()),
        "best_buoys": float(buoys[best_idx].mean().item()),
        "best_rank": float(ranks[best_idx].mean().item()),
        "med_fit": float(fitness.median().item()),
    }
    return fitness, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=str(ROOT / "checkpoints/best.pt"))
    parser.add_argument("--ckpt-dir", type=str, default=str(ROOT / "checkpoints"))
    parser.add_argument("--solo-gens", type=int, default=16)
    parser.add_argument("--solo-pop", type=int, default=256)
    parser.add_argument("--race-gens", type=int, default=6)
    parser.add_argument("--race-pop", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    course = CourseData(str(ROOT / "data"), device=device)

    ckpt_dir = Path(args.ckpt_dir)
    resume_path = Path(args.resume)
    backup_path = ckpt_dir / "best_pre_wsp.pt"
    if not backup_path.exists():
        shutil.copy2(resume_path, backup_path)
        print(f"Backed up baseline -> {backup_path}")

    ckpt = torch.load(resume_path, map_location=device, weights_only=False)
    base_pol = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=ckpt.get("hidden", 256)).to(device)
    base_pol.load_state_dict(ckpt["model_state_dict"])
    base_pol.eval()

    subspace = WSPSubspace(base_pol, top_head_k=96, device=device)
    print(f"WSP Subspace initialized: {subspace.dim} surgical params ({100*subspace.dim/99843:.2f}% of actor) | 12 reclaimed fc1+fc2 neurons + top-96 st/bo readouts")

    # Verify bit-exact materialization parity before optimizing!
    u_test = torch.randn(subspace.dim, device=device) * 0.2
    pol_mat = subspace.materialize_policy(u_test)
    mats = subspace.unpack_batched(u_test.unsqueeze(0))
    x_dummy = torch.randn((1, 3, OBS_DIM), device=device)
    st_b, th_b, bo_b = subspace.forward_batched(x_dummy, mats)
    st_m, th_m, bo_m, *_ = pol_mat.get_action_and_value(x_dummy[0], deterministic=True)
    err_st = (st_b[0] - st_m).abs().max().item()
    err_th = (th_b[0] - th_m).abs().max().item()
    assert err_st < 1e-5 and err_th < 1e-5 and (bo_b[0] == bo_m).all(), f"Materialization mismatch: {err_st}, {err_th}"
    print(f"[WSP Materialization Parity] Passed! max_st_err={err_st:.2e}, max_th_err={err_th:.2e}")

    t0 = time.perf_counter()
    cma = SepCMAES(subspace.dim, pop_size=args.solo_pop, sigma0=0.35, device=device)
    best_u = torch.zeros(subspace.dim, device=device)
    best_solo_fit = 1e9
    history = []

    print(f"\n{'='*95}\nPHASE WSP-1: DIRECT WEIGHT-SPACE SEP-CMA-ES (SOLO 3-LAP DYNAMIC TIDE, ZERO BACKPROP)\n{'='*95}")
    for g in range(1, args.solo_gens + 1):
        tg = time.perf_counter()
        u_pop, z_pop = cma.ask(include_mean_and_elite=best_u)
        if g == 1:
            # Ensure slot 0 is exact baseline u=0
            u_pop[0].zero_()
            z_pop[0].zero_()
        fit, info = eval_population(subspace, course, u_pop, num_boats=1, seed=100 + g)
        if info["best_fit"] < best_solo_fit:
            best_solo_fit = info["best_fit"]
            best_u = u_pop[info["best_idx"]].clone()
        cma.tell(u_pop, z_pop, fit)
        dt_g = time.perf_counter() - tg
        print(
            f"WSP1 gen {g:2d}/{args.solo_gens} ({dt_g:4.1f}s) | best={info['best_avg_time']:5.2f}s "
            f"(Skip/Marl/Barr={info['best_times']}, laps={info['best_laps']}) | "
            f"cuts={info['best_cuts_l123']}% | grd={info['best_grd']:.2f}s buoy={info['best_buoys']:.1f} | "
            f"med={info['med_fit']:.2f} sig={cma.sigma:.3f}",
            flush=True,
        )
        history.append({"phase": 1, "gen": g, **info, "sigma": cma.sigma})

    # Phase WSP-2: Live 6-boat Fierce pack racing polish starting from best_u!
    print(f"\n{'='*95}\nPHASE WSP-2: DIRECT WEIGHT-SPACE SEP-CMA-ES (6-BOAT FIERCE PACK RACES FROM P5)\n{'='*95}")
    cma2 = SepCMAES(subspace.dim, pop_size=args.race_pop, sigma0=max(0.08, cma.sigma * 0.7), device=device)
    cma2.mean.copy_(best_u)
    cma2.C_diag.copy_(cma.C_diag)
    best_race_fit = 1e9
    best_race_u = best_u.clone()

    for g in range(1, args.race_gens + 1):
        tg = time.perf_counter()
        u_pop, z_pop = cma2.ask(include_mean_and_elite=best_race_u)
        if g == 1:
            # Slot 0 = best_u from WSP-1, Slot 2 = untouched baseline u=0 for direct A/B comparison
            u_pop[0].copy_(best_u)
            u_pop[2].zero_()
        fit, info = eval_population(subspace, course, u_pop, num_boats=6, seed=500 + g)
        if info["best_fit"] < best_race_fit:
            best_race_fit = info["best_fit"]
            best_race_u = u_pop[info["best_idx"]].clone()
        cma2.tell(u_pop, z_pop, fit)
        dt_g = time.perf_counter() - tg
        print(
            f"WSP2 gen {g:2d}/{args.race_gens} ({dt_g:4.1f}s) | best={info['best_avg_time']:5.2f}s rk={info['best_rank']:.2f} "
            f"(Skip/Marl/Barr={info['best_times']}, laps={info['best_laps']}) | "
            f"cuts={info['best_cuts_l123']}% | grd={info['best_grd']:.2f}s buoy={info['best_buoys']:.1f} | "
            f"med={info['med_fit']:.2f} sig={cma2.sigma:.3f}",
            flush=True,
        )
        history.append({"phase": 2, "gen": g, **info, "sigma": cma2.sigma})

    # Materialize best WSP policy & run rigorous 24-seed x 9-config = 216-race benchmark vs baseline!
    wsp_pol = subspace.materialize_policy(best_race_u)
    torch.save(
        {
            "model_state_dict": wsp_pol.state_dict(),
            "hidden": wsp_pol.hidden,
            "obs_dim": wsp_pol.obs_dim,
            "priv_dim": wsp_pol.priv_dim,
            "stage": "WSP_CMAES",
            "total_steps": int(ckpt.get("total_steps", 0)),
            "wsp_u": best_race_u.cpu(),
        },
        ckpt_dir / "wsp_best.pt",
    )

    print(f"\nWSP OPTIMIZATION COMPLETE in {(time.perf_counter()-t0)/60:.1f} min! Running full 216-race benchmark...")
    summary = evaluate_policy(wsp_pol, course, n_seeds=24, verbose=False)
    print_full_table(summary)

    prev_m = ckpt.get("metrics", {})
    prev_score = float(prev_m.get("fierce_win_rate", 100.0)) * 2.0 - float(prev_m.get("fierce_race_time", 76.37))
    new_score = summary["fierce_win_rate"] * 2.0 - summary["fierce_race_time"]
    print(f"\nBaseline score={prev_score:.2f} (Fierce {prev_m.get('fierce_race_time', 76.37):.2f}s) vs WSP score={new_score:.2f} (Fierce {summary['fierce_race_time']:.2f}s)")

    if new_score > prev_score:
        torch.save(
            {
                "model_state_dict": wsp_pol.state_dict(),
                "hidden": wsp_pol.hidden,
                "obs_dim": wsp_pol.obs_dim,
                "priv_dim": wsp_pol.priv_dim,
                "stage": "WSP_CMAES",
                "total_steps": int(ckpt.get("total_steps", 0)),
                "metrics": {
                    "stage": "WSP_CMAES",
                    "fierce_win_rate": summary["fierce_win_rate"],
                    "fierce_race_time": summary["fierce_race_time"],
                    "fierce_best_lap": summary["fierce_best_lap"],
                    "cut_l1": summary["cut_l1"],
                    "cut_l2": summary["cut_l2"],
                    "cut_l3": summary["cut_l3"],
                    "rescues": summary["rescues"],
                },
            },
            ckpt_dir / "best.pt",
        )
        print(">>> WSP BEAT BASELINE! Updated checkpoints/best.pt!")
    else:
        print(">>> WSP did not beat baseline best.pt; kept best.pt unchanged and saved candidate to wsp_best.pt.")

    with open(ckpt_dir / "wsp_history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
