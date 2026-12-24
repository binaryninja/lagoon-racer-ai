"""
Foldable Rank-4 PCA-LoRA + 20 Reclaimed-Neuron Weight-Space Programming (WSP) Per-Hull Specialists
via GPU-Batched Sep-CMA-ES on fused sm_120 LagoonCudaSim (60 Hz, 512x2 actor).

For each boat hull independently (0=Skipjack, 1=Marlin, 2=Barracuda):
  1. Audits exact per-neuron downstream impact (h1_imp, h2_imp) on that specific hull.
  2. Selects 20 lowest-impact (0.0-impact in Net2WiderNet!) neurons for 4 block-diagonal WSP circuits:
       - Circuit 1 (5 neurons): Lap-2 Fuel-Banking & Cut-1/Cut-2 Boost-Skim Release
       - Circuit 2 (7 neurons): High & Mid-Tide Cut-0 / Cut-1 / Cut-2 Entry Steering
       - Circuit 3 (5 neurons): Buoy-Dodge & Hull-Specific Drift-Carve Tuning
       - Circuit 4 (3 neurons): Lap-3 Final-Sprint Boost Dump & Anti-Grounding
  3. Adds a Foldable Rank-4 PCA-LoRA adapter strictly on the 256 active fc2 rows & active h1 features
     (W2_new = W2_base + A2 @ B2_pca, 100% live params, zero wasted capacity on inactive rows!)
     plus top-64 active fc2 bias deltas & top-192 steering/boost actor_head deltas (~1,955 params = 0.59%).
  4. Runs 65 solo dynamic-tide gens (with an annealed 20-gen barrier-crossing bridge for Lap-2 Cut-2 & Cut-0,
     followed by 45 gens of 100% pure undiscounted race time) + 35 live 6-boat Fierce pack-race gens
     with Common Random Numbers (P=512 -> 51,200 full 3-lap races per hull, ZERO backprop!).
  5. Selects best candidate on 16-seed Fierce validation, applies a strict held-out 32-seed Fierce A/B gate,
     and folds all LoRA + WSP edits back into standard LagoonActorCritic weights (0.00e+00 parity!).
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import torch
import torch.nn.functional as F

sys.path.insert(0, str(ROOT / "env"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from sim_torch import CourseData, OBS_DIM, PRIV_DIM
from sim_cuda import LagoonCudaSim
from networks import LagoonActorCritic
from benchmark import evaluate_policy, print_full_table, HULL_NAMES
from wsp_cmaes import SepCMAES

# 4 semantic sparse input masks for 20 reclaimed zero-impact WSP neurons (5 + 7 + 5 + 3 = 20)
C1_IN = [0, 3, 4, 5, 9, 10, 18, 19, 21, 100, 104, 105]                                   # 12 (x5 = 60)
C2_IN = [0, 1, 2, 4, 18, 21, 22, 23, 100, 101, 102, 103, 104, 105, 75, 82, 89, 96]       # 18 (x7 = 126)
C3_IN = [0, 1, 2, 3, 4, 14, 16, 17, 26, 27, 124, 125, 126, 127]                          # 14 (x5 = 70)
C4_IN = [0, 4, 5, 9, 10, 18, 21, 22, 23, 24, 26, 28]                                     # 12 (x3 = 36)
CIRCUIT_SIZES = [5, 7, 5, 3]
CIRCUIT_MASKS_20 = [C1_IN] * 5 + [C2_IN] * 7 + [C3_IN] * 5 + [C4_IN] * 3


@torch.no_grad()
def audit_hull_neurons_and_pca(
    policy: LagoonActorCritic,
    course: CourseData,
    hull_id: int,
    frame_skip: int,
    n_reclaim: int = 20,
    n_active_lora: int = 256,
    lora_rank: int = 4,
):
    """Collect a real 6-boat Fierce race trajectory on hull_id and compute neuron impacts + active-feature h1 PCA."""
    dev = course.device
    policy.eval()
    sim = LagoonCudaSim(course, num_envs=16, num_boats=6, frame_skip=frame_skip, device=dev)
    sim.reset(
        boat_types=torch.full((16,), hull_id, dtype=torch.long, device=dev),
        paces=torch.full((16,), 2, dtype=torch.long, device=dev),
    )
    obs_chunks = []
    max_s = int(82.0 * 120.0 / frame_skip)
    for step_i in range(max_s):
        obs_raw, _ = sim.get_obs(slots=[4])
        o = obs_raw[:, 0, :]
        if step_i % 6 == 0:
            obs_chunks.append(o.clone())
        st, th, bo, *_ = policy.get_action_and_value(o, deterministic=True)
        sim.step(st, th, bo, control_all=False)
        if step_i > int(68.0 * 120.0 / frame_skip) and step_i % 50 == 0 and (sim.fin[:, 4] > 0).all():
            break

    X = torch.cat(obs_chunks, dim=0)  # [N, 128]
    Xln = policy.actor_ln(policy.obs_rms(X))
    z1 = policy.actor_fc1(Xln)
    h1 = F.silu(z1)
    z2 = policy.actor_fc2(h1)
    h2 = F.silu(z2)

    Wh = policy.actor_head.weight.detach()
    h2_std = h2.std(dim=0)
    h2_imp = (h2_std.unsqueeze(0) * Wh.abs()).sum(dim=0)

    sub = slice(0, X.shape[0], max(1, X.shape[0] // 512))
    sig = torch.sigmoid(z2[sub])
    ds = sig * (1.0 + z2[sub] * (1.0 - sig))
    J1 = torch.matmul(Wh.unsqueeze(0) * ds.unsqueeze(1), policy.actor_fc2.weight.detach())
    h1_imp = (J1.abs().mean(dim=0) * h1.std(dim=0).unsqueeze(0)).sum(dim=0)

    # Lowest-impact neurons to reclaim (automatically picks 0.0-impact free neurons first!)
    low_fc1 = torch.argsort(h1_imp)[:n_reclaim].tolist()
    low_fc2 = torch.argsort(h2_imp)[:n_reclaim].tolist()
    low1_set = set(low_fc1)
    low2_set = set(low_fc2)

    # Top active non-reclaimed neurons for Foldable PCA-LoRA (zero wasted rows!)
    act_fc1 = [i for i in torch.argsort(h1_imp, descending=True).tolist() if i not in low1_set][:n_active_lora]
    act_fc2 = [i for i in torch.argsort(h2_imp, descending=True).tolist() if i not in low2_set][:n_active_lora]

    # Top-r PCA right-singular vectors strictly on active h1 features (excluding low_fc1 & dead cols!)
    H = policy.hidden
    h1_sub = h1[sub][:, act_fc1]
    h1_sub = h1_sub - h1_sub.mean(dim=0, keepdim=True)
    _, _, Vh = torch.linalg.svd(h1_sub, full_matrices=False)
    B2_pca = torch.zeros((lora_rank, H), dtype=torch.float32, device=dev)
    B2_pca[:, act_fc1] = Vh[:lora_rank]
    B2_pca = F.normalize(B2_pca, dim=1)

    return low_fc1, low_fc2, act_fc2, h2_std, h2_imp, B2_pca


class FoldableLoRAWSPSubspace:
    """
    Combines:
      - 20 reclaimed lowest-impact neurons (4 block-diagonal sparse semantic WSP circuits)
      - Foldable Rank-r PCA-LoRA on active W2 rows (W2_new = W2_base + A2 @ B2_pca)
      - Top-64 active fc2 bias deltas
      - Top-192 steering & boost readout deltas + 3 actor_head biases
    100% foldable into standard LagoonActorCritic weights with 0.00e+00 error!
    """

    def __init__(
        self,
        base_policy: LagoonActorCritic,
        low_fc1: list[int],
        low_fc2: list[int],
        act_fc2: list[int],
        h2_std: torch.Tensor,
        h2_imp: torch.Tensor,
        B2_pca: torch.Tensor,
        top_head_k: int = 192,
        top_b2_k: int = 64,
        device: torch.device | str = "cuda",
    ):
        self.device = torch.device(device)
        self.base = copy.deepcopy(base_policy).to(self.device).eval()
        self.H = base_policy.hidden
        self.R = len(low_fc1)
        self.lora_r = B2_pca.shape[0]
        self.low_fc1 = low_fc1
        self.low_fc2 = low_fc2
        self.low_fc1_t = torch.tensor(low_fc1, dtype=torch.long, device=self.device)
        self.low_fc2_t = torch.tensor(low_fc2, dtype=torch.long, device=self.device)
        self.act_fc2_t = torch.tensor(act_fc2, dtype=torch.long, device=self.device)
        self.n_act = len(act_fc2)
        self.B2_pca = B2_pca.to(self.device)  # [r, H]

        # Top-K active neurons for fc2 bias and actor_head st/bo deltas
        self.top_b2_idx = self.act_fc2_t[:top_b2_k]
        Wh = self.base.actor_head.weight.detach()
        st_imp = h2_std[self.act_fc2_t] * Wh[0, self.act_fc2_t].abs()
        bo_imp = h2_std[self.act_fc2_t] * Wh[2, self.act_fc2_t].abs()
        self.top_st_idx = self.act_fc2_t[torch.argsort(st_imp, descending=True)[:top_head_k]]
        self.top_bo_idx = self.act_fc2_t[torch.argsort(bo_imp, descending=True)[:top_head_k]]

        # Decoupled frozen base matrices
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

        # Coordinate-calibrated WSP seed priors for the 20 reclaimed neurons
        inv_std = torch.rsqrt(torch.clamp(self.base.obs_rms.var, min=self.base.obs_rms.min_var) + self.base.obs_rms.eps)
        ln_w = self.base.actor_ln.weight.detach()
        ln_b = self.base.actor_ln.bias.detach()
        rms_m = self.base.obs_rms.mean.detach()
        s_approx = 1.25

        def xln_val(i: int, rv: float) -> float:
            return (((rv - float(rms_m[i])) * float(inv_std[i])) / s_approx) * float(ln_w[i]) + float(ln_b[i])

        def xln_slope(i: int) -> float:
            return (float(inv_std[i]) / s_approx) * float(ln_w[i])

        p_w1 = torch.zeros((self.R, OBS_DIM), dtype=torch.float32)
        p_b1 = torch.zeros(self.R, dtype=torch.float32)

        # C1[0..4]: Lap-2 fuel-bank + dry-veto + in-cut boost release + shallow detector
        p_w1[0, 18] = -2.0 / xln_slope(18); p_w1[0, 4] = -3.0 / xln_slope(4); p_w1[0, 105] = -2.0 / xln_slope(105)
        p_b1[0] = -(p_w1[0, 18]*xln_val(18, 0.72) + p_w1[0, 4]*xln_val(4, 0.35) + p_w1[0, 105]*xln_val(105, 0.45)) - 0.5
        p_w1[1, 18] = -4.0 / xln_slope(18); p_b1[1] = -p_w1[1, 18] * xln_val(18, 0.25)
        p_w1[2, 105] = -5.0 / xln_slope(105); p_b1[2] = -p_w1[2, 105] * xln_val(105, 0.16)
        p_w1[3, 10] = +4.0 / xln_slope(10); p_b1[3] = -p_w1[3, 10] * xln_val(10, 0.05)

        # C2[5..11]: push-pull high/mid cut entry steering (incl. Cut-0 phase & Lap-2 Cut-2!)
        for kn, sgn in [(5, +1.0), (6, -1.0)]:
            p_w1[kn, 18] = +3.0 / xln_slope(18); p_w1[kn, 4] = +2.5 / xln_slope(4)
            p_w1[kn, 105] = -4.0 / xln_slope(105); p_w1[kn, 101] = sgn * 3.0 / xln_slope(101)
            p_b1[kn] = -(p_w1[kn, 18]*xln_val(18, 0.50) + p_w1[kn, 4]*xln_val(4, 0.15) + p_w1[kn, 105]*xln_val(105, 0.22)) - 1.0
        for kn, sgn in [(7, +1.0), (8, -1.0)]:  # Cut 0 around phase ~0.30 (sin>0.7)
            p_w1[kn, 22] = +3.0 / xln_slope(22); p_w1[kn, 105] = -4.0 / xln_slope(105); p_w1[kn, 101] = sgn * 3.0 / xln_slope(101)
            p_b1[kn] = -(p_w1[kn, 22]*xln_val(22, 0.70) + p_w1[kn, 105]*xln_val(105, 0.22)) - 1.0
        for kn, sgn in [(9, +1.0), (10, -1.0)]:  # Lap-2 Cut 2 around phase ~0.90 (sin<0, cos>0.5)
            p_w1[kn, 23] = +3.0 / xln_slope(23); p_w1[kn, 18] = +2.0 / xln_slope(18); p_w1[kn, 105] = -4.0 / xln_slope(105); p_w1[kn, 101] = sgn * 3.0 / xln_slope(101)
            p_b1[kn] = -(p_w1[kn, 23]*xln_val(23, 0.55) + p_w1[kn, 18]*xln_val(18, 0.45) + p_w1[kn, 105]*xln_val(105, 0.22)) - 1.0

        # C3[12..16]: buoy proximity push-pull
        for kn, sgn in [(12, +1.0), (13, -1.0)]:
            p_w1[kn, 124] = +2.5 / xln_slope(124); p_w1[kn, 125] = sgn * 2.5 / xln_slope(125); p_b1[kn] = -1.0

        # C4[17..19]: Lap-3 low-tide final sprint boost dump
        p_w1[17, 21] = +4.0 / xln_slope(21); p_w1[17, 4] = +2.5 / xln_slope(4)
        p_b1[17] = -(p_w1[17, 21]*xln_val(21, 0.60) + p_w1[17, 4]*xln_val(4, 0.15))

        # Pack flat parameter vector u
        self.fc1_slices = []
        self.fc2_blocks = []
        init_vals: list[float] = []
        scales: list[float] = []
        off = 0

        # 1. Reclaimed fc1 sparse weights + 20 biases
        for r_i, cols in enumerate(CIRCUIT_MASKS_20):
            nc = len(cols)
            self.fc1_slices.append((r_i, torch.tensor(cols, dtype=torch.long, device=self.device), off, off + nc))
            for col in cols:
                init_vals.append(float(p_w1[r_i, col]))
                scales.append(0.35)
            off += nc
        self.fc1_b_slice = (off, off + self.R)
        for r_i in range(self.R):
            init_vals.append(float(p_b1[r_i]))
            scales.append(0.35)
        off += self.R

        # 2. Block-diagonal reclaimed fc2 weights (5x5 + 7x7 + 5x5 + 3x3 = 108) + 20 biases
        c_start = 0
        for sz in CIRCUIT_SIZES:
            c_end = c_start + sz
            blk = torch.eye(sz, dtype=torch.float32) * 0.8
            if c_start == 0:  # C1 inhibition logic
                blk[0, 1] = -1.5; blk[0, 2] = -1.5; blk[2, 1] = -2.0
            self.fc2_blocks.append((c_start, c_end, off, off + sz * sz))
            for v in blk.reshape(-1).tolist():
                init_vals.append(v); scales.append(0.25)
            off += sz * sz
            c_start = c_end

        self.fc2_b_slice = (off, off + self.R)
        for _ in range(self.R):
            init_vals.append(-0.3); scales.append(0.25)
        off += self.R

        # 3. Reclaimed fc2 -> actor_head (st, bo) initialized to 0.0 (u=0 == exact baseline!)
        self.wh_wsp_slice = (off, off + 2 * self.R)
        for _ in range(2 * self.R):
            init_vals.append(0.0); scales.append(0.18)
        off += 2 * self.R

        # 4. Foldable Rank-4 PCA-LoRA A2 [n_act, r] strictly on ACTIVE fc2 rows (initialized to 0.0!)
        n_lora = self.n_act * self.lora_r
        self.lora_a2_slice = (off, off + n_lora)
        for _ in range(n_lora):
            init_vals.append(0.0); scales.append(0.045)
        off += n_lora

        # 5. Top-64 active fc2 bias deltas (initialized to 0.0!)
        self.b2_act_slice = (off, off + top_b2_k)
        for _ in range(top_b2_k):
            init_vals.append(0.0); scales.append(0.05)
        off += top_b2_k

        # 6. Top-K actor_head steering & boost deltas + 3 biases (initialized to 0.0!)
        self.wh_st_slice = (off, off + top_head_k)
        for _ in range(top_head_k):
            init_vals.append(0.0); scales.append(0.030)
        off += top_head_k

        self.wh_bo_slice = (off, off + top_head_k)
        for _ in range(top_head_k):
            init_vals.append(0.0); scales.append(0.050)
        off += top_head_k

        self.bh_slice = (off, off + 3)
        for _ in range(3):
            init_vals.append(0.0); scales.append(0.10)
        off += 3

        self.dim = off
        self.theta0 = torch.tensor(init_vals, dtype=torch.float32, device=self.device)
        self.scales = torch.tensor(scales, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def unpack_batched(self, u: torch.Tensor):
        P = u.shape[0]
        dev = self.device
        th = self.theta0.unsqueeze(0) + u * self.scales.unsqueeze(0)

        W1_wsp = torch.zeros((P, self.R, OBS_DIM), dtype=torch.float32, device=dev)
        for r_i, cols_t, s0, s1 in self.fc1_slices:
            W1_wsp[:, r_i, cols_t] = th[:, s0:s1]
        b1_wsp = th[:, self.fc1_b_slice[0]:self.fc1_b_slice[1]]

        W2_wsp = torch.zeros((P, self.R, self.R), dtype=torch.float32, device=dev)
        for c0, c1, s0, s1 in self.fc2_blocks:
            sz = c1 - c0
            W2_wsp[:, c0:c1, c0:c1] = th[:, s0:s1].reshape(P, sz, sz)
        b2_wsp = th[:, self.fc2_b_slice[0]:self.fc2_b_slice[1]]

        # Expand active LoRA A2 into [P, H, r] (strictly non-zero ONLY on active rows!)
        A2_act = th[:, self.lora_a2_slice[0]:self.lora_a2_slice[1]].reshape(P, self.n_act, self.lora_r)
        A2_full = torch.zeros((P, self.H, self.lora_r), dtype=torch.float32, device=dev)
        A2_full[:, self.act_fc2_t, :] = A2_act

        b2_delta = torch.zeros((P, self.H), dtype=torch.float32, device=dev)
        b2_delta[:, self.top_b2_idx] = th[:, self.b2_act_slice[0]:self.b2_act_slice[1]]

        Wh = self.Wh_base.unsqueeze(0).expand(P, 3, self.H).clone()
        bh = self.bh_base.unsqueeze(0).expand(P, 3).clone()
        wh_wsp = th[:, self.wh_wsp_slice[0]:self.wh_wsp_slice[1]].reshape(P, 2, self.R)
        Wh[:, 0, self.low_fc2_t] = wh_wsp[:, 0, :]
        Wh[:, 2, self.low_fc2_t] = wh_wsp[:, 1, :]
        Wh[:, 0, self.top_st_idx] += th[:, self.wh_st_slice[0]:self.wh_st_slice[1]]
        Wh[:, 2, self.top_bo_idx] += th[:, self.wh_bo_slice[0]:self.wh_bo_slice[1]]
        bh += th[:, self.bh_slice[0]:self.bh_slice[1]]

        return W1_wsp, b1_wsp, W2_wsp, b2_wsp, A2_full, b2_delta, Wh, bh

    @torch.no_grad()
    def forward_batched(self, obs_p: torch.Tensor, mats) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        W1_wsp, b1_wsp, W2_wsp, b2_wsp, A2_full, b2_delta, Wh, bh = mats
        x_ln = self.base.actor_ln(self.base.obs_rms(obs_p))

        h1_base = F.silu(F.linear(x_ln, self.W1_base, self.b1_base))
        h1_wsp = F.silu(torch.bmm(W1_wsp, x_ln.unsqueeze(-1)).squeeze(-1) + b1_wsp)

        z2_base = F.linear(h1_base, self.W2_base, self.b2_base) + b2_delta
        h1_proj = F.linear(h1_base, self.B2_pca)  # [P, r]
        z2_lora = torch.bmm(A2_full, h1_proj.unsqueeze(-1)).squeeze(-1)
        h2 = F.silu(z2_base + z2_lora)
        h2_wsp = F.silu(torch.bmm(W2_wsp, h1_wsp.unsqueeze(-1)).squeeze(-1) + b2_wsp)
        h2[:, self.low_fc2_t] = h2_wsp

        raw = torch.bmm(Wh, h2.unsqueeze(-1)).squeeze(-1) + bh
        mu = 5.0 * torch.tanh(raw[:, :2] / 5.0)
        act_c = torch.tanh(mu)
        return act_c[:, 0], act_c[:, 1], raw[:, 2] > 0.0

    @torch.no_grad()
    def materialize_policy(self, u_single: torch.Tensor) -> LagoonActorCritic:
        """Fold Rank-4 PCA-LoRA (A2 @ B2_pca) + 20 WSP neurons + bias & head edits into standard LagoonActorCritic."""
        pol = copy.deepcopy(self.base)
        W1_wsp, b1_wsp, W2_wsp, b2_wsp, A2_full, b2_delta, Wh, bh = self.unpack_batched(u_single.unsqueeze(0))

        W1 = self.W1_base.clone()
        b1 = self.b1_base.clone()
        W1[self.low_fc1_t] = W1_wsp[0]
        b1[self.low_fc1_t] = b1_wsp[0]

        W2 = self.W2_base + (A2_full[0] @ self.B2_pca)
        b2 = self.b2_base + b2_delta[0]
        for ir, r_idx in enumerate(self.low_fc2):
            W2[r_idx, :] = 0.0
            W2[r_idx, self.low_fc1_t] = W2_wsp[0, ir]
        b2[self.low_fc2_t] = b2_wsp[0]

        pol.actor_fc1.weight.copy_(W1)
        pol.actor_fc1.bias.copy_(b1)
        pol.actor_fc2.weight.copy_(W2)
        pol.actor_fc2.bias.copy_(b2)
        pol.actor_head.weight.copy_(Wh[0])
        pol.actor_head.bias.copy_(bh[0])
        return pol


@torch.no_grad()
def eval_hull_pop(
    subspace: FoldableLoRAWSPSubspace,
    course: CourseData,
    u_pop: torch.Tensor,
    hull_id: int,
    *,
    num_boats: int = 1,
    frame_skip: int = 2,
    seed: int = 100,
    max_sec: float = 86.0,
    cut_bridge: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    P = u_pop.shape[0]
    dev = course.device
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    mats = subspace.unpack_batched(u_pop)
    sim = LagoonCudaSim(course, num_envs=P, num_boats=num_boats, frame_skip=frame_skip, device=dev)
    sim.reset(
        boat_types=torch.full((P,), hull_id, dtype=torch.long, device=dev),
        paces=torch.full((P,), 2, dtype=torch.long, device=dev),
    )
    # Common Random Numbers (CRN): identical rival bursts & RNG across all P candidates in this gen!
    if num_boats == 6:
        sim.burst.copy_(sim.burst[0:1].expand(P, -1))
        sim.rng_state.fill_(int(sim.rng_state[0].item()))

    p_slot = sim.player_slot
    max_steps = int(max_sec * 120.0 / frame_skip)
    min_chk = int(64.0 * 120.0 / frame_skip)

    for step_i in range(max_steps):
        obs_raw, _ = sim.get_obs(slots=[p_slot])
        st, th, bo = subspace.forward_batched(obs_raw[:, 0, :], mats)
        sim.step(st, th, bo, control_all=False)
        if step_i >= min_chk and step_i % 60 == 0:
            if (sim.fin[:, p_slot] > 0.0).float().mean().item() > 0.985:
                break

    fin_t = sim.fin[:, p_slot]
    dnf = (fin_t <= 0.0).float()
    rem = torch.clamp(3.0 * course.LEN - sim.prog[:, p_slot], min=0.0)
    eff_t = torch.where(fin_t > 0.0, fin_t, max_sec + rem / 200.0)
    resc = sim.total_rescues[:, p_slot].float()
    grd = sim.total_ground_ticks[:, p_slot].float() / 120.0
    ranks = sim.rank[:, p_slot].float()
    cuts = sim.in_cut_flags[:, p_slot].float()  # [P, 3, 3]
    bl = sim.best_lap[:, p_slot]
    buoys = sim.total_buoy_hits[:, p_slot].float()

    # Pure undiscounted 3-lap time + hard safety (+ optional early barrier-crossing cut bridge)
    pure_fit = eff_t + 15.0 * resc + 1.5 * grd + 30.0 * dnf
    if num_boats == 6:
        pure_fit = pure_fit + 15.0 * (ranks - 1.0)

    if cut_bridge > 0.0:
        # Gently reward discovering Lap-2 Cut-2 and Lap-1/2 Cut-0 during early gens before annealing to 0.0!
        extra_cuts = cuts[:, 1, 2] + 0.8 * cuts[:, 0, 0] + 0.8 * cuts[:, 1, 0]
        fitness = pure_fit - cut_bridge * extra_cuts
    else:
        fitness = pure_fit

    bi = int(torch.argmin(pure_fit).item())
    return fitness, {
        "best_idx": bi,
        "best_pure_fit": float(pure_fit[bi].item()),
        "best_time": float(eff_t[bi].item()),
        "best_lap": float(bl[bi].item()),
        "cuts": [int(cuts[bi, lp].sum().item()) for lp in range(3)],
        "grd": float(grd[bi].item()),
        "buoys": float(buoys[bi].item()),
        "rank": float(ranks[bi].item()),
        "med_fit": float(pure_fit.median().item()),
    }


def specialize_hull(
    base_pol: LagoonActorCritic,
    course: CourseData,
    hull_id: int,
    *,
    frame_skip: int,
    solo_gens: int,
    race_gens: int,
    pop_size: int,
) -> tuple[LagoonActorCritic, dict]:
    dev = course.device
    name = HULL_NAMES[hull_id]
    print(f"\n{'#'*96}\nSPECIALIZING HULL {hull_id}: {name.upper()} (Rank-4 Foldable PCA-LoRA + 20 WSP Neurons | {int(120/frame_skip)}Hz)\n{'#'*96}", flush=True)

    low_fc1, low_fc2, act_fc2, h2_std, h2_imp, B2_pca = audit_hull_neurons_and_pca(
        base_pol, course, hull_id, frame_skip, n_reclaim=20, n_active_lora=256, lora_rank=4,
    )
    sub = FoldableLoRAWSPSubspace(
        base_pol, low_fc1, low_fc2, act_fc2, h2_std, h2_imp, B2_pca,
        top_head_k=192, top_b2_k=64, device=dev,
    )

    # Bit-exact materialization parity check!
    u_chk = torch.randn(sub.dim, device=dev) * 0.2
    pol_chk = sub.materialize_policy(u_chk)
    x_chk = torch.randn((4, OBS_DIM), device=dev)
    st_b, th_b, bo_b = sub.forward_batched(x_chk, sub.unpack_batched(u_chk.unsqueeze(0).expand(4, -1)))
    st_m, th_m, bo_m, *_ = pol_chk.get_action_and_value(x_chk, deterministic=True)
    e_st = (st_b - st_m).abs().max().item()
    e_th = (th_b - th_m).abs().max().item()
    assert e_st < 1e-4 and e_th < 1e-4 and (bo_b == bo_m).all(), f"Parity fail: {e_st}, {e_th}"
    tot_actor = sum(p.numel() for n, p in base_pol.named_parameters() if n.startswith("actor_"))
    print(f"[{name}] Subspace D={sub.dim} ({100*sub.dim/tot_actor:.2f}% of {tot_actor:,} actor params) | Materialization err={e_st:.2e}", flush=True)

    cma = SepCMAES(sub.dim, pop_size=pop_size, sigma0=0.35, device=dev)
    best_u = torch.zeros(sub.dim, device=dev)
    best_fit = 1e9

    # Phase 1: Fast solo dynamic-tide evolution (first 20 gens have annealed cut bridge -> pure time gens 21..solo_gens)
    for g in range(1, solo_gens + 1):
        tg = time.perf_counter()
        bridge = 0.65 * max(0.0, 1.0 - (g - 1) / 20.0) if g <= 20 else 0.0
        u_pop, z_pop = cma.ask(include_mean_and_elite=best_u)
        if g == 1:
            u_pop[0].zero_(); z_pop[0].zero_()
        fit, info = eval_hull_pop(
            sub, course, u_pop, hull_id, num_boats=1, frame_skip=frame_skip,
            seed=1000 * hull_id + g, cut_bridge=bridge,
        )
        if info["best_pure_fit"] < best_fit:
            best_fit = info["best_pure_fit"]
            best_u = u_pop[info["best_idx"]].clone()
        cma.tell(u_pop, z_pop, fit)
        if g % 5 == 0 or g == 1 or g == solo_gens:
            print(
                f"  [{name} Solo g{g:2d}/{solo_gens}] ({time.perf_counter()-tg:4.1f}s) | "
                f"best={info['best_time']:5.2f}s (lap {info['best_lap']:.2f}s) | cuts={info['cuts']} | "
                f"grd={info['grd']:.2f}s buoy={info['buoys']:.0f} | med={info['med_fit']:.2f} sig={cma.sigma:.3f}",
                flush=True,
            )

    # Phase 2: Live 6-boat Fierce pack races starting P5 (100% pure race time + CRN!)
    cma2 = SepCMAES(sub.dim, pop_size=pop_size, sigma0=max(0.10, cma.sigma * 0.75), device=dev)
    cma2.mean.copy_(best_u)
    cma2.C_diag.copy_(cma.C_diag)
    best_r_u = best_u.clone()
    best_r_fit = 1e9

    for g in range(1, race_gens + 1):
        tg = time.perf_counter()
        u_pop, z_pop = cma2.ask(include_mean_and_elite=best_r_u)
        if g == 1:
            u_pop[0].copy_(best_u)
            u_pop[2].zero_()
        fit, info = eval_hull_pop(
            sub, course, u_pop, hull_id, num_boats=6, frame_skip=frame_skip,
            seed=5000 * hull_id + g, cut_bridge=0.0,
        )
        if info["best_pure_fit"] < best_r_fit:
            best_r_fit = info["best_pure_fit"]
            best_r_u = u_pop[info["best_idx"]].clone()
        cma2.tell(u_pop, z_pop, fit)
        if g % 5 == 0 or g == 1 or g == race_gens:
            print(
                f"  [{name} Race g{g:2d}/{race_gens}] ({time.perf_counter()-tg:4.1f}s) | "
                f"best={info['best_time']:5.2f}s rk={info['rank']:.1f} (lap {info['best_lap']:.2f}s) | cuts={info['cuts']} | "
                f"grd={info['grd']:.2f}s buoy={info['buoys']:.0f} | med={info['med_fit']:.2f} sig={cma2.sigma:.3f}",
                flush=True,
            )

    # Validation selection on 16 Fierce seeds -> Strict held-out 32-seed Fierce A/B acceptance gate
    def eval_n_fierce(p, n_seeds: int, seed_base: int):
        torch.manual_seed(seed_base); torch.cuda.manual_seed(seed_base)
        s = LagoonCudaSim(course, num_envs=n_seeds, num_boats=6, frame_skip=frame_skip, device=dev)
        s.reset(boat_types=torch.full((n_seeds,), hull_id, dtype=torch.long, device=dev), paces=torch.full((n_seeds,), 2, dtype=torch.long, device=dev))
        for si in range(int(95.0 * 120.0 / frame_skip)):
            o, _ = s.get_obs(slots=[4])
            st, th, bo, *_ = p.get_action_and_value(o[:, 0, :], deterministic=True)
            s.step(st, th, bo, control_all=False)
            if si > int(64.0 * 120.0 / frame_skip) and si % 50 == 0 and (s.fin[:, 4] > 0).all():
                break
        fin = s.fin[:, 4]
        wr = 100.0 * ((fin > 0) & (s.rank[:, 4] == 1)).float().mean().item()
        tm = fin[fin > 0].mean().item() if (fin > 0).any() else 999.0
        bl = s.best_lap[:, 4].mean().item()
        resc = s.total_rescues[:, 4].float().mean().item()
        buoys = s.total_buoy_hits[:, 4].float().mean().item()
        cuts = [round(100.0 * s.in_cut_flags[:, 4, lp].float().mean().item(), 1) for lp in range(3)]
        return wr, tm, bl, resc, buoys, cuts

    candidates = [
        ("solo_best", sub.materialize_policy(best_u)),
        ("solo_mean", sub.materialize_policy(cma.mean)),
        ("race_mean", sub.materialize_policy(cma2.mean)),
        ("race_best", sub.materialize_policy(best_r_u)),
    ]
    best_cand_name, cand_pol, best_val_score = None, None, 1e9
    for cname, cpol in candidates:
        wr, tm, bl, re, by, ct = eval_n_fierce(cpol, n_seeds=16, seed_base=8000 + hull_id)
        sc = tm + 20.0 * re + (100.0 - wr) * 0.5
        print(f"    [{name} val16 {cname:<9}] time={tm:.2f}s lap={bl:.2f}s win={wr:.1f}% resc={re:.2f} buoy={by:.1f} cuts={ct}", flush=True)
        if sc < best_val_score:
            best_val_score = sc
            best_cand_name = cname
            cand_pol = cpol

    b_wr, b_tm, b_bl, b_re, b_by, b_ct = eval_n_fierce(base_pol, n_seeds=32, seed_base=9999 + hull_id)
    c_wr, c_tm, c_bl, c_re, c_by, c_ct = eval_n_fierce(cand_pol, n_seeds=32, seed_base=9999 + hull_id)
    print(
        f"  >>> [{name} 32-seed Fierce A/B ({best_cand_name})] "
        f"Base: {b_tm:.2f}s (lap {b_bl:.2f}s, win {b_wr:.1f}%, resc {b_re:.2f}, buoy {b_by:.1f}) "
        f"vs LoRA-WSP: {c_tm:.2f}s (lap {c_bl:.2f}s, win {c_wr:.1f}%, resc {c_re:.2f}, buoy {c_by:.1f}, cuts {c_ct})",
        flush=True,
    )

    if c_wr >= b_wr and c_re <= b_re + 0.01 and c_tm < b_tm:
        print(f"  >>> ACCEPTED {name} LoRA-WSP Specialist ({c_tm - b_tm:+.2f}s)!", flush=True)
        return cand_pol, {"accepted": True, "source": best_cand_name, "base_time": b_tm, "wsp_time": c_tm, "best_lap": c_bl, "win_rate": c_wr}
    else:
        print(f"  >>> Kept Base policy for {name}.", flush=True)
        return copy.deepcopy(base_pol), {"accepted": False, "source": "base", "base_time": b_tm, "wsp_time": c_tm, "best_lap": b_bl, "win_rate": b_wr}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=str(ROOT / "checkpoints_60hz/best.pt"))
    parser.add_argument("--out", type=str, default=str(ROOT / "checkpoints_60hz/specialists_best.pt"))
    parser.add_argument("--solo-gens", type=int, default=65)
    parser.add_argument("--race-gens", type=int, default=35)
    parser.add_argument("--pop-size", type=int, default=512)
    args = parser.parse_args()

    device = "cuda"
    course = CourseData(str(ROOT / "data"), device=device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    hidden = int(ckpt.get("hidden", 512))
    frame_skip = int(ckpt.get("frame_skip", 2))

    base_pol = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=hidden).to(device)
    base_pol.load_state_dict(ckpt["model_state_dict"])
    base_pol.eval()

    t0 = time.perf_counter()
    specialists = {}
    hull_stats = {}
    for h in range(3):
        pol_h, st_h = specialize_hull(
            base_pol, course, h,
            frame_skip=frame_skip, solo_gens=args.solo_gens, race_gens=args.race_gens, pop_size=args.pop_size,
        )
        specialists[h] = pol_h
        hull_stats[HULL_NAMES[h]] = st_h

    print(f"\nALL 3 SPECIALISTS COMPLETE in {(time.perf_counter()-t0)/60:.1f} min! Running full 216-race benchmark...")
    summary = evaluate_policy(specialists, course, n_seeds=24, frame_skip=frame_skip, verbose=False)
    print_full_table(summary)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "specialists": {h: specialists[h].state_dict() for h in range(3)},
            "hidden": hidden,
            "obs_dim": OBS_DIM,
            "priv_dim": PRIV_DIM,
            "frame_skip": frame_skip,
            "stage": "60Hz_Rank4_LoRA_WSP_Specialists",
            "total_steps": int(ckpt.get("total_steps", 0)),
            "hull_stats": hull_stats,
            "metrics": {
                "hz": summary["hz"],
                "fierce_win_rate": summary["fierce_win_rate"],
                "fierce_race_time": summary["fierce_race_time"],
                "fierce_best_lap": summary["fierce_best_lap"],
                "cut_l1": summary["cut_l1"],
                "cut_l2": summary["cut_l2"],
                "cut_l3": summary["cut_l3"],
                "rescues": summary["rescues"],
                "buoys": summary["buoys"],
            },
        },
        out_path,
    )
    print(f"Saved 3-hull specialists checkpoint -> {out_path}")


if __name__ == "__main__":
    main()
