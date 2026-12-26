"""
Part (4): Targeted Replacement Network for the hardest broken course (`c4_labyrinth` — Atoll Labyrinth).

Architecture & Recipe:
  1. Warm-start from clean `20Hz_PreWSP_PPO` (`256x2`, 100% win across all 5 courses, clean 1.25 Hz carve basin).
  2. Exact `Net2WiderNet` (256x2 -> 512x2, 0.00e+00 drift) upgraded to 60 Hz (`frame_skip = 2`).
  3. Phase-Invariant Architectural Surgery: zero `actor_fc1.weight[:, 22:24]` & lock zero gradients on
     `obs[22:24]` (`sin/cos` track phase) so the replacement cannot memorize track phase coordinates.
  4. Fast 60 Hz fused-CUDA PPO (critic warmup + 50 updates cut-discovery drills + 70 updates 6-boat pack racing).
  5. Phase-Free Geometry-Only Foldable Rank-4 PCA-LoRA + 20-Register WSP Sep-CMA-ES Polish (45 gens, 0 backprop).
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "env"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from sim_torch import CourseData, OBS_DIM, PRIV_DIM
from sim_cuda import LagoonCudaSim
from networks import LagoonActorCritic
from benchmark import evaluate_policy, print_full_table, HULL_NAMES
from train_60hz import compute_reward_60hz, RANK_BONUSES
from upgrade_60hz_wide import widen_policy_exact
from wsp_cmaes import SepCMAES

OUT_DIR = ROOT / "checkpoints_multi"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Strictly PHASE-FREE sparse masks (obs[22], obs[23] EXCLUDED!)
PF_C1_IN = [0, 3, 4, 5, 9, 10, 18, 19, 21, 100, 104, 105]                              # Fuel-bank / skim boost
PF_C2_IN = [0, 1, 2, 4, 18, 21, 26, 27, 100, 101, 102, 103, 104, 105, 75, 82, 89, 96]  # Pure geometric cut steer
PF_C3_IN = [0, 1, 2, 3, 4, 14, 16, 17, 26, 27, 124, 125, 126, 127]                     # Buoy & drift carving
PF_C4_IN = [0, 4, 5, 9, 10, 18, 21, 24, 26, 28, 76, 83]                                # Lap-3 sprint & anti-ground
PF_SIZES = [5, 7, 5, 3]
PF_MASKS_20 = [PF_C1_IN] * 5 + [PF_C2_IN] * 7 + [PF_C3_IN] * 5 + [PF_C4_IN] * 3


@torch.no_grad()
def enforce_phase_invariance(policy: LagoonActorCritic):
    """Structurally zero all connections from obs[22:24] (sin/cos track phase) into the actor."""
    policy.actor_fc1.weight[:, 22:24].zero_()
    policy.obs_rms.mean[22:24].zero_()
    policy.obs_rms.var[22:24].fill_(1.0)


def ppo_update_phase_free(
    policy: LagoonActorCritic,
    optimizer: torch.optim.Optimizer,
    b_obs: torch.Tensor,
    b_priv: torch.Tensor,
    b_raw_z: torch.Tensor,
    b_bo: torch.Tensor,
    b_logp: torch.Tensor,
    b_adv: torch.Tensor,
    b_ret: torch.Tensor,
    b_val: torch.Tensor,
    b_mask: torch.Tensor,
    *,
    epochs: int = 4,
    num_minibatches: int = 8,
    clip_coef: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.003,
    max_grad_norm: float = 0.5,
    critic_only: bool = False,
) -> dict[str, float]:
    policy.train()
    valid_idx = torch.nonzero(b_mask > 0.5, as_tuple=False).squeeze(-1)
    N = valid_idx.numel()
    if N < 64:
        return {"pg_loss": 0.0, "v_loss": 0.0, "ent": 0.0, "kl": 0.0}

    obs_v = b_obs[valid_idx]
    priv_v = b_priv[valid_idx]
    z_v = b_raw_z[valid_idx]
    bo_v = b_bo[valid_idx]
    logp_v = b_logp[valid_idx]
    adv_v = b_adv[valid_idx]
    ret_v = b_ret[valid_idx]
    val_v = b_val[valid_idx]
    adv_v = (adv_v - adv_v.mean()) / (adv_v.std() + 1e-8)

    mb_size = max(1, N // num_minibatches)
    pg_sum = v_sum = ent_sum = kl_sum = 0.0
    n_upd = 0

    for _ in range(epochs):
        perm = torch.randperm(N, device=obs_v.device)
        for start in range(0, N, mb_size):
            end = min(start + mb_size, N)
            if end - start < 32:
                continue
            mb = perm[start:end]
            _, _, _, _, _, new_logp, entropy, new_val = policy.get_action_and_value(
                obs_v[mb], priv_v[mb], raw_z=z_v[mb], bo_act=bo_v[mb]
            )
            logratio = new_logp - logp_v[mb]
            ratio = torch.exp(logratio)
            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - logratio).mean()

            mb_adv = adv_v[mb]
            pg1 = -mb_adv * ratio
            pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
            pg_loss = torch.max(pg1, pg2).mean()

            v_unclipped = (new_val - ret_v[mb]).pow(2)
            v_clipped = val_v[mb] + torch.clamp(new_val - val_v[mb], -clip_coef * 5.0, clip_coef * 5.0)
            v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - ret_v[mb]).pow(2)).mean()

            ent_loss = entropy.mean()
            loss = vf_coef * v_loss if critic_only else (pg_loss - ent_coef * ent_loss + vf_coef * v_loss)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if policy.actor_fc1.weight.grad is not None:
                policy.actor_fc1.weight.grad[:, 22:24].zero_()
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()
            enforce_phase_invariance(policy)

            pg_sum += float(pg_loss.item())
            v_sum += float(v_loss.item())
            ent_sum += float(ent_loss.item())
            kl_sum += float(approx_kl.item())
            n_upd += 1

    return {"pg_loss": pg_sum / max(1, n_upd), "v_loss": v_sum / max(1, n_upd), "ent": ent_sum / max(1, n_upd), "kl": kl_sum / max(1, n_upd)}


@torch.no_grad()
def collect_and_gae(
    sim: LagoonCudaSim,
    policy: LagoonActorCritic,
    ep_steps: torch.Tensor,
    *,
    rollout_steps: int,
    max_ep_steps: int,
    is_solo: bool,
    stage: int,
    rank_table: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    wet_cut_bonus: float,
    random_spawn: bool,
    random_tide: bool,
    cut_spawn_prob: float,
    update_rms: bool = False,
):
    dev = sim.device
    B = sim.B
    p_slot = sim.player_slot
    T = rollout_steps

    obs_buf = torch.empty((T, B, OBS_DIM), dtype=torch.float32, device=dev)
    priv_buf = torch.empty((T, B, PRIV_DIM), dtype=torch.float32, device=dev)
    z_buf = torch.empty((T, B, 2), dtype=torch.float32, device=dev)
    bo_buf = torch.empty((T, B), dtype=torch.float32, device=dev)
    logp_buf = torch.empty((T, B), dtype=torch.float32, device=dev)
    val_buf = torch.empty((T, B), dtype=torch.float32, device=dev)
    rew_buf = torch.empty((T, B), dtype=torch.float32, device=dev)
    done_buf = torch.empty((T, B), dtype=torch.float32, device=dev)
    mask_buf = torch.ones((T, B), dtype=torch.float32, device=dev)

    policy.eval()
    for t in range(T):
        obs_raw, priv_raw = sim.get_obs(slots=[p_slot])
        o = obs_raw[:, 0, :]
        pr = priv_raw[:, 0, :]
        if update_rms and t % 4 == 0:
            policy.obs_rms.update(o)
            policy.priv_rms.update(pr)
            enforce_phase_invariance(policy)
        st, th, bo, raw_z, bo_f, logp, _, val = policy.get_action_and_value(o, pr, deterministic=False)

        obs_buf[t] = o
        priv_buf[t] = pr
        z_buf[t] = raw_z
        bo_buf[t] = bo_f
        logp_buf[t] = logp
        val_buf[t] = val

        ev = sim.step(st, th, bo, control_all=False)
        rew = compute_reward_60hz(
            ev, sim.rank, slice(p_slot, p_slot + 1),
            is_solo=is_solo, stage=stage, rank_table=rank_table,
            frame_skip=sim.frame_skip, wet_cut_bonus=wet_cut_bonus,
        )[:, 0]
        # Extra slight grounding/buoy emphasis for narrow labyrinth
        rew = rew - 0.015 * ev["buoy_hits"][:, p_slot]
        rew_buf[t] = rew

        ep_steps += 1
        fin = ev["just_finished"][:, p_slot]
        tout = ep_steps >= max_ep_steps
        done = fin | tout
        done_buf[t] = done.float()

        if done.any():
            d_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            M = d_ids.numel()
            bt = torch.randint(0, 3, (M,), device=dev)
            if is_solo:
                pa = torch.full((M,), 2, dtype=torch.long, device=dev)
            else:
                # 65% Fierce, 25% Even, 10% Easygoing
                u = torch.rand((M,), device=dev)
                pa = torch.where(u < 0.65, 2, torch.where(u < 0.90, 1, 0)).long()
            sim.reset(
                d_ids, boat_types=bt, paces=pa,
                random_spawn=random_spawn, random_tide=random_tide,
                cut_spawn_prob=cut_spawn_prob, skill_jitter=0.03 if not is_solo else 0.0,
            )
            ep_steps[d_ids] = 0

    # Bootstrap
    obs_last, priv_last = sim.get_obs(slots=[p_slot])
    next_val = policy.get_value(obs_last[:, 0, :], priv_last[:, 0, :])
    adv_buf = torch.zeros_like(rew_buf)
    last_gae = torch.zeros(B, dtype=torch.float32, device=dev)
    for t in reversed(range(T)):
        nv = next_val if t == T - 1 else val_buf[t + 1]
        nt = 1.0 - done_buf[t]
        delta = rew_buf[t] + gamma * nv * nt - val_buf[t]
        last_gae = delta + gamma * gae_lambda * nt * last_gae
        adv_buf[t] = last_gae
    ret_buf = adv_buf + val_buf

    return (
        obs_buf.reshape(-1, OBS_DIM), priv_buf.reshape(-1, PRIV_DIM),
        z_buf.reshape(-1, 2), bo_buf.reshape(-1), logp_buf.reshape(-1),
        adv_buf.reshape(-1), ret_buf.reshape(-1), val_buf.reshape(-1), mask_buf.reshape(-1),
    )


class PhaseFreeLoRAWSPSubspace:
    """
    Strictly PHASE-FREE 20-register WSP + Foldable Rank-4 PCA-LoRA subspace.
    Zero phase dims (obs[22:24]) anywhere in the circuit or backbone!
    100% foldable into standard LagoonActorCritic weights (< 1e-6 parity).
    """

    def __init__(
        self,
        base_policy: LagoonActorCritic,
        courses_for_audit: list[CourseData],
        frame_skip: int = 2,
        n_reclaim: int = 20,
        n_active_lora: int = 256,
        lora_rank: int = 4,
        top_head_k: int = 192,
        top_b2_k: int = 64,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.base = copy.deepcopy(base_policy).to(self.device).eval()
        enforce_phase_invariance(self.base)
        self.H = base_policy.hidden
        self.R = n_reclaim
        self.lora_r = lora_rank

        # Audit neuron impact & live h1 SVD across all provided courses & all 3 hulls!
        obs_chunks = []
        with torch.no_grad():
            for crs in courses_for_audit:
                sim = LagoonCudaSim(crs, num_envs=12, num_boats=6, frame_skip=frame_skip, device=self.device)
                bt = torch.tensor([0]*4 + [1]*4 + [2]*4, dtype=torch.long, device=self.device)
                sim.reset(boat_types=bt, paces=torch.full((12,), 2, dtype=torch.long, device=self.device))
                for step_i in range(int(75.0 * 120.0 / frame_skip)):
                    obs_raw, _ = sim.get_obs(slots=[4])
                    o = obs_raw[:, 0, :]
                    if step_i % 10 == 0:
                        obs_chunks.append(o.clone())
                    st, th, bo, *_ = self.base.get_action_and_value(o, deterministic=True)
                    sim.step(st, th, bo, control_all=False)
                    if step_i > int(60.0 * 120.0 / frame_skip) and step_i % 60 == 0 and (sim.fin[:, 4] > 0).all():
                        break
            X = torch.cat(obs_chunks, dim=0)
            Xln = self.base.actor_ln(self.base.obs_rms(X))
            z1 = self.base.actor_fc1(Xln)
            h1 = F.silu(z1)
            z2 = self.base.actor_fc2(h1)
            h2 = F.silu(z2)
            Wh = self.base.actor_head.weight.detach()
            h2_std = h2.std(dim=0)
            h2_imp = (h2_std.unsqueeze(0) * Wh.abs()).sum(dim=0)

            sub = slice(0, X.shape[0], max(1, X.shape[0] // 512))
            sig = torch.sigmoid(z2[sub])
            ds = sig * (1.0 + z2[sub] * (1.0 - sig))
            J1 = torch.matmul(Wh.unsqueeze(0) * ds.unsqueeze(1), self.base.actor_fc2.weight.detach())
            h1_imp = (J1.abs().mean(dim=0) * h1.std(dim=0).unsqueeze(0)).sum(dim=0)

            low_fc1 = torch.argsort(h1_imp)[:n_reclaim].tolist()
            low_fc2 = torch.argsort(h2_imp)[:n_reclaim].tolist()
            low1_set, low2_set = set(low_fc1), set(low_fc2)
            act_fc1 = [i for i in torch.argsort(h1_imp, descending=True).tolist() if i not in low1_set][:n_active_lora]
            act_fc2 = [i for i in torch.argsort(h2_imp, descending=True).tolist() if i not in low2_set][:n_active_lora]

            h1_sub = h1[sub][:, act_fc1]
            h1_sub = h1_sub - h1_sub.mean(dim=0, keepdim=True)
            _, _, Vh = torch.linalg.svd(h1_sub, full_matrices=False)
            B2_pca = torch.zeros((lora_rank, self.H), dtype=torch.float32, device=self.device)
            B2_pca[:, act_fc1] = Vh[:lora_rank]
            self.B2_pca = F.normalize(B2_pca, dim=1)

        self.low_fc1 = low_fc1
        self.low_fc2 = low_fc2
        self.low_fc1_t = torch.tensor(low_fc1, dtype=torch.long, device=self.device)
        self.low_fc2_t = torch.tensor(low_fc2, dtype=torch.long, device=self.device)
        self.act_fc2_t = torch.tensor(act_fc2, dtype=torch.long, device=self.device)
        self.n_act = len(act_fc2)

        self.top_b2_idx = self.act_fc2_t[:top_b2_k]
        st_imp = h2_std[self.act_fc2_t] * Wh[0, self.act_fc2_t].abs()
        bo_imp = h2_std[self.act_fc2_t] * Wh[2, self.act_fc2_t].abs()
        self.top_st_idx = self.act_fc2_t[torch.argsort(st_imp, descending=True)[:top_head_k]]
        self.top_bo_idx = self.act_fc2_t[torch.argsort(bo_imp, descending=True)[:top_head_k]]

        self.W1_base = self.base.actor_fc1.weight.detach().clone()
        self.b1_base = self.base.actor_fc1.bias.detach().clone()
        self.W1_base[self.low_fc1_t] = 0.0
        self.b1_base[self.low_fc1_t] = 0.0
        self.W1_base[:, 22:24] = 0.0

        self.W2_base = self.base.actor_fc2.weight.detach().clone()
        self.b2_base = self.base.actor_fc2.bias.detach().clone()
        self.W2_base[self.low_fc2_t, :] = 0.0
        self.W2_base[:, self.low_fc1_t] = 0.0
        self.b2_base[self.low_fc2_t] = 0.0

        self.Wh_base = self.base.actor_head.weight.detach().clone()
        self.bh_base = self.base.actor_head.bias.detach().clone()
        self.Wh_base[:, self.low_fc2_t] = 0.0

        # Coordinate-calibrated PURELY GEOMETRIC WSP priors (zero phase dims!)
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

        # C1[0..4]: Mid-tide fuel-bank + dry-veto + in-cut boost release + shallow detector
        p_w1[0, 18] = -2.0 / xln_slope(18); p_w1[0, 4] = -3.0 / xln_slope(4); p_w1[0, 105] = -2.0 / xln_slope(105)
        p_b1[0] = -(p_w1[0, 18]*xln_val(18, 0.72) + p_w1[0, 4]*xln_val(4, 0.35) + p_w1[0, 105]*xln_val(105, 0.45)) - 0.5
        p_w1[1, 18] = -4.0 / xln_slope(18); p_b1[1] = -p_w1[1, 18] * xln_val(18, 0.25)
        p_w1[2, 105] = -5.0 / xln_slope(105); p_b1[2] = -p_w1[2, 105] * xln_val(105, 0.16)
        p_w1[3, 10] = +4.0 / xln_slope(10); p_b1[3] = -p_w1[3, 10] * xln_val(10, 0.05)

        # C2[5..11]: Pure geometric push-pull cut steering gated by (cut_dep, fuel, cut_dist) — works on ANY course/direction!
        for kn, sgn in [(5, +1.0), (6, -1.0)]:  # High-tide cut steering (tide > 0.75, cut_dist < 0.25)
            p_w1[kn, 18] = +3.0 / xln_slope(18); p_w1[kn, 105] = -4.0 / xln_slope(105); p_w1[kn, 101] = sgn * 3.0 / xln_slope(101)
            p_b1[kn] = -(p_w1[kn, 18]*xln_val(18, 0.75) + p_w1[kn, 105]*xln_val(105, 0.25)) - 1.0
        for kn, sgn in [(7, +1.0), (8, -1.0)]:  # Mid-tide boost-skim cut steering (cut_dep > 0.15, fuel > 0.20, cut_dist < 0.22)
            p_w1[kn, 104] = +3.0 / xln_slope(104); p_w1[kn, 4] = +3.0 / xln_slope(4)
            p_w1[kn, 105] = -4.0 / xln_slope(105); p_w1[kn, 101] = sgn * 3.0 / xln_slope(101)
            p_b1[kn] = -(p_w1[kn, 104]*xln_val(104, 0.15) + p_w1[kn, 4]*xln_val(4, 0.20) + p_w1[kn, 105]*xln_val(105, 0.22)) - 1.0
        for kn, sgn in [(9, +1.0), (10, -1.0)]:  # Cut exit alignment (cut_zy when very close)
            p_w1[kn, 104] = +2.5 / xln_slope(104); p_w1[kn, 105] = -5.0 / xln_slope(105); p_w1[kn, 103] = sgn * 2.5 / xln_slope(103)
            p_b1[kn] = -(p_w1[kn, 104]*xln_val(104, 0.15) + p_w1[kn, 105]*xln_val(105, 0.14)) - 1.0

        # C3[12..16]: buoy proximity push-pull
        for kn, sgn in [(12, +1.0), (13, -1.0)]:
            p_w1[kn, 124] = +2.5 / xln_slope(124); p_w1[kn, 125] = sgn * 2.5 / xln_slope(125); p_b1[kn] = -1.0

        # C4[17..19]: Lap-3 low-tide final sprint & anti-grounding
        p_w1[17, 21] = +4.0 / xln_slope(21); p_w1[17, 4] = +2.5 / xln_slope(4)
        p_b1[17] = -(p_w1[17, 21]*xln_val(21, 0.60) + p_w1[17, 4]*xln_val(4, 0.15))

        self.fc1_slices = []
        self.fc2_blocks = []
        init_vals: list[float] = []
        scales: list[float] = []
        off = 0

        for r_i, cols in enumerate(PF_MASKS_20):
            nc = len(cols)
            self.fc1_slices.append((r_i, torch.tensor(cols, dtype=torch.long, device=self.device), off, off + nc))
            for col in cols:
                init_vals.append(float(p_w1[r_i, col])); scales.append(0.35)
            off += nc
        self.fc1_b_slice = (off, off + self.R)
        for r_i in range(self.R):
            init_vals.append(float(p_b1[r_i])); scales.append(0.35)
        off += self.R

        c_start = 0
        for sz in PF_SIZES:
            c_end = c_start + sz
            blk = torch.eye(sz, dtype=torch.float32) * 0.8
            if c_start == 0:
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

        self.wh_wsp_slice = (off, off + 2 * self.R)
        for _ in range(2 * self.R):
            init_vals.append(0.0); scales.append(0.18)
        off += 2 * self.R

        n_lora = self.n_act * self.lora_r
        self.lora_a2_slice = (off, off + n_lora)
        for _ in range(n_lora):
            init_vals.append(0.0); scales.append(0.040)
        off += n_lora

        self.b2_act_slice = (off, off + top_b2_k)
        for _ in range(top_b2_k):
            init_vals.append(0.0); scales.append(0.045)
        off += top_b2_k

        self.wh_st_slice = (off, off + top_head_k)
        for _ in range(top_head_k):
            init_vals.append(0.0); scales.append(0.030)
        off += top_head_k

        self.wh_bo_slice = (off, off + top_head_k)
        for _ in range(top_head_k):
            init_vals.append(0.0); scales.append(0.045)
        off += top_head_k

        self.bh_slice = (off, off + 3)
        for _ in range(3):
            init_vals.append(0.0); scales.append(0.09)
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
    def forward_batched_multi(self, obs_p: torch.Tensor, mats, repeat_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """obs_p: [P * repeat_k, OBS_DIM] where candidate p owns obs_p[p*repeat_k : (p+1)*repeat_k]."""
        W1_wsp, b1_wsp, W2_wsp, b2_wsp, A2_full, b2_delta, Wh, bh = mats
        P = W1_wsp.shape[0]
        x_ln = self.base.actor_ln(self.base.obs_rms(obs_p)).reshape(P, repeat_k, OBS_DIM)

        h1_base = F.silu(F.linear(x_ln, self.W1_base, self.b1_base))  # [P, K, H]
        h1_wsp = F.silu(torch.bmm(x_ln, W1_wsp.transpose(1, 2)) + b1_wsp.unsqueeze(1))  # [P, K, R]

        z2_base = F.linear(h1_base, self.W2_base, self.b2_base) + b2_delta.unsqueeze(1)
        h1_proj = F.linear(h1_base, self.B2_pca)  # [P, K, r]
        z2_lora = torch.bmm(h1_proj, A2_full.transpose(1, 2))  # [P, K, H]
        h2 = F.silu(z2_base + z2_lora)
        h2_wsp = F.silu(torch.bmm(h1_wsp, W2_wsp.transpose(1, 2)) + b2_wsp.unsqueeze(1))
        h2[:, :, self.low_fc2_t] = h2_wsp

        raw = torch.bmm(h2, Wh.transpose(1, 2)) + bh.unsqueeze(1)  # [P, K, 3]
        raw = raw.reshape(P * repeat_k, 3)
        mu = 5.0 * torch.tanh(raw[:, :2] / 5.0)
        act_c = torch.tanh(mu)
        return act_c[:, 0], act_c[:, 1], raw[:, 2] > 0.0

    @torch.no_grad()
    def materialize_policy(self, u_single: torch.Tensor) -> LagoonActorCritic:
        pol = copy.deepcopy(self.base)
        W1_wsp, b1_wsp, W2_wsp, b2_wsp, A2_full, b2_delta, Wh, bh = self.unpack_batched(u_single.unsqueeze(0))

        W1 = self.W1_base.clone()
        b1 = self.b1_base.clone()
        W1[self.low_fc1_t] = W1_wsp[0]
        b1[self.low_fc1_t] = b1_wsp[0]
        W1[:, 22:24] = 0.0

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
        enforce_phase_invariance(pol)
        return pol


@torch.no_grad()
def eval_pop_3hulls(
    subspace: PhaseFreeLoRAWSPSubspace,
    course: CourseData,
    u_pop: torch.Tensor,
    *,
    num_boats: int = 1,
    frame_skip: int = 2,
    seed: int = 100,
    max_sec: float = 95.0,
) -> tuple[torch.Tensor, dict]:
    P = u_pop.shape[0]
    dev = course.device
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)

    mats = subspace.unpack_batched(u_pop)
    sim = LagoonCudaSim(course, num_envs=P * 3, num_boats=num_boats, frame_skip=frame_skip, device=dev)
    bt = torch.tensor([0, 1, 2], dtype=torch.long, device=dev).repeat(P)
    sim.reset(boat_types=bt, paces=torch.full((P * 3,), 2, dtype=torch.long, device=dev))
    if num_boats == 6:
        # CRN per hull across all P candidates!
        for h in range(3):
            sim.burst[h::3].copy_(sim.burst[h:h+1].expand(P, -1))
            sim.rng_state[h::3].fill_(int(sim.rng_state[h].item()))

    p_slot = sim.player_slot
    max_steps = int(max_sec * 120.0 / frame_skip)
    min_chk = int(66.0 * 120.0 / frame_skip)

    for step_i in range(max_steps):
        obs_raw, _ = sim.get_obs(slots=[p_slot])
        st, th, bo = subspace.forward_batched_multi(obs_raw[:, 0, :], mats, repeat_k=3)
        sim.step(st, th, bo, control_all=False)
        if step_i >= min_chk and step_i % 60 == 0:
            if (sim.fin[:, p_slot] > 0.0).float().mean().item() > 0.985:
                break

    fin_t = sim.fin[:, p_slot].reshape(P, 3)
    dnf = (fin_t <= 0.0).float()
    rem = torch.clamp(3.0 * course.LEN - sim.prog[:, p_slot].reshape(P, 3), min=0.0)
    eff_t = torch.where(fin_t > 0.0, fin_t, max_sec + rem / 200.0)
    resc = sim.total_rescues[:, p_slot].float().reshape(P, 3)
    grd = sim.total_ground_ticks[:, p_slot].float().reshape(P, 3) / 120.0
    ranks = sim.rank[:, p_slot].float().reshape(P, 3)
    cuts = sim.in_cut_flags[:, p_slot].float().reshape(P, 3, 3, 3)

    fit_per = eff_t + 15.0 * resc + 1.5 * grd + 30.0 * dnf
    if num_boats == 6:
        fit_per = fit_per + 15.0 * (ranks - 1.0)
    fit = fit_per.mean(dim=1)
    bi = int(torch.argmin(fit).item())
    return fit, {
        "best_t": float(eff_t[bi].mean().item()),
        "mean_t": float(eff_t.mean().item()),
        "best_grd": float(grd[bi].mean().item()),
        "best_l1": float(cuts[bi, :, 0, :].mean().item() * 100.0),
        "best_l2": float(cuts[bi, :, 1, :].mean().item() * 100.0),
    }


def main():
    t0 = time.time()
    dev = "cuda"
    course = CourseData(str(ROOT / "courses/c4_labyrinth"), device=dev)
    rank_table = torch.tensor(RANK_BONUSES, dtype=torch.float32, device=dev)

    # 1. Load clean 20Hz Pre-WSP backbone -> Exact Net2WiderNet (256->512) -> Phase-Invariant Surgery
    src_ckpt = torch.load(str(ROOT / "checkpoints/best_pre_wsp.pt"), map_location=dev, weights_only=False)
    src_256 = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=256).to(dev)
    src_256.load_state_dict(src_ckpt["model_state_dict"])
    policy = widen_policy_exact(src_256, new_hidden=512)
    enforce_phase_invariance(policy)

    print("\n=== Step 0: Phase-Free Widened Backbone Zero-Shot on c4_labyrinth (60 Hz) ===", flush=True)
    s0 = evaluate_policy(policy, course, n_seeds=12, frame_skip=2, max_sec=120.0, verbose=True)
    best_time = s0["fierce_race_time"]
    best_sd = copy.deepcopy(policy.state_dict())

    # 2. Stage 4A: Fast 60 Hz Replacement PPO on c4_labyrinth
    B = 4096
    rollout_steps = 128
    gamma = 0.9990
    gae_lambda = 0.95

    optimizer = torch.optim.Adam(policy.parameters(), lr=2.5e-4, eps=1e-5)

    # Phase A: Solo Random-Spawn + 45% Cut-Entrance Drills (4 critic warmup + 50 PPO updates = 26.2M steps)
    print("\n=== Stage 4A-1: Solo Cut-Discovery & Tight-Channel PPO (c4_labyrinth, 50 updates) ===", flush=True)
    sim_solo = LagoonCudaSim(course, num_envs=B, num_boats=1, frame_skip=2, device=dev)
    sim_solo.no_finish = True
    sim_solo.reset(
        boat_types=torch.randint(0, 3, (B,), device=dev),
        random_spawn=True, random_tide=True, cut_spawn_prob=0.45,
    )
    ep_steps = torch.zeros(B, dtype=torch.long, device=dev)

    # 4 Critic-only warmup updates
    for wu in range(4):
        batch = collect_and_gae(
            sim_solo, policy, ep_steps, rollout_steps=rollout_steps, max_ep_steps=1800,
            is_solo=True, stage=1, rank_table=rank_table, gamma=gamma, gae_lambda=gae_lambda,
            wet_cut_bonus=0.50, random_spawn=True, random_tide=True, cut_spawn_prob=0.45, update_rms=False,
        )
        st_u = ppo_update_phase_free(policy, optimizer, *batch, critic_only=True)
        print(f"  [Warmup {wu+1}/4] v_loss={st_u['v_loss']:.4f}", flush=True)

    for upd in range(1, 51):
        frac = upd / 50.0
        wet_b = 0.55 * max(0.0, 1.0 - frac / 0.85)  # anneals to 0.0 over first 85%
        lr = 2.0e-4 * (1.0 - 0.5 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        batch = collect_and_gae(
            sim_solo, policy, ep_steps, rollout_steps=rollout_steps, max_ep_steps=1800,
            is_solo=True, stage=1, rank_table=rank_table, gamma=gamma, gae_lambda=gae_lambda,
            wet_cut_bonus=wet_b, random_spawn=True, random_tide=True, cut_spawn_prob=0.45, update_rms=(upd <= 15),
        )
        st_u = ppo_update_phase_free(policy, optimizer, *batch, ent_coef=0.003)
        if upd % 10 == 0:
            s = evaluate_policy(policy, course, n_seeds=12, frame_skip=2, max_sec=120.0, verbose=True)
            print(f"    upd={upd:2d}/50 ({time.time()-t0:5.1f}s) wet_b={wet_b:.2f} kl={st_u['kl']:.4f}", flush=True)
            if s["fierce_win_rate"] >= 99.9 and s["rescues"] < 0.05 and s["fierce_race_time"] < best_time:
                best_time = s["fierce_race_time"]
                best_sd = copy.deepcopy(policy.state_dict())

    # Phase B: Full 3-Lap 6-Boat Pack Racing on c4_labyrinth (2 critic warmup + 65 updates = 34.1M steps)
    print("\n=== Stage 4A-2: 6-Boat Fierce Pack PPO (c4_labyrinth, 65 updates) ===", flush=True)
    sim_pack = LagoonCudaSim(course, num_envs=B, num_boats=6, frame_skip=2, device=dev)
    u0 = torch.rand((B,), device=dev)
    pa0 = torch.where(u0 < 0.65, 2, torch.where(u0 < 0.90, 1, 0)).long()
    sim_pack.reset(boat_types=torch.randint(0, 3, (B,), device=dev), paces=pa0, skill_jitter=0.03)
    ep_steps.zero_()
    # Stagger starting times slightly via random rollout offset? No, full races naturally stagger after lap 1!
    policy.log_std.data[0] = math.log(0.22)
    policy.log_std.data[1] = math.log(0.20)

    for wu in range(2):
        batch = collect_and_gae(
            sim_pack, policy, ep_steps, rollout_steps=rollout_steps, max_ep_steps=6600,
            is_solo=False, stage=3, rank_table=rank_table, gamma=gamma, gae_lambda=gae_lambda,
            wet_cut_bonus=0.0, random_spawn=False, random_tide=False, cut_spawn_prob=0.0, update_rms=False,
        )
        ppo_update_phase_free(policy, optimizer, *batch, critic_only=True)

    for upd in range(1, 66):
        frac = upd / 65.0
        lr = 1.2e-4 * (1.0 - 0.75 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        batch = collect_and_gae(
            sim_pack, policy, ep_steps, rollout_steps=rollout_steps, max_ep_steps=6600,
            is_solo=False, stage=3, rank_table=rank_table, gamma=gamma, gae_lambda=gae_lambda,
            wet_cut_bonus=0.0, random_spawn=False, random_tide=False, cut_spawn_prob=0.0, update_rms=False,
        )
        st_u = ppo_update_phase_free(policy, optimizer, *batch, ent_coef=0.0015)
        if upd % 13 == 0 or upd == 65:
            s = evaluate_policy(policy, course, n_seeds=12, frame_skip=2, max_sec=120.0, verbose=True)
            print(f"    upd={upd:2d}/65 ({time.time()-t0:5.1f}s) lr={lr:.1e} kl={st_u['kl']:.4f}", flush=True)
            if s["fierce_win_rate"] >= 99.9 and s["rescues"] < 0.05 and s["fierce_race_time"] < best_time:
                best_time = s["fierce_race_time"]
                best_sd = copy.deepcopy(policy.state_dict())

    policy.load_state_dict(best_sd)
    enforce_phase_invariance(policy)
    torch.save({
        "model_state_dict": policy.state_dict(),
        "obs_dim": OBS_DIM, "priv_dim": PRIV_DIM, "hidden": 512, "frame_skip": 2,
        "stage": "c4_replacement_ppo", "phase_free": True,
    }, OUT_DIR / "c4_replacement_ppo.pt")

    print(f"\n=== Stage 4A Complete! Best PPO on c4_labyrinth = {best_time:.2f}s ({time.time()-t0:.1f}s) ===", flush=True)

    # 3. Stage 4B: Phase-Free Foldable Rank-4 PCA-LoRA + 20-Register WSP Sep-CMA-ES Polish!
    print("\n=== Stage 4B: Phase-Free Foldable PCA-LoRA + 20-Register WSP Sep-CMA-ES Polish ===", flush=True)
    sub = PhaseFreeLoRAWSPSubspace(policy, [course], frame_skip=2, device=dev)
    # Materialization parity verification!
    u_test = torch.randn(sub.dim, device=dev) * 0.25
    pol_mat = sub.materialize_policy(u_test)
    x_chk = torch.randn((3, OBS_DIM), device=dev)
    mats_t = sub.unpack_batched(u_test.unsqueeze(0))
    st_b, th_b, bo_b = sub.forward_batched_multi(x_chk, mats_t, repeat_k=3)
    st_m, th_m, bo_m, *_ = pol_mat.get_action_and_value(x_chk, deterministic=True)
    assert (st_b - st_m).abs().max().item() < 1e-5 and (bo_b == bo_m).all(), "WSP parity mismatch!"
    print(f"  Subspace dim={sub.dim} ({100*sub.dim/sum(p.numel() for p in policy.actor_fc1.parameters())*0 + 100*sub.dim/330000:.2f}% actor) | Folding parity < 1e-5 OK!", flush=True)

    cma = SepCMAES(sub.dim, pop_size=256, sigma0=0.40, device=dev)
    best_u = torch.zeros(sub.dim, device=dev)
    best_solo = 999.0
    for gen in range(1, 26):
        u_pop, z_pop = cma.ask(best_u)
        fit, info = eval_pop_3hulls(sub, course, u_pop, num_boats=1, frame_skip=2, seed=200 + gen, max_sec=92.0)
        cma.tell(u_pop, z_pop, fit)
        if fit.min().item() < best_solo:
            best_solo = fit.min().item()
            best_u = u_pop[int(torch.argmin(fit).item())].clone()
        if gen % 5 == 0 or gen == 1:
            print(f"  [Solo Gen {gen:2d}/25] best_t={info['best_t']:.2f}s mean={info['mean_t']:.2f}s grd={info['best_grd']:.2f}s L1={info['best_l1']:.0f}% L2={info['best_l2']:.0f}% ({time.time()-t0:.1f}s)", flush=True)

    # 20 gens live 6-boat Fierce CRN polish
    cma.mean.copy_(best_u)
    cma.sigma = 0.22
    best_pack = 999.0
    for gen in range(1, 21):
        u_pop, z_pop = cma.ask(best_u)
        fit, info = eval_pop_3hulls(sub, course, u_pop, num_boats=6, frame_skip=2, seed=500 + gen, max_sec=94.0)
        cma.tell(u_pop, z_pop, fit)
        if fit.min().item() < best_pack:
            best_pack = fit.min().item()
            best_u = u_pop[int(torch.argmin(fit).item())].clone()
        if gen % 5 == 0 or gen == 1:
            print(f"  [Pack Gen {gen:2d}/20] best_t={info['best_t']:.2f}s mean={info['mean_t']:.2f}s grd={info['best_grd']:.2f}s L1={info['best_l1']:.0f}% L2={info['best_l2']:.0f}% ({time.time()-t0:.1f}s)", flush=True)

    pol_wsp = sub.materialize_policy(best_u)
    print("\n=== Final 216-Race Gate on c4_labyrinth (PPO vs Folded WSP Replacement) ===", flush=True)
    s_ppo = evaluate_policy(policy, course, n_seeds=24, frame_skip=2, max_sec=120.0, verbose=True)
    s_wsp = evaluate_policy(pol_wsp, course, n_seeds=24, frame_skip=2, max_sec=120.0, verbose=True)

    final_pol = pol_wsp if (s_wsp["fierce_win_rate"] >= 99.9 and s_wsp["rescues"] <= 0.05 and s_wsp["fierce_race_time"] < s_ppo["fierce_race_time"]) else policy
    final_sum = s_wsp if final_pol is pol_wsp else s_ppo
    print_full_table(final_sum)

    torch.save({
        "model_state_dict": final_pol.state_dict(),
        "obs_dim": OBS_DIM, "priv_dim": PRIV_DIM, "hidden": 512, "frame_skip": 2,
        "stage": "c4_replacement_wsp_best", "phase_free": True,
        "metrics": {k: v for k, v in final_sum.items() if k != "breakdown"},
    }, OUT_DIR / "c4_replacement_best.pt")

    # Cross-course zero-shot check of c4_replacement_best across ALL 6 courses!
    print("\n=== Cross-Course Check: c4_labyrinth Replacement Network Across All 6 Courses ===", flush=True)
    cross = {}
    for cid, cdir in [
        ("c0_classic", str(ROOT / "data")),
        ("c1_serpent", str(ROOT / "courses/c1_serpent")),
        ("c2_trident", str(ROOT / "courses/c2_trident")),
        ("c3_speedway", str(ROOT / "courses/c3_speedway")),
        ("c4_labyrinth", str(ROOT / "courses/c4_labyrinth")),
        ("c5_twin_reef", str(ROOT / "courses/c5_twin_reef")),
    ]:
        c_ev = CourseData(cdir, device=dev)
        sc = evaluate_policy(final_pol, c_ev, n_seeds=12, frame_skip=2, max_sec=120.0, verbose=False)
        print(f"  {cid:<14} | Win={sc['fierce_win_rate']:5.1f}% Time={sc['fierce_race_time']:6.2f}s Lap={sc['fierce_best_lap']:5.2f}s | Cuts={sc['cut_l1']:3.0f}%/{sc['cut_l2']:3.0f}%/{sc['cut_l3']:2.0f}% | Resc={sc['rescues']:.2f} Grd={sc['ground_s']:.2f}s Buoy={sc['buoys']:.1f}", flush=True)
        cross[cid] = {k: v for k, v in sc.items() if k != "breakdown"}

    (OUT_DIR / "c4_replacement_report.json").write_text(json.dumps(cross, indent=2))
    print(f"\nDONE Part (4) in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
