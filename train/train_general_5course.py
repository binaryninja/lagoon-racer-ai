"""
Part (5): General Single-Network 60 Hz Policy Across ALL 5 New Lagoon Racer Courses.

Key Design Principles (Directly Informed by Part 3 Failure Audit & Part 4 Replacement):
  1. Strict Phase Invariance (`W1[:, 22:24] = 0` locked): removes global track-phase GPS memorization
     so steering & cut-taking rely 100% on egocentric spline lookahead, 35-probe depth radar,
     and relative next-cut vectors `(cut_ex, cut_ey, cut_zx, cut_zy, tide - maxH, cut_dist)`.
  2. Clean Warm-Start via Exact `Net2WiderNet` (256x2 -> 512x2, 0.00e+00 drift) from `20Hz_PreWSP_PPO`,
     retaining the resonant 1.25 Hz carve-to-boost basin without Course-0 WSP phase corruption.
  3. Simultaneous 5-Course Stratified GPU Rollouts (5 x 1,024 = 5,120 parallel envs per step):
     every PPO minibatch trains uniformly across CW & CCW courses, wide sweepers & tight labyrinths,
     and all 15 unique sandbar cuts (zero catastrophic forgetting!).
  4. Multi-Course Phase-Free Foldable Rank-4 PCA-LoRA + 20-Register WSP Sep-CMA-ES Final Polish:
     every candidate is evaluated simultaneously across ALL 5 courses x ALL 3 hulls (15 full 3-lap
     races per candidate, P=128 -> 1,920 races/gen on fused sm_120 CUDA!), optimizing exact
     undiscounted multi-course mean finish time with zero single-course overfitting.
  5. A last check on the original course (`c0_classic`). No stage here trains on it, but the starting network did,
     so it is not a held-out test. For that, see courses c6 to c10 and `eval/courses.py`.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "env"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from sim_torch import CourseData, OBS_DIM, PRIV_DIM
from sim_cuda import LagoonCudaSim
from networks import LagoonActorCritic
from benchmark import evaluate_policy
from train_60hz import compute_reward_60hz, RANK_BONUSES
from upgrade_60hz_wide import widen_policy_exact
from wsp_cmaes import SepCMAES
from train_replacement_c4 import (
    enforce_phase_invariance,
    ppo_update_phase_free,
    PhaseFreeLoRAWSPSubspace,
)

OUT_DIR = ROOT / "checkpoints_multi"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_COURSES = [
    ("c1_serpent", str(ROOT / "courses/c1_serpent"), 96.18),
    ("c2_trident", str(ROOT / "courses/c2_trident"), 98.31),
    ("c3_speedway", str(ROOT / "courses/c3_speedway"), 89.62),
    ("c4_labyrinth", str(ROOT / "courses/c4_labyrinth"), 103.67),
    ("c5_twin_reef", str(ROOT / "courses/c5_twin_reef"), 100.11),
]
ORIGINAL_COURSE = ("c0_classic", str(ROOT / "data"), 100.33)


@torch.no_grad()
def collect_5course_and_gae(
    sims: list[LagoonCudaSim],
    policy: LagoonActorCritic,
    ep_steps_list: list[torch.Tensor],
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
    """Step all 5 courses simultaneously in ONE batched GPU forward pass per rollout tick."""
    C = len(sims)
    Bc = sims[0].B
    Btot = C * Bc
    dev = sims[0].device
    p_slot = sims[0].player_slot
    T = rollout_steps

    obs_buf = torch.empty((T, Btot, OBS_DIM), dtype=torch.float32, device=dev)
    priv_buf = torch.empty((T, Btot, PRIV_DIM), dtype=torch.float32, device=dev)
    z_buf = torch.empty((T, Btot, 2), dtype=torch.float32, device=dev)
    bo_buf = torch.empty((T, Btot), dtype=torch.float32, device=dev)
    logp_buf = torch.empty((T, Btot), dtype=torch.float32, device=dev)
    val_buf = torch.empty((T, Btot), dtype=torch.float32, device=dev)
    rew_buf = torch.empty((T, Btot), dtype=torch.float32, device=dev)
    done_buf = torch.empty((T, Btot), dtype=torch.float32, device=dev)
    mask_buf = torch.ones((T, Btot), dtype=torch.float32, device=dev)

    policy.eval()
    for t in range(T):
        obs_parts = []
        priv_parts = []
        for sim in sims:
            o_i, p_i = sim.get_obs(slots=[p_slot])
            obs_parts.append(o_i[:, 0, :])
            priv_parts.append(p_i[:, 0, :])
        o_all = torch.cat(obs_parts, dim=0)
        p_all = torch.cat(priv_parts, dim=0)

        if update_rms and t % 4 == 0:
            policy.obs_rms.update(o_all)
            policy.priv_rms.update(p_all)
            enforce_phase_invariance(policy)

        st, th, bo, raw_z, bo_f, logp, _, val = policy.get_action_and_value(o_all, p_all, deterministic=False)

        obs_buf[t] = o_all
        priv_buf[t] = p_all
        z_buf[t] = raw_z
        bo_buf[t] = bo_f
        logp_buf[t] = logp
        val_buf[t] = val

        for ci, sim in enumerate(sims):
            sl = slice(ci * Bc, (ci + 1) * Bc)
            ev = sim.step(st[sl], th[sl], bo[sl], control_all=False)
            rew = compute_reward_60hz(
                ev, sim.rank, slice(p_slot, p_slot + 1),
                is_solo=is_solo, stage=stage, rank_table=rank_table,
                frame_skip=sim.frame_skip, wet_cut_bonus=wet_cut_bonus,
            )[:, 0]
            rew = rew - 0.010 * ev["buoy_hits"][:, p_slot]
            rew_buf[t, sl] = rew

            ep_steps_list[ci] += 1
            fin = ev["just_finished"][:, p_slot]
            tout = ep_steps_list[ci] >= max_ep_steps
            done = fin | tout
            done_buf[t, sl] = done.float()

            if done.any():
                d_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
                M = d_ids.numel()
                bt = torch.randint(0, 3, (M,), device=dev)
                if is_solo:
                    pa = torch.full((M,), 2, dtype=torch.long, device=dev)
                else:
                    u = torch.rand((M,), device=dev)
                    pa = torch.where(u < 0.65, 2, torch.where(u < 0.90, 1, 0)).long()
                sim.reset(
                    d_ids, boat_types=bt, paces=pa,
                    random_spawn=random_spawn, random_tide=random_tide,
                    cut_spawn_prob=cut_spawn_prob, skill_jitter=0.03 if not is_solo else 0.0,
                )
                ep_steps_list[ci][d_ids] = 0

    # Bootstrap
    o_last = torch.cat([sim.get_obs(slots=[p_slot])[0][:, 0, :] for sim in sims], dim=0)
    p_last = torch.cat([sim.get_obs(slots=[p_slot])[1][:, 0, :] for sim in sims], dim=0)
    next_val = policy.get_value(o_last, p_last)

    adv_buf = torch.zeros_like(rew_buf)
    last_gae = torch.zeros(Btot, dtype=torch.float32, device=dev)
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


@torch.no_grad()
def eval_all_5(policy: LagoonActorCritic, courses: list[tuple[str, CourseData, float]], n_seeds: int = 8) -> tuple[float, float, float, dict]:
    per = {}
    times, wins, rescs, l1s, l2s, grds = [], [], [], [], [], []
    for cid, crs, rob_t in courses:
        s = evaluate_policy(policy, crs, n_seeds=n_seeds, frame_skip=2, max_sec=120.0, verbose=False)
        per[cid] = {k: v for k, v in s.items() if k != "breakdown"}
        per[cid]["robot_time"] = rob_t
        per[cid]["skip_time"] = s["breakdown"][("Skipjack", "Fierce")]["race_time"]
        per[cid]["marl_time"] = s["breakdown"][("Marlin", "Fierce")]["race_time"]
        per[cid]["barr_time"] = s["breakdown"][("Barracuda", "Fierce")]["race_time"]
        times.append(s["fierce_race_time"])
        wins.append(s["fierce_win_rate"])
        rescs.append(s["rescues"])
        l1s.append(s["cut_l1"])
        l2s.append(s["cut_l2"])
        grds.append(s["ground_s"])
    mean_t = sum(times) / len(times)
    min_w = min(wins)
    mean_r = sum(rescs) / len(rescs)
    print(
        f"  [5-Course Avg] Time={mean_t:6.2f}s | MinWin={min_w:5.1f}% | Cuts={sum(l1s)/5:4.0f}%/{sum(l2s)/5:4.0f}% | "
        f"Resc={mean_r:.2f} Grd={sum(grds)/5:.2f}s | "
        + " ".join(f"{cid[:2]}={per[cid]['fierce_race_time']:.1f}" for cid, _, _ in courses),
        flush=True,
    )
    return mean_t, min_w, mean_r, per


@torch.no_grad()
def eval_pop_all5_3hulls(
    subspace: PhaseFreeLoRAWSPSubspace,
    courses: list[CourseData],
    u_pop: torch.Tensor,
    *,
    num_boats: int = 1,
    frame_skip: int = 2,
    seed: int = 100,
    max_sec: float = 92.0,
) -> tuple[torch.Tensor, dict]:
    """Evaluate every candidate in u_pop across ALL 5 courses x ALL 3 hulls simultaneously!"""
    P = u_pop.shape[0]
    C = len(courses)
    dev = courses[0].device
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)

    mats = subspace.unpack_batched(u_pop)
    bt = torch.tensor([0, 1, 2], dtype=torch.long, device=dev).repeat(P)
    sims = []
    for crs in courses:
        sim = LagoonCudaSim(crs, num_envs=P * 3, num_boats=num_boats, frame_skip=frame_skip, device=dev)
        sim.reset(boat_types=bt, paces=torch.full((P * 3,), 2, dtype=torch.long, device=dev))
        if num_boats == 6:
            for h in range(3):
                sim.burst[h::3].copy_(sim.burst[h:h+1].expand(P, -1))
                sim.rng_state[h::3].fill_(int(sim.rng_state[h].item()))
        sims.append(sim)

    p_slot = sims[0].player_slot
    max_steps = int(max_sec * 120.0 / frame_skip)
    min_chk = int(60.0 * 120.0 / frame_skip)
    active = [True] * C

    for step_i in range(max_steps):
        any_act = False
        for ci, sim in enumerate(sims):
            if not active[ci]:
                continue
            any_act = True
            obs_raw, _ = sim.get_obs(slots=[p_slot])
            st, th, bo = subspace.forward_batched_multi(obs_raw[:, 0, :], mats, repeat_k=3)
            sim.step(st, th, bo, control_all=False)
            if step_i >= min_chk and step_i % 60 == 0:
                if (sim.fin[:, p_slot] > 0.0).float().mean().item() > 0.985:
                    active[ci] = False
        if not any_act:
            break

    fit_total = torch.zeros(P, dtype=torch.float32, device=dev)
    t_total = torch.zeros(P, dtype=torch.float32, device=dev)
    grd_total = torch.zeros(P, dtype=torch.float32, device=dev)
    l1_total = torch.zeros(P, dtype=torch.float32, device=dev)
    l2_total = torch.zeros(P, dtype=torch.float32, device=dev)

    for crs, sim in zip(courses, sims):
        fin_t = sim.fin[:, p_slot].reshape(P, 3)
        dnf = (fin_t <= 0.0).float()
        rem = torch.clamp(3.0 * crs.LEN - sim.prog[:, p_slot].reshape(P, 3), min=0.0)
        eff_t = torch.where(fin_t > 0.0, fin_t, max_sec + rem / 200.0)
        resc = sim.total_rescues[:, p_slot].float().reshape(P, 3)
        grd = sim.total_ground_ticks[:, p_slot].float().reshape(P, 3) / 120.0
        ranks = sim.rank[:, p_slot].float().reshape(P, 3)
        cuts = sim.in_cut_flags[:, p_slot].float().reshape(P, 3, 3, 3)

        fit_c = eff_t + 15.0 * resc + 1.5 * grd + 30.0 * dnf
        if num_boats == 6:
            fit_c = fit_c + 15.0 * (ranks - 1.0)
        fit_total += fit_c.mean(dim=1) / C
        t_total += eff_t.mean(dim=1) / C
        grd_total += grd.mean(dim=1) / C
        l1_total += cuts[:, :, 0, :].mean(dim=(1, 2)) * (100.0 / C)
        l2_total += cuts[:, :, 1, :].mean(dim=(1, 2)) * (100.0 / C)

    bi = int(torch.argmin(fit_total).item())
    return fit_total, {
        "best_t": float(t_total[bi].item()),
        "mean_t": float(t_total.mean().item()),
        "best_grd": float(grd_total[bi].item()),
        "best_l1": float(l1_total[bi].item()),
        "best_l2": float(l2_total[bi].item()),
    }


def main():
    t0 = time.time()
    dev = "cuda"
    rank_table = torch.tensor(RANK_BONUSES, dtype=torch.float32, device=dev)

    courses_meta = [(cid, CourseData(cdir, device=dev), rob_t) for cid, cdir, rob_t in TRAIN_COURSES]
    courses_only = [c for _, c, _ in courses_meta]
    original_c0 = CourseData(ORIGINAL_COURSE[1], device=dev)

    # 1. Clean Net2WiderNet warm-start (256->512) + Phase-Invariant Surgery
    src_ckpt = torch.load(str(ROOT / "checkpoints/best_pre_wsp.pt"), map_location=dev, weights_only=False)
    src_256 = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=256).to(dev)
    src_256.load_state_dict(src_ckpt["model_state_dict"])
    policy = widen_policy_exact(src_256, new_hidden=512)
    enforce_phase_invariance(policy)

    print("\n=== Step 0: Phase-Free Widened Backbone Across All 5 New Courses (60 Hz) ===", flush=True)
    best_t, best_w, _, _ = eval_all_5(policy, courses_meta, n_seeds=8)
    best_sd = copy.deepcopy(policy.state_dict())

    Bc = 1024  # 5 courses x 1,024 = 5,120 parallel envs!
    rollout_steps = 128
    gamma = 0.9990
    gae_lambda = 0.95
    optimizer = torch.optim.Adam(policy.parameters(), lr=2.5e-4, eps=1e-5)

    # 2. Stage 5A: Simultaneous 5-Course All-Tide & 15-Cut Geometric Discovery (4 warmup + 120 updates = 78.6M steps)
    print("\n=== Stage 5A: 5-Course Simultaneous Cut & Corner Mastery PPO (120 updates, 5,120 envs) ===", flush=True)
    policy.log_std.data[0] = math.log(0.36)
    policy.log_std.data[1] = math.log(0.30)
    sims_solo = []
    ep_steps_solo = []
    for crs in courses_only:
        s = LagoonCudaSim(crs, num_envs=Bc, num_boats=1, frame_skip=2, device=dev)
        s.no_finish = True
        s.reset(boat_types=torch.randint(0, 3, (Bc,), device=dev), random_spawn=True, random_tide=True, cut_spawn_prob=0.55)
        sims_solo.append(s)
        ep_steps_solo.append(torch.zeros(Bc, dtype=torch.long, device=dev))

    for wu in range(4):
        batch = collect_5course_and_gae(
            sims_solo, policy, ep_steps_solo, rollout_steps=rollout_steps, max_ep_steps=1800,
            is_solo=True, stage=1, rank_table=rank_table, gamma=gamma, gae_lambda=gae_lambda,
            wet_cut_bonus=2.2, random_spawn=True, random_tide=True, cut_spawn_prob=0.55, update_rms=False,
        )
        st_u = ppo_update_phase_free(policy, optimizer, *batch, critic_only=True)
        print(f"  [Warmup {wu+1}/4] v_loss={st_u['v_loss']:.4f}", flush=True)

    for upd in range(1, 121):
        frac = upd / 120.0
        # Strong universal cut-discovery signal for first 55%, then smooth anneal to 0.0 by 90%
        if frac < 0.55:
            wet_b = 2.2
        elif frac < 0.90:
            wet_b = 2.2 * (1.0 - (frac - 0.55) / 0.35)
        else:
            wet_b = 0.0
        lr = 3.0e-4 * (1.0 - 0.50 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        batch = collect_5course_and_gae(
            sims_solo, policy, ep_steps_solo, rollout_steps=rollout_steps, max_ep_steps=1800,
            is_solo=True, stage=1, rank_table=rank_table, gamma=gamma, gae_lambda=gae_lambda,
            wet_cut_bonus=wet_b, random_spawn=True, random_tide=True, cut_spawn_prob=0.55, update_rms=(upd <= 25),
        )
        st_u = ppo_update_phase_free(policy, optimizer, *batch, ent_coef=0.0055 * (1.0 - 0.5 * frac))
        if upd % 20 == 0 or upd == 120:
            print(f"  [5A upd={upd:3d}/120 ({time.time()-t0:5.1f}s) wet_b={wet_b:.2f} kl={st_u['kl']:.4f}]", flush=True)
            mt, mw, mr, _ = eval_all_5(policy, courses_meta, n_seeds=8)
            if mw >= 99.0 and mr < 0.05 and mt < best_t:
                best_t = mt
                best_sd = copy.deepcopy(policy.state_dict())

    # 3. Stage 5B: Simultaneous 5-Course Full 3-Lap 6-Boat Pack Racing (3 warmup + 130 updates = 85.2M steps)
    print("\n=== Stage 5B: 5-Course Full 3-Lap 6-Boat Fierce Pack PPO (130 updates, 5,120 envs) ===", flush=True)
    sims_pack = []
    ep_steps_pack = []
    for crs in courses_only:
        s = LagoonCudaSim(crs, num_envs=Bc, num_boats=6, frame_skip=2, device=dev)
        u0 = torch.rand((Bc,), device=dev)
        pa0 = torch.where(u0 < 0.65, 2, torch.where(u0 < 0.90, 1, 0)).long()
        s.reset(boat_types=torch.randint(0, 3, (Bc,), device=dev), paces=pa0, skill_jitter=0.03)
        sims_pack.append(s)
        ep_steps_pack.append(torch.zeros(Bc, dtype=torch.long, device=dev))

    policy.log_std.data[0] = math.log(0.24)
    policy.log_std.data[1] = math.log(0.20)

    for wu in range(3):
        batch = collect_5course_and_gae(
            sims_pack, policy, ep_steps_pack, rollout_steps=rollout_steps, max_ep_steps=6600,
            is_solo=False, stage=3, rank_table=rank_table, gamma=gamma, gae_lambda=gae_lambda,
            wet_cut_bonus=0.0, random_spawn=False, random_tide=False, cut_spawn_prob=0.0, update_rms=False,
        )
        ppo_update_phase_free(policy, optimizer, *batch, critic_only=True)

    for upd in range(1, 131):
        frac = upd / 130.0
        lr = 1.8e-4 * (1.0 - 0.85 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        batch = collect_5course_and_gae(
            sims_pack, policy, ep_steps_pack, rollout_steps=rollout_steps, max_ep_steps=6600,
            is_solo=False, stage=3, rank_table=rank_table, gamma=gamma, gae_lambda=gae_lambda,
            wet_cut_bonus=0.0, random_spawn=False, random_tide=False, cut_spawn_prob=0.0, update_rms=False,
        )
        st_u = ppo_update_phase_free(policy, optimizer, *batch, ent_coef=0.0018)
        if upd % 26 == 0 or upd == 130:
            print(f"  [5B upd={upd:3d}/130 ({time.time()-t0:5.1f}s) lr={lr:.1e} kl={st_u['kl']:.4f}]", flush=True)
            mt, mw, mr, _ = eval_all_5(policy, courses_meta, n_seeds=8)
            if mw >= 99.0 and mr < 0.05 and mt < best_t:
                best_t = mt
                best_sd = copy.deepcopy(policy.state_dict())

    policy.load_state_dict(best_sd)
    enforce_phase_invariance(policy)
    torch.save({
        "model_state_dict": policy.state_dict(),
        "obs_dim": OBS_DIM, "priv_dim": PRIV_DIM, "hidden": 512, "frame_skip": 2,
        "stage": "general_5course_ppo", "phase_free": True,
    }, OUT_DIR / "general_5course_ppo.pt")
    print(f"\n=== Stage 5B Complete! Best 5-Course PPO Mean = {best_t:.2f}s ({(time.time()-t0)/60:.1f} min) ===", flush=True)

    # 4. Stage 5C: Multi-Course Phase-Free Foldable Rank-4 PCA-LoRA + 20-Register WSP Sep-CMA-ES Polish!
    print("\n=== Stage 5C: Multi-Course Foldable PCA-LoRA + 20-Register WSP Polish (P=128 x 5 courses x 3 hulls = 1,920 races/gen!) ===", flush=True)
    sub = PhaseFreeLoRAWSPSubspace(policy, courses_only, frame_skip=2, device=dev)
    # Parity gate
    u_test = torch.randn(sub.dim, device=dev) * 0.25
    pol_mat = sub.materialize_policy(u_test)
    x_chk = torch.randn((3, OBS_DIM), device=dev)
    st_b, th_b, bo_b = sub.forward_batched_multi(x_chk, sub.unpack_batched(u_test.unsqueeze(0)), repeat_k=3)
    st_m, th_m, bo_m, *_ = pol_mat.get_action_and_value(x_chk, deterministic=True)
    assert (st_b - st_m).abs().max().item() < 1e-5 and (bo_b == bo_m).all(), "Multi-course WSP parity mismatch!"
    print(f"  Multi-Course Subspace dim={sub.dim} | Folding parity < 1e-5 OK!", flush=True)

    cma = SepCMAES(sub.dim, pop_size=128, sigma0=0.40, device=dev)
    best_u = torch.zeros(sub.dim, device=dev)
    best_solo = 999.0
    for gen in range(1, 36):
        u_pop, z_pop = cma.ask(best_u)
        fit, info = eval_pop_all5_3hulls(sub, courses_only, u_pop, num_boats=1, frame_skip=2, seed=700 + gen, max_sec=90.0)
        cma.tell(u_pop, z_pop, fit)
        if fit.min().item() < best_solo:
            best_solo = fit.min().item()
            best_u = u_pop[int(torch.argmin(fit).item())].clone()
        if gen % 5 == 0 or gen == 1:
            print(f"  [5C Solo Gen {gen:2d}/35] 5-crs best={info['best_t']:.2f}s mean={info['mean_t']:.2f}s grd={info['best_grd']:.2f}s L1={info['best_l1']:.0f}% L2={info['best_l2']:.0f}% ({time.time()-t0:.1f}s)", flush=True)

    cma.mean.copy_(best_u)
    cma.sigma = 0.22
    best_pack = 999.0
    for gen in range(1, 26):
        u_pop, z_pop = cma.ask(best_u)
        fit, info = eval_pop_all5_3hulls(sub, courses_only, u_pop, num_boats=6, frame_skip=2, seed=900 + gen, max_sec=92.0)
        cma.tell(u_pop, z_pop, fit)
        if fit.min().item() < best_pack:
            best_pack = fit.min().item()
            best_u = u_pop[int(torch.argmin(fit).item())].clone()
        if gen % 5 == 0 or gen == 1:
            print(f"  [5C Pack Gen {gen:2d}/25] 5-crs best={info['best_t']:.2f}s mean={info['mean_t']:.2f}s grd={info['best_grd']:.2f}s L1={info['best_l1']:.0f}% L2={info['best_l2']:.0f}% ({time.time()-t0:.1f}s)", flush=True)

    pol_wsp = sub.materialize_policy(best_u)
    print("\n=== Final 216-Race Promotion Gate Across All 5 New Courses (PPO vs Folded WSP General) ===", flush=True)
    mt_ppo, mw_ppo, mr_ppo, per_ppo = eval_all_5(policy, courses_meta, n_seeds=24)
    mt_wsp, mw_wsp, mr_wsp, per_wsp = eval_all_5(pol_wsp, courses_meta, n_seeds=24)

    use_wsp = (mw_wsp >= 99.0 and mr_wsp <= 0.05 and mt_wsp < mt_ppo)
    final_pol = pol_wsp if use_wsp else policy
    final_per = per_wsp if use_wsp else per_ppo
    final_tag = "general_5course_wsp_best" if use_wsp else "general_5course_ppo_best"

    # The original course: not trained on in stage 5, but the starting network was trained there
    print("\n=== Check on the original course (`c0_classic`) ===", flush=True)
    s_c0 = evaluate_policy(final_pol, original_c0, n_seeds=24, frame_skip=2, max_sec=120.0, verbose=True)
    final_per["c0_classic"] = {k: v for k, v in s_c0.items() if k != "breakdown"}
    final_per["c0_classic"]["robot_time"] = ORIGINAL_COURSE[2]
    final_per["c0_classic"]["skip_time"] = s_c0["breakdown"][("Skipjack", "Fierce")]["race_time"]
    final_per["c0_classic"]["marl_time"] = s_c0["breakdown"][("Marlin", "Fierce")]["race_time"]
    final_per["c0_classic"]["barr_time"] = s_c0["breakdown"][("Barracuda", "Fierce")]["race_time"]

    # Verify exact zero phase sensitivity via Jacobian check!
    assert final_pol.actor_fc1.weight[:, 22:24].abs().max().item() == 0.0, "Phase weights not zero!"

    torch.save({
        "model_state_dict": final_pol.state_dict(),
        "obs_dim": OBS_DIM, "priv_dim": PRIV_DIM, "hidden": 512, "frame_skip": 2,
        "stage": final_tag, "phase_free": True,
        "metrics": final_per,
    }, OUT_DIR / "general_5course_best.pt")

    (OUT_DIR / "general_5course_report.json").write_text(json.dumps(final_per, indent=2))
    print(f"\nDONE Part (5) [{final_tag}] in {(time.time()-t0)/60:.1f} min! Saved general_5course_best.pt", flush=True)


if __name__ == "__main__":
    main()
