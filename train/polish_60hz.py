"""
Stage 5 Pure-Speed Drift-Carving, Apex & Cut-0 Unlock Polish for 60 Hz (512x2) PPO.

Fixes all bottlenecks diagnosed after Stages 1-4 (80.18s / 25.82s lap, already taking Cut 1+2 on L1 & L2):
  1. Physics-exact buoy penalty (-0.004 instead of -0.055, which was 16x real physics cost and suppressed drift-snaking).
  2. 2.1x louder pure-time gradient (-0.025 * dt_scale = -0.50/s) + full-lap horizon gamma=0.9994 (28s at 60 Hz).
  3. 3.8x more Adam updates (B=2048, T=128, 16 minibatches x 4 epochs = 64 Adam steps/upd x 1,400 updates = 89,600 steps!)
     with lr=2e-4 -> 1.5e-5 and ent_coef=0.0008 -> 0.00005 so steering/throttle std tighten cleanly.
  4. Phase 5A (first 300 updates): 25% solo Cut-0 entrance drills (High & Mid tide) to expose the right-hand Cut 0
     alongside 75% live 6-boat Fierce races.
  5. Phase 5B (next 1,100 updates): 100% pure 3-lap Fierce (50%) + League Self-Play (50%) with ZERO shaping bonus!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import torch
import torch.nn as nn

sys.path.insert(0, str(ROOT / "env"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from sim_torch import CourseData, OBS_DIM, PRIV_DIM, wrap_angle
from sim_cuda import LagoonCudaSim
from networks import LagoonActorCritic
from benchmark import evaluate_policy, print_full_table
from train_60hz import ppo_update, save_ckpt, RANK_BONUSES


def compute_pure_speed_reward(
    ev: dict[str, torch.Tensor],
    ranks: torch.Tensor,
    slot_slice,
    *,
    is_solo: bool,
    rank_table: torch.Tensor,
    frame_skip: int = 2,
    wet_cut_bonus: float = 0.0,
) -> torch.Tensor:
    dt_scale = float(frame_skip) / 6.0  # 1/3 at 60 Hz
    dp = ev["delta_prog"][:, slot_slice]
    resc = ev["rescued"][:, slot_slice]
    grd = ev["grounded"][:, slot_slice]
    g_imp = ev["ground_impact"][:, slot_slice]
    buoy = ev["buoy_hits"][:, slot_slice]
    bcol = ev["boat_col_impact"][:, slot_slice]
    lap_d = ev["lap_done"][:, slot_slice]
    j_fin = ev["just_finished"][:, slot_slice]
    wet_c = ev["wet_cut_crossed"][:, slot_slice]
    rk = ranks[:, slot_slice].long()

    dp_clean = torch.where(resc > 0.5, torch.zeros_like(dp), torch.clamp(dp, -500.0, 1900.0))

    rew = (
        0.001 * dp_clean                                      # +14/lap, +42/race
        - 0.025 * dt_scale                                    # -0.50/s pure time minimization!
        - 2.0 * resc                                          # hard anti-rescue
        - 0.045 * dt_scale * grd                              # beach / dry-sand grounding
        - 0.0002 * torch.clamp(g_imp - 50.0, min=0.0)         # hard grounding crash
        - 0.004 * buoy                                        # physics-matched buoy cost (~0.008s)
        - 0.0002 * torch.clamp(bcol - 80.0, min=0.0)          # hard boat-boat collision
        + 1.0 * lap_d                                         # lap anchor
        + wet_cut_bonus * wet_c                               # Phase 5A solo cut-0 drills only
    )
    if not is_solo:
        fin_bonus = rank_table[torch.clamp(rk - 1, 0, 5)]
        rew = rew + torch.where(j_fin, fin_bonus, torch.zeros_like(rew))
    return rew


@torch.no_grad()
def reset_cut0_drill(sim: LagoonCudaSim, env_ids: torch.Tensor, course: CourseData):
    """Spawn solo boats 8..22 indices upstream of Cut 0 across High/Mid tide to unlock the right-hand shortcut."""
    M = env_ids.numel()
    if M == 0:
        return
    dev = course.device
    sim.reset(
        env_ids,
        boat_types=torch.randint(0, 3, (M,), device=dev),
        paces=torch.full((M,), 2, dtype=torch.long, device=dev),
        random_spawn=False,
        random_tide=False,
    )
    # 50% High tide (0.34, Lap 1), 50% Mid tide (0.17, Lap 2)
    is_mid = torch.rand((M,), device=dev) < 0.50
    t_val = torch.where(is_mid, torch.full((M,), 0.17, device=dev), torch.full((M,), 0.34, device=dev))
    sim.tide[env_ids] = t_val
    sim.target_tide_override[env_ids] = t_val
    init_lap = torch.where(is_mid, 1, 0).to(torch.int32).unsqueeze(1)
    sim.lap[env_ids] = init_lap

    # Spawn 6..20 indices before Cut 0 (from=140)
    lead_in = 6.0 + torch.rand((M, 1), device=dev) * 14.0
    s_cut = torch.remainder(float(course.cut_from[0].item()) - lead_in, float(course.N)) * course.DS
    idx = torch.remainder(torch.floor(s_cut / course.DS).long(), course.N)
    o_rand = (torch.rand((M, 1), device=dev) * 2.0 - 1.0) * 0.50 * course.Tw[idx]
    sim._place_masked(env_ids, s_cut, o_rand)

    # 45% pre-angled slightly right toward Cut 0 entry
    base_a = wrap_angle(sim.a[env_ids] + (torch.rand((M, 1), device=dev) * 2.0 - 1.0) * 0.25)
    aim = torch.rand((M, 1), device=dev) < 0.45
    ex = course.cut_entry_x[0] - sim.x[env_ids]
    ey = course.cut_entry_y[0] - sim.y[env_ids]
    da = wrap_angle(torch.atan2(ey, ex) - base_a)
    sim.a[env_ids] = torch.where(aim, wrap_angle(base_a + torch.clamp(da, -0.75, 0.75)), base_a)

    spd = 360.0 + torch.rand((M, 1), device=dev) * 160.0
    sim.vx[env_ids] = torch.cos(sim.a[env_ids]) * spd
    sim.vy[env_ids] = torch.sin(sim.a[env_ids]) * spd
    sim.prog[env_ids] = s_cut + init_lap.float() * course.LEN
    sim.fuel[env_ids] = 0.45 + torch.rand((M, 1), device=dev) * 0.55
    sim.dep[env_ids] = sim.tide[env_ids].unsqueeze(1) - course.h_at(sim.x[env_ids], sim.y[env_ids])


def run_phase5a_cut0_and_speed(
    policy: LagoonActorCritic,
    course: CourseData,
    *,
    frame_skip: int,
    updates: int,
    rollout_steps: int,
    gamma: float,
    gae_lambda: float,
    ckpt_dir: Path,
    global_steps: int,
    best_score: list[float],
) -> int:
    device = course.device
    B_drill = 512
    B_race = 1536
    L_tot = B_drill + B_race  # 2048 -> 262,144 transitions/update
    T = rollout_steps
    hz = int(round(120 / frame_skip))
    max_drill_steps = 9 * hz   # 9s per Cut-0 drill
    max_race_steps = 115 * hz
    rank_table = torch.tensor(RANK_BONUSES, dtype=torch.float32, device=device)

    sim_drill = LagoonCudaSim(course, num_envs=B_drill, num_boats=1, frame_skip=frame_skip, device=device)
    sim_drill.no_finish = True
    reset_cut0_drill(sim_drill, torch.arange(B_drill, device=device), course)

    sim_race = LagoonCudaSim(course, num_envs=B_race, num_boats=6, frame_skip=frame_skip, device=device)
    sim_race.reset(
        boat_types=torch.randint(0, 3, (B_race,), device=device),
        paces=torch.full((B_race,), 2, dtype=torch.long, device=device),
        skill_jitter=0.02,
    )

    ep_d = torch.zeros(B_drill, dtype=torch.long, device=device)
    ep_r = torch.zeros(B_race, dtype=torch.long, device=device)
    recent_fin: list[float] = []
    recent_cuts: list[tuple[float, float, float]] = []

    optimizer = torch.optim.Adam(policy.parameters(), lr=2.0e-4, eps=1e-5)

    buf_obs = torch.zeros((T, L_tot, OBS_DIM), dtype=torch.float32, device=device)
    buf_priv = torch.zeros((T, L_tot, PRIV_DIM), dtype=torch.float32, device=device)
    buf_z = torch.zeros((T, L_tot, 2), dtype=torch.float32, device=device)
    buf_bo = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_mask = torch.ones((T, L_tot), dtype=torch.float32, device=device)

    obs_d, priv_d = [x[:, 0, :].clone() for x in sim_drill.get_obs(slots=[0])]
    obs_r, priv_r = [x[:, 0, :].clone() for x in sim_race.get_obs(slots=[4])]

    print(f"\n{'='*96}\nPHASE 5A: PURE-SPEED + CUT-0 UNLOCK | B_drill={B_drill} B_race={B_race} T={T} upd={updates} gamma={gamma}\n{'='*96}", flush=True)

    for upd in range(1, updates + 1):
        frac = (upd - 1) / max(1, updates - 1)
        lr_now = 1.2e-4 + 0.5 * (2.0e-4 - 1.2e-4) * (1.0 + math.cos(math.pi * frac))
        ent_now = 0.0008 + (0.0003 - 0.0008) * frac
        bonus_now = 0.45 * max(0.0, 1.0 - frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        t_u = time.perf_counter()
        policy.eval()
        with torch.no_grad():
            for t in range(T):
                obs_cat = torch.cat([obs_d, obs_r], dim=0)
                priv_cat = torch.cat([priv_d, priv_r], dim=0)
                st, th, bo, raw_z, bo_act, logp, _, val = policy.get_action_and_value(obs_cat, priv_cat)

                buf_obs[t] = obs_cat
                buf_priv[t] = priv_cat
                buf_z[t] = raw_z
                buf_bo[t] = bo_act
                buf_logp[t] = logp
                buf_val[t] = val

                ev_d = sim_drill.step(st[:B_drill], th[:B_drill], bo[:B_drill], control_all=False)
                ep_d += 1
                rew_d = compute_pure_speed_reward(
                    ev_d, sim_drill.rank, 0, is_solo=True, rank_table=rank_table,
                    frame_skip=frame_skip, wet_cut_bonus=bonus_now,
                )
                done_d = ep_d >= max_drill_steps

                ev_r = sim_race.step(st[B_drill:], th[B_drill:], bo[B_drill:], control_all=False)
                ep_r += 1
                rew_r = compute_pure_speed_reward(
                    ev_r, sim_race.rank, 4, is_solo=False, rank_table=rank_table,
                    frame_skip=frame_skip, wet_cut_bonus=0.0,
                )
                fin_r = ev_r["just_finished"][:, 4]
                to_r = ep_r >= max_race_steps
                done_r = fin_r | to_r
                rew_r = rew_r - 4.0 * (to_r & (~fin_r)).float()

                n_obs_d, n_priv_d = [x[:, 0, :].clone() for x in sim_drill.get_obs(slots=[0])]
                n_obs_r, n_priv_r = [x[:, 0, :].clone() for x in sim_race.get_obs(slots=[4])]

                if done_d.any():
                    boot_v = policy.get_value(n_obs_d[done_d], n_priv_d[done_d])
                    rew_d[done_d] = rew_d[done_d] + gamma * boot_v
                    d_ids = torch.nonzero(done_d, as_tuple=False).squeeze(-1)
                    ep_d[d_ids] = 0
                    reset_cut0_drill(sim_drill, d_ids, course)
                    n_obs_d, n_priv_d = [x[:, 0, :].clone() for x in sim_drill.get_obs(slots=[0])]

                if done_r.any():
                    r_ids = torch.nonzero(done_r, as_tuple=False).squeeze(-1)
                    f_ids = r_ids[fin_r[r_ids]]
                    if f_ids.numel() > 0:
                        recent_fin.extend(sim_race.fin[f_ids, 4].cpu().tolist())
                    cf = sim_race.in_cut_flags[r_ids, 4].float().mean(dim=-1).cpu()
                    for row in cf.tolist():
                        recent_cuts.append((row[0], row[1], row[2]))
                    if len(recent_fin) > 512: recent_fin = recent_fin[-512:]
                    if len(recent_cuts) > 512: recent_cuts = recent_cuts[-512:]
                    ep_r[r_ids] = 0
                    sim_race.reset(
                        r_ids,
                        boat_types=torch.randint(0, 3, (r_ids.numel(),), device=device),
                        paces=torch.full((r_ids.numel(),), 2, dtype=torch.long, device=device),
                        skill_jitter=0.02,
                    )
                    n_obs_r, n_priv_r = [x[:, 0, :].clone() for x in sim_race.get_obs(slots=[4])]

                buf_rew[t] = torch.cat([rew_d, rew_r], dim=0)
                buf_done[t] = torch.cat([done_d.float(), done_r.float()], dim=0)
                obs_d, priv_d, obs_r, priv_r = n_obs_d, n_priv_d, n_obs_r, n_priv_r

            last_val = policy.get_value(torch.cat([obs_d, obs_r], dim=0), torch.cat([priv_d, priv_r], dim=0))
            adv = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
            last_gae = torch.zeros(L_tot, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nonterm = 1.0 - buf_done[t]
                nv = last_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nv * nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        # Critic warmup for first 3 updates (reward scale changed from -0.24/s to -0.50/s)
        stats = ppo_update(
            policy, optimizer,
            buf_obs.reshape(-1, OBS_DIM), buf_priv.reshape(-1, PRIV_DIM),
            buf_z.reshape(-1, 2), buf_bo.reshape(-1), buf_logp.reshape(-1),
            adv.reshape(-1), ret.reshape(-1), buf_val.reshape(-1), buf_mask.reshape(-1),
            epochs=4, num_minibatches=16, ent_coef=ent_now, critic_only=(upd <= 3),
        )
        global_steps += T * L_tot
        sps = (T * L_tot) / max(1e-6, time.perf_counter() - t_u)

        if upd % 25 == 0 or upd == 1 or upd == updates:
            mf = sum(recent_fin[-128:]) / max(1, len(recent_fin[-128:])) if recent_fin else 999.0
            cstr = ""
            if recent_cuts:
                rc = recent_cuts[-256:]
                cstr = f" cut={100*sum(x[0] for x in rc)/len(rc):2.0f}/{100*sum(x[1] for x in rc)/len(rc):2.0f}/{100*sum(x[2] for x in rc)/len(rc):2.0f}%"
            s0 = math.exp(float(torch.clamp(policy.log_std[0], -2.5, 0.2).item()))
            s1 = math.exp(float(torch.clamp(policy.log_std[1], -2.5, 0.2).item()))
            print(
                f"5A upd {upd:4d}/{updates} | steps={global_steps/1e6:6.1f}M | sps={sps:9,.0f} | "
                f"fin={mf:6.2f}s{cstr} | vl={stats['v_loss']:.4f} ent={stats['ent']:.2f} kl={stats['kl']:.4f} std=({s0:.2f},{s1:.2f})",
                flush=True,
            )

        if upd % 100 == 0 or upd == updates:
            ev_sum = evaluate_policy(policy, course, n_seeds=16, frame_skip=frame_skip, verbose=True)
            score = ev_sum["fierce_win_rate"] * 2.0 - ev_sum["fierce_race_time"]
            if score > best_score[0]:
                best_score[0] = score
                save_ckpt(ckpt_dir / "best.pt", policy, "5A_Speed_Cut0", global_steps, frame_skip, ev_sum)
                print(f"  >>> New BEST 60Hz ckpt! score={score:.2f} (Win={ev_sum['fierce_win_rate']:.1f}%, Time={ev_sum['fierce_race_time']:.2f}s, BestLap={ev_sum['fierce_best_lap']:.2f}s)", flush=True)

    return global_steps


def run_phase5b_pure_league_polish(
    policy: LagoonActorCritic,
    course: CourseData,
    *,
    frame_skip: int,
    updates: int,
    rollout_steps: int,
    gamma: float,
    gae_lambda: float,
    ckpt_dir: Path,
    global_steps: int,
    best_score: list[float],
) -> int:
    device = course.device
    B_r = 1024
    B_s = 384  # 3 learner slots per self-play race -> 1,152 learners -> L_tot = 2,176
    L_tot = B_r + 3 * B_s
    T = rollout_steps
    hz = int(round(120 / frame_skip))
    max_ep_steps = 115 * hz
    rank_table = torch.tensor(RANK_BONUSES, dtype=torch.float32, device=device)

    sim_rob = LagoonCudaSim(course, num_envs=B_r, num_boats=6, frame_skip=frame_skip, device=device)
    sim_rob.reset(
        boat_types=torch.randint(0, 3, (B_r,), device=device),
        paces=torch.full((B_r,), 2, dtype=torch.long, device=device),
        skill_jitter=0.02,
    )
    sim_sp = LagoonCudaSim(course, num_envs=B_s, num_boats=6, frame_skip=frame_skip, device=device)
    sim_sp.reset(boat_types=torch.randint(0, 3, (B_s,), device=device), all_rl_fair=True)

    league_pool: list[LagoonActorCritic] = [copy.deepcopy(policy).eval()]
    for p in league_pool[0].parameters():
        p.requires_grad_(False)
    opp_policy = league_pool[0]

    learner_slots = torch.tensor([0, 2, 4], dtype=torch.long, device=device)
    opp_slots = torch.tensor([1, 3, 5], dtype=torch.long, device=device)

    ep_r = torch.zeros(B_r, dtype=torch.long, device=device)
    ep_s = torch.zeros(B_s, dtype=torch.long, device=device)
    sp_alive = torch.ones((B_s, 3), dtype=torch.bool, device=device)
    recent_fin: list[float] = []
    recent_cuts: list[tuple[float, float, float]] = []

    optimizer = torch.optim.Adam(policy.parameters(), lr=1.5e-4, eps=1e-5)

    buf_obs = torch.zeros((T, L_tot, OBS_DIM), dtype=torch.float32, device=device)
    buf_priv = torch.zeros((T, L_tot, PRIV_DIM), dtype=torch.float32, device=device)
    buf_z = torch.zeros((T, L_tot, 2), dtype=torch.float32, device=device)
    buf_bo = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_mask = torch.ones((T, L_tot), dtype=torch.float32, device=device)

    obs_r, priv_r = [x[:, 0, :].clone() for x in sim_rob.get_obs(slots=[4])]
    obs_s_all, priv_s_all = [x.clone() for x in sim_sp.get_obs(slots=None)]

    print(f"\n{'='*96}\nPHASE 5B: PURE-SPEED 60Hz LEAGUE POLISH | B_r={B_r} B_s={B_s} (L={L_tot}) T={T} upd={updates} gamma={gamma}\n{'='*96}", flush=True)

    for upd in range(1, updates + 1):
        frac = (upd - 1) / max(1, updates - 1)
        lr_now = 1.0e-5 + 0.5 * (1.5e-4 - 1.0e-5) * (1.0 + math.cos(math.pi * frac))
        ent_now = 0.0005 + (0.00003 - 0.0005) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        if upd % 40 == 0:
            snap = copy.deepcopy(policy).eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            league_pool.append(snap)
            if len(league_pool) > 8:
                league_pool.pop(0)
        opp_policy = policy if (torch.rand(1).item() < 0.65) else league_pool[int(torch.randint(0, len(league_pool), (1,)).item())]

        t_u = time.perf_counter()
        policy.eval()
        with torch.no_grad():
            for t in range(T):
                obs_sp_l = obs_s_all[:, learner_slots, :].reshape(3 * B_s, OBS_DIM)
                priv_sp_l = priv_s_all[:, learner_slots, :].reshape(3 * B_s, PRIV_DIM)
                obs_cat = torch.cat([obs_r, obs_sp_l], dim=0)
                priv_cat = torch.cat([priv_r, priv_sp_l], dim=0)

                st_l, th_l, bo_l, raw_z, bo_act, logp, _, val = policy.get_action_and_value(obs_cat, priv_cat)

                obs_sp_o = obs_s_all[:, opp_slots, :].reshape(3 * B_s, OBS_DIM)
                st_o, th_o, bo_o, *_ = opp_policy.get_action_and_value(obs_sp_o, deterministic=(opp_policy is not policy))

                buf_obs[t] = obs_cat
                buf_priv[t] = priv_cat
                buf_z[t] = raw_z
                buf_bo[t] = bo_act
                buf_logp[t] = logp
                buf_val[t] = val
                buf_mask[t, :B_r] = 1.0
                buf_mask[t, B_r:] = sp_alive.reshape(3 * B_s).float()

                ev_r = sim_rob.step(st_l[:B_r], th_l[:B_r], bo_l[:B_r], control_all=False)
                ep_r += 1
                rew_r = compute_pure_speed_reward(
                    ev_r, sim_rob.rank, 4, is_solo=False, rank_table=rank_table, frame_skip=frame_skip,
                )
                fin_r = ev_r["just_finished"][:, 4]
                to_r = ep_r >= max_ep_steps
                done_r = fin_r | to_r
                rew_r = rew_r - 4.0 * (to_r & (~fin_r)).float()

                st_6 = torch.empty((B_s, 6), dtype=torch.float32, device=device)
                th_6 = torch.empty((B_s, 6), dtype=torch.float32, device=device)
                bo_6 = torch.empty((B_s, 6), dtype=torch.bool, device=device)
                st_6[:, learner_slots] = st_l[B_r:].reshape(B_s, 3)
                th_6[:, learner_slots] = th_l[B_r:].reshape(B_s, 3)
                bo_6[:, learner_slots] = bo_l[B_r:].reshape(B_s, 3)
                st_6[:, opp_slots] = st_o.reshape(B_s, 3)
                th_6[:, opp_slots] = th_o.reshape(B_s, 3)
                bo_6[:, opp_slots] = bo_o.reshape(B_s, 3)

                ev_s = sim_sp.step(st_6, th_6, bo_6, control_all=True)
                ep_s += 1
                rew_sp = compute_pure_speed_reward(
                    ev_s, sim_sp.rank, learner_slots, is_solo=False, rank_table=rank_table, frame_skip=frame_skip,
                )
                fin_sp = ev_s["just_finished"][:, learner_slots]
                to_s = (ep_s >= max_ep_steps).unsqueeze(1).expand(B_s, 3)
                done_sp = (fin_sp | to_s) & sp_alive
                rew_sp = torch.where(sp_alive, rew_sp - 4.0 * (to_s & sp_alive & (~fin_sp)).float(), torch.zeros_like(rew_sp))
                sp_alive = sp_alive & (~done_sp)

                buf_rew[t] = torch.cat([rew_r, rew_sp.reshape(3 * B_s)], dim=0)
                buf_done[t] = torch.cat([done_r.float(), done_sp.reshape(3 * B_s).float()], dim=0)

                if done_r.any():
                    d_ids = torch.nonzero(done_r, as_tuple=False).squeeze(-1)
                    f_ids = d_ids[fin_r[d_ids]]
                    if f_ids.numel() > 0:
                        recent_fin.extend(sim_rob.fin[f_ids, 4].cpu().tolist())
                    cf = sim_rob.in_cut_flags[d_ids, 4].float().mean(dim=-1).cpu()
                    for row in cf.tolist():
                        recent_cuts.append((row[0], row[1], row[2]))
                    if len(recent_fin) > 512: recent_fin = recent_fin[-512:]
                    if len(recent_cuts) > 512: recent_cuts = recent_cuts[-512:]
                    ep_r[d_ids] = 0
                    sim_rob.reset(
                        d_ids,
                        boat_types=torch.randint(0, 3, (d_ids.numel(),), device=device),
                        paces=torch.full((d_ids.numel(),), 2, dtype=torch.long, device=device),
                        skill_jitter=0.02,
                    )

                sp_done_env = (~sp_alive).all(dim=1)
                if sp_done_env.any():
                    s_ids = torch.nonzero(sp_done_env, as_tuple=False).squeeze(-1)
                    ep_s[s_ids] = 0
                    sp_alive[s_ids] = True
                    sim_sp.reset(s_ids, boat_types=torch.randint(0, 3, (s_ids.numel(),), device=device), all_rl_fair=True)

                obs_r, priv_r = [x[:, 0, :].clone() for x in sim_rob.get_obs(slots=[4])]
                obs_s_all, priv_s_all = [x.clone() for x in sim_sp.get_obs(slots=None)]

            obs_sp_l = obs_s_all[:, learner_slots, :].reshape(3 * B_s, OBS_DIM)
            priv_sp_l = priv_s_all[:, learner_slots, :].reshape(3 * B_s, PRIV_DIM)
            last_val = policy.get_value(torch.cat([obs_r, obs_sp_l], dim=0), torch.cat([priv_r, priv_sp_l], dim=0))

            adv = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
            last_gae = torch.zeros(L_tot, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nonterm = 1.0 - buf_done[t]
                nv = last_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nv * nonterm - buf_val[t]
                last_gae = (delta + gamma * gae_lambda * nonterm * last_gae) * buf_mask[t]
                adv[t] = last_gae
            ret = adv + buf_val

        stats = ppo_update(
            policy, optimizer,
            buf_obs.reshape(-1, OBS_DIM), buf_priv.reshape(-1, PRIV_DIM),
            buf_z.reshape(-1, 2), buf_bo.reshape(-1), buf_logp.reshape(-1),
            adv.reshape(-1), ret.reshape(-1), buf_val.reshape(-1), buf_mask.reshape(-1),
            epochs=4, num_minibatches=16, ent_coef=ent_now,
        )
        global_steps += T * L_tot
        sps = (T * L_tot) / max(1e-6, time.perf_counter() - t_u)

        if upd % 30 == 0 or upd == 1 or upd == updates:
            mf = sum(recent_fin[-128:]) / max(1, len(recent_fin[-128:])) if recent_fin else 999.0
            cstr = ""
            if recent_cuts:
                rc = recent_cuts[-256:]
                cstr = f" cut={100*sum(x[0] for x in rc)/len(rc):2.0f}/{100*sum(x[1] for x in rc)/len(rc):2.0f}/{100*sum(x[2] for x in rc)/len(rc):2.0f}%"
            s0 = math.exp(float(torch.clamp(policy.log_std[0], -2.5, 0.2).item()))
            s1 = math.exp(float(torch.clamp(policy.log_std[1], -2.5, 0.2).item()))
            print(
                f"5B upd {upd:4d}/{updates} | steps={global_steps/1e6:6.1f}M | sps={sps:9,.0f} | "
                f"fin={mf:6.2f}s{cstr} | vl={stats['v_loss']:.4f} ent={stats['ent']:.2f} kl={stats['kl']:.4f} std=({s0:.2f},{s1:.2f})",
                flush=True,
            )

        if upd % 120 == 0 or upd == updates:
            ev_sum = evaluate_policy(policy, course, n_seeds=16, frame_skip=frame_skip, verbose=True)
            score = ev_sum["fierce_win_rate"] * 2.0 - ev_sum["fierce_race_time"]
            if score > best_score[0]:
                best_score[0] = score
                save_ckpt(ckpt_dir / "best.pt", policy, "5B_PureSpeed_60Hz", global_steps, frame_skip, ev_sum)
                print(f"  >>> New BEST 60Hz ckpt! score={score:.2f} (Win={ev_sum['fierce_win_rate']:.1f}%, Time={ev_sum['fierce_race_time']:.2f}s, BestLap={ev_sum['fierce_best_lap']:.2f}s)", flush=True)

    return global_steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=str(ROOT / "checkpoints_60hz/best.pt"))
    parser.add_argument("--ckpt-dir", type=str, default=str(ROOT / "checkpoints_60hz"))
    parser.add_argument("--u5a", type=int, default=300)
    parser.add_argument("--u5b", type=int, default=1100)
    args = parser.parse_args()

    torch.manual_seed(2026)
    torch.cuda.manual_seed(2026)
    device = "cuda"
    course = CourseData(str(ROOT / "data"), device=device)

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    hidden = int(ckpt.get("hidden", 512))
    frame_skip = int(ckpt.get("frame_skip", 2))
    global_steps = int(ckpt.get("total_steps", 0))

    policy = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=hidden).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])

    ckpt_dir = Path(args.ckpt_dir)
    # Back up pre-polish checkpoint
    save_ckpt(ckpt_dir / "pre_polish_s4.pt", policy, ckpt.get("stage", 4), global_steps, frame_skip, ckpt.get("metrics", {}))

    base_ev = evaluate_policy(policy, course, n_seeds=16, frame_skip=frame_skip, verbose=True)
    best_score = [base_ev["fierce_win_rate"] * 2.0 - base_ev["fierce_race_time"]]
    print(f"Starting Stage 5 Polish from best_score={best_score[0]:.2f} (Time={base_ev['fierce_race_time']:.2f}s)", flush=True)

    t0 = time.perf_counter()
    global_steps = run_phase5a_cut0_and_speed(
        policy, course, frame_skip=frame_skip, updates=args.u5a, rollout_steps=128,
        gamma=0.9994, gae_lambda=0.96, ckpt_dir=ckpt_dir, global_steps=global_steps, best_score=best_score,
    )
    global_steps = run_phase5b_pure_league_polish(
        policy, course, frame_skip=frame_skip, updates=args.u5b, rollout_steps=128,
        gamma=0.9994, gae_lambda=0.96, ckpt_dir=ckpt_dir, global_steps=global_steps, best_score=best_score,
    )

    print(f"\nSTAGE 5 60Hz POLISH COMPLETE in {(time.perf_counter()-t0)/60:.1f} min | Total steps: {global_steps:,}")
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    policy.load_state_dict(best_ckpt["model_state_dict"])
    summary = evaluate_policy(policy, course, n_seeds=24, frame_skip=frame_skip, verbose=False)
    print_full_table(summary)


if __name__ == "__main__":
    main()
