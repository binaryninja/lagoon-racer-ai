"""
Ultra-fast 60 Hz (frame_skip=2) 512x2 Actor-Critic PPO Trainer backed by fused sm_120 CUDA sim.

All lessons from earlier runs baked in from Step 0:
  - 60 Hz control rate (frame_skip=2, 16.7ms decisions) for surgical apex/buoy/slip control.
  - Wider 512x2 SiLU actor & asymmetric critic (~330k deployed params).
  - High discount factor calibrated to 60 Hz: gamma=0.9990 (16.7s horizon) -> 0.9992 (20.8s horizon)
    with rollout_steps=128 (2.13s/chunk, B=4096 -> 524,288 transitions/update).
  - Integrated Cut-Entrance Exploration in Stage 1 (40% cut spawns across High/Mid/Low tide +
    annealed wet-cut curiosity bonus -> 0.0) so ALL 3 Lap-1 cuts & Lap-2 boost-skims unlock early!
  - Stronger buoy cleanliness penalty (-0.055) + exact per-second time/grounding scaling.
  - 2-second full 216-race GPU evaluation via LagoonCudaSim.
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

from sim_torch import CourseData, OBS_DIM, PRIV_DIM
from sim_cuda import LagoonCudaSim
from networks import LagoonActorCritic
from benchmark import evaluate_policy, print_full_table

RANK_BONUSES = [6.0, 3.5, 2.0, 1.0, 0.4, 0.0]


def compute_reward_60hz(
    ev: dict[str, torch.Tensor],
    ranks: torch.Tensor,
    slot_slice,
    *,
    is_solo: bool,
    stage: int,
    rank_table: torch.Tensor,
    frame_skip: int = 2,
    wet_cut_bonus: float = 0.0,
) -> torch.Tensor:
    dt_scale = float(frame_skip) / 6.0  # 1/3 at 60 Hz vs 20 Hz so per-second costs stay identical!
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
        - 0.012 * dt_scale                                    # -0.24/s time minimization
        - 1.5 * resc                                          # strong anti-rescue
        - 0.045 * dt_scale * grd                              # beach / dry-sand grounding
        - 0.0002 * torch.clamp(g_imp - 50.0, min=0.0)         # hard grounding crash
        - 0.055 * buoy                                        # sharper buoy avoidance!
        - 0.0002 * torch.clamp(bcol - 80.0, min=0.0)          # hard boat-boat collision
        + 1.0 * lap_d                                         # lap completion anchor
        + wet_cut_bonus * wet_c                               # Stage-1-only annealed cut curiosity
    )

    if stage >= 2:
        if is_solo:
            rew = rew + torch.where(j_fin, torch.full_like(rew, 5.0), torch.zeros_like(rew))
        else:
            fin_bonus = rank_table[torch.clamp(rk - 1, 0, 5)]
            rew = rew + torch.where(j_fin, fin_bonus, torch.zeros_like(rew))

    return rew


def ppo_update(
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
    ent_coef: float = 0.004,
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
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()

            pg_sum += float(pg_loss.item())
            v_sum += float(v_loss.item())
            ent_sum += float(ent_loss.item())
            kl_sum += float(approx_kl.item())
            n_upd += 1

    inv = 1.0 / max(1, n_upd)
    return {"pg_loss": pg_sum * inv, "v_loss": v_sum * inv, "ent": ent_sum * inv, "kl": kl_sum * inv}


def save_ckpt(path: Path, policy: LagoonActorCritic, stage, total_steps: int, frame_skip: int, metrics: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "hidden": policy.hidden,
            "obs_dim": policy.obs_dim,
            "priv_dim": policy.priv_dim,
            "frame_skip": frame_skip,
            "stage": stage,
            "total_steps": total_steps,
            "metrics": metrics,
        },
        path,
    )


def sample_paces(n: int, device: torch.device, stage: int) -> torch.Tensor:
    if stage <= 2:
        return torch.full((n,), 2, dtype=torch.long, device=device)
    if stage == 3:
        u = torch.rand(n, device=device)
        return torch.where(u < 0.15, 0, torch.where(u < 0.40, 1, 2)).long()
    return torch.full((n,), 2, dtype=torch.long, device=device)


def run_stage_single(
    stage: int,
    policy: LagoonActorCritic,
    course: CourseData,
    *,
    num_envs: int,
    frame_skip: int,
    stage_steps: int,
    rollout_steps: int,
    lr_start: float,
    lr_end: float,
    ent_start: float,
    ent_end: float,
    gamma: float,
    gae_lambda: float,
    cut_spawn_prob: float,
    wet_cut_bonus: float,
    eval_every_steps: int,
    ckpt_dir: Path,
    global_steps_offset: int,
    best_score: list[float],
    history: list[dict],
    critic_warmup_updates: int = 0,
) -> int:
    device = course.device
    is_solo = stage in (1, 2)
    num_boats = 1 if is_solo else 6
    hz = int(round(120 / frame_skip))
    max_ep_steps = (24 * hz) if stage == 1 else (120 * hz)  # 24s in Stage 1, 120s in Stages 2-3
    rank_table = torch.tensor(RANK_BONUSES, dtype=torch.float32, device=device)

    sim = LagoonCudaSim(course, num_envs=num_envs, num_boats=num_boats, frame_skip=frame_skip, device=device)
    sim.no_finish = (stage == 1)
    sim.reset(
        boat_types=torch.randint(0, 3, (num_envs,), device=device),
        paces=sample_paces(num_envs, device, stage),
        random_spawn=(stage == 1),
        random_tide=(stage == 1),
        cut_spawn_prob=cut_spawn_prob if stage == 1 else 0.0,
        skill_jitter=(0.02 if stage == 3 else 0.0),
    )

    p_slot = sim.player_slot
    ep_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
    ep_ret = torch.zeros(num_envs, dtype=torch.float32, device=device)
    recent_returns: list[float] = []
    recent_fin: list[float] = []
    recent_wins: list[float] = []
    recent_cuts: list[tuple[float, float, float]] = []

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr_start, eps=1e-5)

    T, B = rollout_steps, num_envs
    buf_obs = torch.zeros((T, B, OBS_DIM), dtype=torch.float32, device=device)
    buf_priv = torch.zeros((T, B, PRIV_DIM), dtype=torch.float32, device=device)
    buf_z = torch.zeros((T, B, 2), dtype=torch.float32, device=device)
    buf_bo = torch.zeros((T, B), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T, B), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T, B), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T, B), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T, B), dtype=torch.float32, device=device)
    buf_mask = torch.ones((T, B), dtype=torch.float32, device=device)

    obs_raw, priv_raw = sim.get_obs(slots=[p_slot])
    obs, priv = obs_raw[:, 0, :].clone(), priv_raw[:, 0, :].clone()

    num_updates = max(1, stage_steps // (T * B))
    next_eval = eval_every_steps
    done_steps = 0
    t_stage = time.perf_counter()

    print(
        f"\n{'='*96}\n"
        f"60Hz STAGE {stage} START | envs={B} boats={num_boats} T={T} updates={num_updates} "
        f"steps={num_updates*T*B:,} gamma={gamma} cut_spawn={cut_spawn_prob} wet_bonus={wet_cut_bonus}\n"
        f"{'='*96}",
        flush=True,
    )

    for upd in range(1, num_updates + 1):
        frac = (upd - 1) / max(1, num_updates - 1)
        lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        ent_now = ent_start + (ent_end - ent_start) * frac
        bonus_now = wet_cut_bonus * max(0.0, 1.0 - max(0.0, frac - 0.5) / 0.5) if stage == 1 else 0.0
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        t_u = time.perf_counter()
        policy.eval()

        with torch.no_grad():
            for t in range(T):
                policy.obs_rms.update(obs, active_end=106 if is_solo else None)
                if not is_solo:
                    policy.priv_rms.update(priv)

                st, th, bo, raw_z, bo_act, logp, _, val = policy.get_action_and_value(obs, priv)

                buf_obs[t] = obs
                buf_priv[t] = priv
                buf_z[t] = raw_z
                buf_bo[t] = bo_act
                buf_logp[t] = logp
                buf_val[t] = val

                ev = sim.step(st, th, bo, control_all=False)
                ep_steps += 1
                rew = compute_reward_60hz(
                    ev, sim.rank, p_slot, is_solo=is_solo, stage=stage,
                    rank_table=rank_table, frame_skip=frame_skip, wet_cut_bonus=bonus_now,
                )

                finished = ev["just_finished"][:, p_slot]
                timed_out = ep_steps >= max_ep_steps

                if stage == 1:
                    done_env = timed_out
                    truncated = timed_out
                else:
                    done_env = finished | timed_out
                    rew = rew - 4.0 * (timed_out & (~finished)).to(torch.float32)
                    truncated = torch.zeros_like(done_env)

                ep_ret += rew
                n_obs_raw, n_priv_raw = sim.get_obs(slots=[p_slot])
                next_obs = n_obs_raw[:, 0, :].clone()
                next_priv = n_priv_raw[:, 0, :].clone()

                if truncated.any():
                    boot_v = policy.get_value(next_obs[truncated], next_priv[truncated])
                    rew[truncated] = rew[truncated] + gamma * boot_v

                buf_rew[t] = rew
                buf_done[t] = done_env.to(torch.float32)

                if done_env.any():
                    d_ids = torch.nonzero(done_env, as_tuple=False).squeeze(-1)
                    recent_returns.extend(ep_ret[d_ids].cpu().tolist())
                    f_ids = d_ids[finished[d_ids]]
                    if f_ids.numel() > 0:
                        recent_fin.extend(sim.fin[f_ids, p_slot].cpu().tolist())
                    if not is_solo:
                        recent_wins.extend((finished[d_ids] & (sim.rank[d_ids, p_slot] == 1)).float().cpu().tolist())
                    if stage >= 2:
                        cf = sim.in_cut_flags[d_ids, p_slot].float().mean(dim=-1).cpu()
                        for row in cf.tolist():
                            recent_cuts.append((row[0], row[1], row[2]))
                    if len(recent_returns) > 1024: recent_returns = recent_returns[-1024:]
                    if len(recent_fin) > 512: recent_fin = recent_fin[-512:]
                    if len(recent_wins) > 512: recent_wins = recent_wins[-512:]
                    if len(recent_cuts) > 512: recent_cuts = recent_cuts[-512:]

                    ep_steps[d_ids] = 0
                    ep_ret[d_ids] = 0.0
                    sim.reset(
                        d_ids,
                        boat_types=torch.randint(0, 3, (d_ids.numel(),), device=device),
                        paces=sample_paces(d_ids.numel(), device, stage),
                        random_spawn=(stage == 1),
                        random_tide=(stage == 1),
                        cut_spawn_prob=cut_spawn_prob if stage == 1 else 0.0,
                        skill_jitter=(0.02 if stage == 3 else 0.0),
                    )
                    r_obs, r_priv = sim.get_obs(slots=[p_slot])
                    next_obs[d_ids] = r_obs[d_ids, 0, :]
                    next_priv[d_ids] = r_priv[d_ids, 0, :]

                obs, priv = next_obs, next_priv

            last_val = policy.get_value(obs, priv)
            adv = torch.zeros((T, B), dtype=torch.float32, device=device)
            last_gae = torch.zeros(B, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nonterm = 1.0 - buf_done[t]
                nv = last_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nv * nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        stats = ppo_update(
            policy, optimizer,
            buf_obs.reshape(-1, OBS_DIM), buf_priv.reshape(-1, PRIV_DIM),
            buf_z.reshape(-1, 2), buf_bo.reshape(-1), buf_logp.reshape(-1),
            adv.reshape(-1), ret.reshape(-1), buf_val.reshape(-1), buf_mask.reshape(-1),
            epochs=4, num_minibatches=8, ent_coef=ent_now,
            critic_only=(upd <= critic_warmup_updates),
        )
        done_steps += T * B
        tot_steps = global_steps_offset + done_steps
        sps = (T * B) / max(1e-6, time.perf_counter() - t_u)

        if upd % 15 == 0 or upd == 1 or upd == num_updates:
            mr = sum(recent_returns[-256:]) / max(1, len(recent_returns[-256:])) if recent_returns else 0.0
            mf = sum(recent_fin[-128:]) / max(1, len(recent_fin[-128:])) if recent_fin else 999.0
            extra = ""
            if not is_solo and recent_wins:
                extra += f" win={100*sum(recent_wins[-256:])/len(recent_wins[-256:]):4.1f}%"
            if stage >= 2 and recent_cuts:
                rc = recent_cuts[-256:]
                extra += f" cut={100*sum(x[0] for x in rc)/len(rc):2.0f}/{100*sum(x[1] for x in rc)/len(rc):2.0f}/{100*sum(x[2] for x in rc)/len(rc):2.0f}%"
            s0 = math.exp(float(torch.clamp(policy.log_std[0], -2.5, 0.2).item()))
            s1 = math.exp(float(torch.clamp(policy.log_std[1], -2.5, 0.2).item()))
            print(
                f"S{stage} upd {upd:3d}/{num_updates} | steps={tot_steps/1e6:6.1f}M | sps={sps:9,.0f} | "
                f"ret={mr:5.2f} fin={mf:6.2f}s{extra} | vl={stats['v_loss']:.4f} ent={stats['ent']:.2f} kl={stats['kl']:.4f} std=({s0:.2f},{s1:.2f})",
                flush=True,
            )

        if done_steps >= next_eval or upd == num_updates:
            next_eval += eval_every_steps
            ev_sum = evaluate_policy(policy, course, n_seeds=16, frame_skip=frame_skip, verbose=True)
            score = ev_sum["fierce_win_rate"] * 2.0 - ev_sum["fierce_race_time"]
            rec = {
                "stage": stage, "steps": tot_steps,
                "fierce_win_rate": ev_sum["fierce_win_rate"], "fierce_race_time": ev_sum["fierce_race_time"],
                "fierce_best_lap": ev_sum["fierce_best_lap"],
                "cut_l1": ev_sum["cut_l1"], "cut_l2": ev_sum["cut_l2"], "cut_l3": ev_sum["cut_l3"],
                "rescues": ev_sum["rescues"], "buoys": ev_sum["buoys"], "elapsed_s": time.perf_counter() - t_stage,
            }
            history.append(rec)
            save_ckpt(ckpt_dir / "latest.pt", policy, stage, tot_steps, frame_skip, rec)
            if score > best_score[0]:
                best_score[0] = score
                save_ckpt(ckpt_dir / "best.pt", policy, stage, tot_steps, frame_skip, rec)
                print(f"  >>> New BEST 60Hz ckpt! score={score:.2f} (Win={ev_sum['fierce_win_rate']:.1f}%, Time={ev_sum['fierce_race_time']:.2f}s, BestLap={ev_sum['fierce_best_lap']:.2f}s)", flush=True)

    save_ckpt(ckpt_dir / f"stage{stage}.pt", policy, stage, global_steps_offset + done_steps, frame_skip, history[-1] if history else {})
    return global_steps_offset + done_steps


def run_stage4_league_60hz(
    policy: LagoonActorCritic,
    course: CourseData,
    *,
    num_envs_robot: int,
    num_envs_selfplay: int,
    frame_skip: int,
    stage_steps: int,
    rollout_steps: int,
    lr_start: float,
    lr_end: float,
    ent_start: float,
    ent_end: float,
    gamma: float,
    gae_lambda: float,
    eval_every_steps: int,
    ckpt_dir: Path,
    global_steps_offset: int,
    best_score: list[float],
    history: list[dict],
) -> int:
    device = course.device
    B_r, B_s = num_envs_robot, num_envs_selfplay
    L_tot = B_r + 3 * B_s
    T = rollout_steps
    hz = int(round(120 / frame_skip))
    max_ep_steps = 120 * hz
    rank_table = torch.tensor(RANK_BONUSES, dtype=torch.float32, device=device)

    learner_slots = [0, 2, 4]
    opp_slots = [1, 3, 5]

    sim_rob = LagoonCudaSim(course, num_envs=B_r, num_boats=6, frame_skip=frame_skip, device=device)
    sim_rob.reset(boat_types=torch.randint(0, 3, (B_r,), device=device), paces=torch.full((B_r,), 2, dtype=torch.long, device=device), skill_jitter=0.02)

    sim_sp = LagoonCudaSim(course, num_envs=B_s, num_boats=6, frame_skip=frame_skip, device=device)
    sim_sp.reset(boat_types=torch.randint(0, 3, (B_s,), device=device), all_rl_fair=True)

    league_pool = [copy.deepcopy(policy.state_dict())]
    opp_policy = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=policy.hidden).to(device)
    opp_policy.load_state_dict(league_pool[0]); opp_policy.eval()

    ep_steps_r = torch.zeros(B_r, dtype=torch.long, device=device)
    ep_steps_s = torch.zeros(B_s, dtype=torch.long, device=device)
    sp_alive = torch.ones((B_s, 3), dtype=torch.bool, device=device)
    recent_fin: list[float] = []
    recent_wins: list[float] = []
    recent_cuts: list[tuple[float, float, float]] = []

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr_start, eps=1e-5)

    buf_obs = torch.zeros((T, L_tot, OBS_DIM), dtype=torch.float32, device=device)
    buf_priv = torch.zeros((T, L_tot, PRIV_DIM), dtype=torch.float32, device=device)
    buf_z = torch.zeros((T, L_tot, 2), dtype=torch.float32, device=device)
    buf_bo = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_logp = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T, L_tot), dtype=torch.float32, device=device)
    buf_mask = torch.zeros((T, L_tot), dtype=torch.float32, device=device)

    obs_r_raw, priv_r_raw = sim_rob.get_obs(slots=[4])
    obs_r, priv_r = obs_r_raw[:, 0, :].clone(), priv_r_raw[:, 0, :].clone()
    obs_s_raw, priv_s_raw = sim_sp.get_obs(slots=None)
    obs_s_all, priv_s_all = obs_s_raw.clone(), priv_s_raw.clone()

    num_updates = max(1, stage_steps // (T * L_tot))
    next_eval = eval_every_steps
    done_steps = 0
    t_stage = time.perf_counter()

    print(
        f"\n{'='*96}\n"
        f"60Hz STAGE 4 LEAGUE SELF-PLAY | B_rob={B_r} B_sp={B_s} (learners={L_tot}) T={T} updates={num_updates} steps={num_updates*T*L_tot:,}\n"
        f"{'='*96}",
        flush=True,
    )

    for upd in range(1, num_updates + 1):
        frac = (upd - 1) / max(1, num_updates - 1)
        lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        ent_now = ent_start + (ent_end - ent_start) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        if upd % 12 == 0:
            league_pool.append(copy.deepcopy(policy.state_dict()))
            if len(league_pool) > 8:
                league_pool.pop(1)
        if upd % 4 == 0:
            opp_policy.load_state_dict(league_pool[int(torch.randint(0, len(league_pool), (1,)).item())])
            opp_policy.eval()

        t_u = time.perf_counter()
        policy.eval()

        with torch.no_grad():
            for t in range(T):
                obs_sp_l = obs_s_all[:, learner_slots, :].reshape(3 * B_s, OBS_DIM)
                priv_sp_l = priv_s_all[:, learner_slots, :].reshape(3 * B_s, PRIV_DIM)
                obs_all_l = torch.cat([obs_r, obs_sp_l], dim=0)
                priv_all_l = torch.cat([priv_r, priv_sp_l], dim=0)

                policy.obs_rms.update(obs_all_l)
                policy.priv_rms.update(priv_all_l)

                st_l, th_l, bo_l, raw_z_l, bo_act_l, logp_l, _, val_l = policy.get_action_and_value(obs_all_l, priv_all_l)
                obs_sp_o = obs_s_all[:, opp_slots, :].reshape(3 * B_s, OBS_DIM)
                st_o, th_o, bo_o, *_ = opp_policy.get_action_and_value(obs_sp_o, deterministic=False)

                buf_obs[t] = obs_all_l
                buf_priv[t] = priv_all_l
                buf_z[t] = raw_z_l
                buf_bo[t] = bo_act_l
                buf_logp[t] = logp_l
                buf_val[t] = val_l
                buf_mask[t] = torch.cat([torch.ones(B_r, device=device), sp_alive.reshape(3 * B_s).float()], dim=0)

                ev_r = sim_rob.step(st_l[:B_r], th_l[:B_r], bo_l[:B_r], control_all=False)
                ep_steps_r += 1
                rew_r = compute_reward_60hz(ev_r, sim_rob.rank, 4, is_solo=False, stage=4, rank_table=rank_table, frame_skip=frame_skip)
                fin_r = ev_r["just_finished"][:, 4]
                to_r = ep_steps_r >= max_ep_steps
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
                ep_steps_s += 1
                rew_sp = compute_reward_60hz(ev_s, sim_sp.rank, learner_slots, is_solo=False, stage=4, rank_table=rank_table, frame_skip=frame_skip)
                fin_sp = ev_s["just_finished"][:, learner_slots]
                to_s = (ep_steps_s >= max_ep_steps).unsqueeze(1).expand(B_s, 3)
                done_sp = (fin_sp | to_s) & sp_alive
                rew_sp = torch.where(sp_alive, rew_sp - 4.0 * (to_s & sp_alive & (~fin_sp)).float(), torch.zeros_like(rew_sp))
                sp_alive = sp_alive & (~done_sp)

                buf_rew[t] = torch.cat([rew_r, rew_sp.reshape(3 * B_s)], dim=0)
                buf_done[t] = torch.cat([done_r.float(), done_sp.reshape(3 * B_s).float()], dim=0)

                if done_r.any():
                    d_ids = torch.nonzero(done_r, as_tuple=False).squeeze(-1)
                    recent_wins.extend((fin_r[d_ids] & (sim_rob.rank[d_ids, 4] == 1)).float().cpu().tolist())
                    f_ids = d_ids[fin_r[d_ids]]
                    if f_ids.numel() > 0:
                        recent_fin.extend(sim_rob.fin[f_ids, 4].cpu().tolist())
                    cf = sim_rob.in_cut_flags[d_ids, 4].float().mean(dim=-1).cpu()
                    for row in cf.tolist():
                        recent_cuts.append((row[0], row[1], row[2]))
                    if len(recent_wins) > 512: recent_wins = recent_wins[-512:]
                    if len(recent_fin) > 512: recent_fin = recent_fin[-512:]
                    if len(recent_cuts) > 512: recent_cuts = recent_cuts[-512:]
                    ep_steps_r[d_ids] = 0
                    sim_rob.reset(d_ids, boat_types=torch.randint(0, 3, (d_ids.numel(),), device=device), paces=torch.full((d_ids.numel(),), 2, dtype=torch.long, device=device), skill_jitter=0.02)

                sp_done_env = (~sp_alive).all(dim=1)
                if sp_done_env.any():
                    s_ids = torch.nonzero(sp_done_env, as_tuple=False).squeeze(-1)
                    ep_steps_s[s_ids] = 0
                    sp_alive[s_ids] = True
                    sim_sp.reset(s_ids, boat_types=torch.randint(0, 3, (s_ids.numel(),), device=device), all_rl_fair=True)

                obs_r_raw, priv_r_raw = sim_rob.get_obs(slots=[4])
                obs_r, priv_r = obs_r_raw[:, 0, :].clone(), priv_r_raw[:, 0, :].clone()
                obs_s_raw, priv_s_raw = sim_sp.get_obs(slots=None)
                obs_s_all, priv_s_all = obs_s_raw.clone(), priv_s_raw.clone()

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
            epochs=4, num_minibatches=8, ent_coef=ent_now,
        )
        done_steps += T * L_tot
        tot_steps = global_steps_offset + done_steps
        sps = (T * L_tot) / max(1e-6, time.perf_counter() - t_u)

        if upd % 15 == 0 or upd == 1 or upd == num_updates:
            wr = 100.0 * sum(recent_wins[-256:]) / max(1, len(recent_wins[-256:])) if recent_wins else 0.0
            mf = sum(recent_fin[-128:]) / max(1, len(recent_fin[-128:])) if recent_fin else 999.0
            cstr = ""
            if recent_cuts:
                rc = recent_cuts[-256:]
                cstr = f" cut={100*sum(x[0] for x in rc)/len(rc):2.0f}/{100*sum(x[1] for x in rc)/len(rc):2.0f}/{100*sum(x[2] for x in rc)/len(rc):2.0f}%"
            s0 = math.exp(float(torch.clamp(policy.log_std[0], -2.5, 0.2).item()))
            s1 = math.exp(float(torch.clamp(policy.log_std[1], -2.5, 0.2).item()))
            print(
                f"S4 upd {upd:3d}/{num_updates} | steps={tot_steps/1e6:6.1f}M | sps={sps:9,.0f} | pool={len(league_pool)} "
                f"win={wr:4.1f}% fin={mf:6.2f}s{cstr} | vl={stats['v_loss']:.4f} ent={stats['ent']:.2f} kl={stats['kl']:.4f} std=({s0:.2f},{s1:.2f})",
                flush=True,
            )

        if done_steps >= next_eval or upd == num_updates:
            next_eval += eval_every_steps
            ev_sum = evaluate_policy(policy, course, n_seeds=16, frame_skip=frame_skip, verbose=True)
            score = ev_sum["fierce_win_rate"] * 2.0 - ev_sum["fierce_race_time"]
            rec = {
                "stage": 4, "steps": tot_steps,
                "fierce_win_rate": ev_sum["fierce_win_rate"], "fierce_race_time": ev_sum["fierce_race_time"],
                "fierce_best_lap": ev_sum["fierce_best_lap"],
                "cut_l1": ev_sum["cut_l1"], "cut_l2": ev_sum["cut_l2"], "cut_l3": ev_sum["cut_l3"],
                "rescues": ev_sum["rescues"], "buoys": ev_sum["buoys"], "elapsed_s": time.perf_counter() - t_stage,
            }
            history.append(rec)
            save_ckpt(ckpt_dir / "latest.pt", policy, 4, tot_steps, frame_skip, rec)
            if score > best_score[0]:
                best_score[0] = score
                save_ckpt(ckpt_dir / "best.pt", policy, 4, tot_steps, frame_skip, rec)
                print(f"  >>> New BEST 60Hz ckpt! score={score:.2f} (Win={ev_sum['fierce_win_rate']:.1f}%, Time={ev_sum['fierce_race_time']:.2f}s, BestLap={ev_sum['fierce_best_lap']:.2f}s)", flush=True)

    save_ckpt(ckpt_dir / "stage4.pt", policy, 4, global_steps_offset + done_steps, frame_skip, history[-1] if history else {})
    return global_steps_offset + done_steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--frame-skip", type=int, default=2)  # 60 Hz!
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--s1-steps", type=int, default=90_000_000)
    parser.add_argument("--s2-steps", type=int, default=90_000_000)
    parser.add_argument("--s3-steps", type=int, default=100_000_000)
    parser.add_argument("--s4-steps", type=int, default=160_000_000)
    parser.add_argument("--ckpt-dir", type=str, default=str(ROOT / "checkpoints_60hz"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    device = "cuda"
    course = CourseData(str(ROOT / "data"), device=device)
    policy = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=args.hidden).to(device)
    ckpt_dir = Path(args.ckpt_dir)

    global_steps = 0
    best_score = [-1e9]
    history: list[dict] = []
    t0 = time.perf_counter()

    # Stage 1: Solo random-spawn + 40% cut-entrance spawns + annealed wet-cut curiosity
    global_steps = run_stage_single(
        1, policy, course,
        num_envs=args.num_envs, frame_skip=args.frame_skip, stage_steps=args.s1_steps, rollout_steps=args.rollout_steps,
        lr_start=3e-4, lr_end=1.5e-4, ent_start=0.010, ent_end=0.004,
        gamma=0.9990, gae_lambda=0.96, cut_spawn_prob=0.40, wet_cut_bonus=0.50,
        eval_every_steps=30_000_000, ckpt_dir=ckpt_dir, global_steps_offset=global_steps,
        best_score=best_score, history=history,
    )

    # Stage 2: Solo full 3-lap dynamic-tide high-gamma boost budgeting (pure race reward!)
    global_steps = run_stage_single(
        2, policy, course,
        num_envs=args.num_envs, frame_skip=args.frame_skip, stage_steps=args.s2_steps, rollout_steps=args.rollout_steps,
        lr_start=2e-4, lr_end=8e-5, ent_start=0.005, ent_end=0.002,
        gamma=0.9992, gae_lambda=0.96, cut_spawn_prob=0.0, wet_cut_bonus=0.0,
        eval_every_steps=30_000_000, ckpt_dir=ckpt_dir, global_steps_offset=global_steps,
        best_score=best_score, history=history, critic_warmup_updates=2,
    )

    # Stage 3: 6-boat pack racing from P5 vs Easygoing/Even/Fierce rivals
    global_steps = run_stage_single(
        3, policy, course,
        num_envs=args.num_envs, frame_skip=args.frame_skip, stage_steps=args.s3_steps, rollout_steps=args.rollout_steps,
        lr_start=1.2e-4, lr_end=4e-5, ent_start=0.003, ent_end=0.001,
        gamma=0.9992, gae_lambda=0.96, cut_spawn_prob=0.0, wet_cut_bonus=0.0,
        eval_every_steps=35_000_000, ckpt_dir=ckpt_dir, global_steps_offset=global_steps,
        best_score=best_score, history=history, critic_warmup_updates=3,
    )

    # Stage 4: League self-play + Fierce mix
    s4_rob = (args.num_envs * 3) // 8
    s4_sp = (args.num_envs * 3) // 8
    global_steps = run_stage4_league_60hz(
        policy, course,
        num_envs_robot=s4_rob, num_envs_selfplay=s4_sp, frame_skip=args.frame_skip,
        stage_steps=args.s4_steps, rollout_steps=args.rollout_steps,
        lr_start=8e-5, lr_end=1e-5, ent_start=0.0015, ent_end=0.0003,
        gamma=0.9992, gae_lambda=0.96, eval_every_steps=40_000_000,
        ckpt_dir=ckpt_dir, global_steps_offset=global_steps, best_score=best_score, history=history,
    )

    with open(ckpt_dir / "train_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n60Hz PPO TRAINING COMPLETE in {(time.perf_counter() - t0)/60:.1f} min | Total steps: {global_steps:,}")
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    policy.load_state_dict(best_ckpt["model_state_dict"])
    summary = evaluate_policy(policy, course, n_seeds=24, frame_skip=args.frame_skip, verbose=False)
    print_full_table(summary)


if __name__ == "__main__":
    main()
