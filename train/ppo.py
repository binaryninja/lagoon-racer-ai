"""
GPU-batched PPO + 4-stage curriculum + league self-play trainer for Lagoon Racer.

Stages:
  Stage 1: Solo random-spawn + random-tide (high/mid/low) -> learns all bends, high-tide cuts,
           mid-tide boost-skims, and low-tide channel avoidance uniformly across all 3 hulls.
  Stage 2: Solo full 3-lap time-trial with dynamic falling tide -> learns multi-corner boost budgeting.
  Stage 3: 6-boat pack racing from P5 vs Easygoing/Even/Fierce built-in rivals -> learns pack starts,
           overtaking, and tide-drop timing.
  Stage 4: League self-play + Fierce mix (50% Fierce AI envs + 50% 6-boat self-play against frozen
           league checkpoints) -> hardens racing craft to superhuman lap times.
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

from sim_torch import CourseData, LagoonSim, OBS_DIM, PRIV_DIM
from networks import LagoonActorCritic
from benchmark import evaluate_policy, print_full_table

RANK_BONUSES = [6.0, 3.5, 2.0, 1.0, 0.4, 0.0]


def compute_step_reward(
    ev: dict[str, torch.Tensor],
    ranks: torch.Tensor,
    slot_slice,
    is_solo: bool,
    stage: int,
    rank_table: torch.Tensor,
) -> torch.Tensor:
    """
    Compute clean scaled reward (~0.1x raw scale so V lives in [-5, +15]).
    slot_slice: int (returns [B]) or list[int] / slice (returns [B, S]).
    """
    dp = ev["delta_prog"][:, slot_slice]
    resc = ev["rescued"][:, slot_slice]
    grd = ev["grounded"][:, slot_slice]
    g_imp = ev["ground_impact"][:, slot_slice]
    buoy = ev["buoy_hits"][:, slot_slice]
    bcol = ev["boat_col_impact"][:, slot_slice]
    lap_d = ev["lap_done"][:, slot_slice]
    j_fin = ev["just_finished"][:, slot_slice]
    rk = ranks[:, slot_slice]

    # Guard against rescue progress artifacts & clamp extreme values
    dp_clean = torch.where(resc > 0.5, torch.zeros_like(dp), torch.clamp(dp, -500.0, 1900.0))

    rew = (
        0.001 * dp_clean                                      # +14/lap, +42/race
        - 0.012                                               # -0.24/s time minimization pressure
        - 1.5 * resc                                          # strong anti-rescue penalty
        - 0.04 * grd                                          # beach/dry-sandbar grounding penalty
        - 0.0002 * torch.clamp(g_imp - 50.0, min=0.0)         # hard grounding crash
        - 0.035 * buoy                                        # buoy hit penalty
        - 0.0002 * torch.clamp(bcol - 80.0, min=0.0)          # heavy boat-boat collision
        + 1.0 * lap_d                                         # lap completion anchor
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
    ent_coef: float = 0.005,
    max_grad_norm: float = 0.5,
    critic_only: bool = False,
) -> dict[str, float]:
    """Standard CleanRL PPO update with active-transition masking (for self-play finished slots)."""
    policy.train()
    valid_idx = torch.nonzero(b_mask > 0.5, as_tuple=False).squeeze(-1)
    N = valid_idx.numel()
    if N < 64:
        return {"pg_loss": 0.0, "v_loss": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0}

    obs_v = b_obs[valid_idx]
    priv_v = b_priv[valid_idx]
    z_v = b_raw_z[valid_idx]
    bo_v = b_bo[valid_idx]
    logp_v = b_logp[valid_idx]
    adv_v = b_adv[valid_idx]
    ret_v = b_ret[valid_idx]
    val_v = b_val[valid_idx]

    # Normalize advantages over active samples
    adv_v = (adv_v - adv_v.mean()) / (adv_v.std() + 1e-8)

    mb_size = max(1, N // num_minibatches)
    pg_sum = v_sum = ent_sum = kl_sum = cf_sum = 0.0
    n_updates = 0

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
                clipfrac = ((ratio - 1.0).abs() > clip_coef).float().mean()

            mb_adv = adv_v[mb]
            pg1 = -mb_adv * ratio
            pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
            pg_loss = torch.max(pg1, pg2).mean()

            # Clipped value loss
            v_unclipped = (new_val - ret_v[mb]).pow(2)
            v_clipped = val_v[mb] + torch.clamp(new_val - val_v[mb], -clip_coef * 5.0, clip_coef * 5.0)
            v_loss_clipped = (v_clipped - ret_v[mb]).pow(2)
            v_loss = 0.5 * torch.max(v_unclipped, v_loss_clipped).mean()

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
            cf_sum += float(clipfrac.item())
            n_updates += 1

    inv = 1.0 / max(1, n_updates)
    return {
        "pg_loss": pg_sum * inv,
        "v_loss": v_sum * inv,
        "ent": ent_sum * inv,
        "kl": kl_sum * inv,
        "clipfrac": cf_sum * inv,
    }


def sample_paces(n: int, device: torch.device, stage: int) -> torch.Tensor:
    if stage <= 2:
        return torch.full((n,), 2, dtype=torch.long, device=device)
    if stage == 3:
        # 15% Easygoing, 25% Even, 60% Fierce
        u = torch.rand(n, device=device)
        return torch.where(u < 0.15, 0, torch.where(u < 0.40, 1, 2)).long()
    return torch.full((n,), 2, dtype=torch.long, device=device)


def save_checkpoint(path: Path, policy: LagoonActorCritic, stage: int, total_steps: int, metrics: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "hidden": policy.hidden,
            "obs_dim": policy.obs_dim,
            "priv_dim": policy.priv_dim,
            "stage": stage,
            "total_steps": total_steps,
            "metrics": metrics,
        },
        path,
    )


def run_stage_single_sim(
    stage: int,
    policy: LagoonActorCritic,
    course: CourseData,
    *,
    num_envs: int,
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
    skip_eval: bool = False,
    critic_warmup_updates: int = 0,
) -> int:
    """Runs Stage 1 (Solo random), Stage 2 (Solo 3-lap), or Stage 3 (6-boat vs built-in rivals)."""
    device = course.device
    is_solo = stage in (1, 2)
    num_boats = 1 if is_solo else 6
    max_ep_steps = 600 if stage == 1 else 2600  # 30s in Stage 1, 130s in Stages 2-3
    rank_table = torch.tensor(RANK_BONUSES, dtype=torch.float32, device=device)

    sim = LagoonSim(course, num_envs=num_envs, num_boats=num_boats, frame_skip=6, device=device)
    sim.no_finish = (stage == 1)
    bt0 = torch.randint(0, 3, (num_envs,), device=device)
    p0 = sample_paces(num_envs, device, stage)
    sim.reset(
        boat_types=bt0,
        paces=p0,
        random_spawn=(stage == 1),
        random_tide=(stage == 1),
        skill_jitter=(0.02 if stage == 3 else 0.0),
    )

    p_slot = sim.player_slot
    ep_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
    ep_ret = torch.zeros(num_envs, dtype=torch.float32, device=device)
    recent_returns: list[float] = []
    recent_fin_times: list[float] = []
    recent_ranks: list[float] = []
    recent_wins: list[float] = []
    recent_cuts: list[tuple[float, float, float]] = []
    recent_rescues: list[float] = []

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr_start, eps=1e-5)

    # Rollout buffers [T, B, ...]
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
    obs = obs_raw[:, 0, :]
    priv = priv_raw[:, 0, :]

    num_updates = max(1, stage_steps // (T * B))
    next_eval = eval_every_steps
    done_steps = 0
    t_stage_start = time.perf_counter()

    print(
        f"\n{'='*90}\n"
        f"STAGE {stage} START | envs={B} boats={num_boats} rollout={T} updates={num_updates} "
        f"target_steps={num_updates*T*B:,} lr={lr_start}->{lr_end} ent={ent_start}->{ent_end}\n"
        f"{'='*90}"
    )

    for upd in range(1, num_updates + 1):
        frac = (upd - 1) / max(1, num_updates - 1)
        lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        ent_now = ent_start + (ent_end - ent_start) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        t_upd = time.perf_counter()
        policy.eval()

        with torch.no_grad():
            for t in range(T):
                # Update running normalizers safely (preserve rival dims [106:124] in solo stages!)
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
                rew = compute_step_reward(ev, sim.rank, p_slot, is_solo, stage, rank_table)

                finished = ev["just_finished"][:, p_slot]
                timed_out = ep_steps >= max_ep_steps

                if stage == 1:
                    # Time-limit truncation -> bootstrap value from pre-reset next state!
                    done_env = timed_out
                    terminated = torch.zeros_like(done_env)
                    truncated = timed_out
                else:
                    # Stages 2-3: finishing 3 laps is true terminal; timeout is DNF penalty + terminal
                    done_env = finished | timed_out
                    dnf = timed_out & (~finished)
                    rew = rew - 4.0 * dnf.to(torch.float32)
                    terminated = done_env
                    truncated = torch.zeros_like(done_env)

                ep_ret += rew

                next_obs_raw, next_priv_raw = sim.get_obs(slots=[p_slot])
                next_obs = next_obs_raw[:, 0, :]
                next_priv = next_priv_raw[:, 0, :]

                if truncated.any():
                    boot_v = policy.get_value(next_obs[truncated], next_priv[truncated])
                    rew[truncated] = rew[truncated] + gamma * boot_v

                buf_rew[t] = rew
                buf_done[t] = done_env.to(torch.float32)

                if done_env.any():
                    done_ids = torch.nonzero(done_env, as_tuple=False).squeeze(-1)
                    recent_returns.extend(ep_ret[done_ids].cpu().tolist())
                    recent_rescues.extend(sim.total_rescues[done_ids, p_slot].float().cpu().tolist())
                    fin_ids = done_ids[finished[done_ids]]
                    if fin_ids.numel() > 0:
                        recent_fin_times.extend(sim.fin[fin_ids, p_slot].cpu().tolist())
                    if not is_solo:
                        recent_ranks.extend(sim.rank[done_ids, p_slot].float().cpu().tolist())
                        recent_wins.extend((finished[done_ids] & (sim.rank[done_ids, p_slot] == 1)).float().cpu().tolist())
                    if stage >= 2:
                        c_f = sim.in_cut_flags[done_ids, p_slot].float().mean(dim=-1).cpu()
                        for row in c_f.tolist():
                            recent_cuts.append((row[0], row[1], row[2]))
                    if len(recent_returns) > 1024:
                        recent_returns = recent_returns[-1024:]
                        recent_rescues = recent_rescues[-1024:]
                    if len(recent_fin_times) > 512:
                        recent_fin_times = recent_fin_times[-512:]
                    if len(recent_ranks) > 512:
                        recent_ranks = recent_ranks[-512:]
                        recent_wins = recent_wins[-512:]
                    if len(recent_cuts) > 512:
                        recent_cuts = recent_cuts[-512:]

                    ep_steps[done_ids] = 0
                    ep_ret[done_ids] = 0.0
                    sim.reset(
                        done_ids,
                        boat_types=torch.randint(0, 3, (done_ids.numel(),), device=device),
                        paces=sample_paces(done_ids.numel(), device, stage),
                        random_spawn=(stage == 1),
                        random_tide=(stage == 1),
                        skill_jitter=(0.02 if stage == 3 else 0.0),
                    )
                    # Re-fetch obs for reset envs
                    rst_obs, rst_priv = sim.get_obs(slots=[p_slot])
                    next_obs[done_ids] = rst_obs[done_ids, 0, :]
                    next_priv[done_ids] = rst_priv[done_ids, 0, :]

                obs = next_obs
                priv = next_priv

            # GAE computation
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
            buf_obs.reshape(-1, OBS_DIM),
            buf_priv.reshape(-1, PRIV_DIM),
            buf_z.reshape(-1, 2),
            buf_bo.reshape(-1),
            buf_logp.reshape(-1),
            adv.reshape(-1),
            ret.reshape(-1),
            buf_val.reshape(-1),
            buf_mask.reshape(-1),
            epochs=4,
            num_minibatches=8,
            ent_coef=ent_now,
            critic_only=(upd <= critic_warmup_updates),
        )

        done_steps += T * B
        tot_steps = global_steps_offset + done_steps
        upd_dt = time.perf_counter() - t_upd
        sps = (T * B) / max(1e-6, upd_dt)

        if upd % 10 == 0 or upd == 1 or upd == num_updates:
            mean_ret = sum(recent_returns[-256:]) / max(1, len(recent_returns[-256:])) if recent_returns else 0.0
            mean_ft = sum(recent_fin_times[-128:]) / max(1, len(recent_fin_times[-128:])) if recent_fin_times else 999.0
            mean_resc = sum(recent_rescues[-256:]) / max(1, len(recent_rescues[-256:])) if recent_rescues else 0.0
            extra = ""
            if not is_solo and recent_wins:
                wr = 100.0 * sum(recent_wins[-256:]) / len(recent_wins[-256:])
                rk = sum(recent_ranks[-256:]) / len(recent_ranks[-256:])
                extra += f" win={wr:4.1f}% rk={rk:.2f}"
            if stage >= 2 and recent_cuts:
                rc = recent_cuts[-256:]
                c1 = 100.0 * sum(x[0] for x in rc) / len(rc)
                c2 = 100.0 * sum(x[1] for x in rc) / len(rc)
                c3 = 100.0 * sum(x[2] for x in rc) / len(rc)
                extra += f" cut={c1:2.0f}/{c2:2.0f}/{c3:2.0f}%"
            std_st = math.exp(float(torch.clamp(policy.log_std[0], -2.5, 0.2).item()))
            std_th = math.exp(float(torch.clamp(policy.log_std[1], -2.5, 0.2).item()))
            print(
                f"S{stage} upd {upd:4d}/{num_updates} | steps={tot_steps/1e6:6.2f}M | sps={sps:7,.0f} | "
                f"ret={mean_ret:6.2f} fin={mean_ft:6.2f}s resc={mean_resc:.2f}{extra} | "
                f"vl={stats['v_loss']:.4f} ent={stats['ent']:.2f} kl={stats['kl']:.4f} std=({std_st:.2f},{std_th:.2f})",
                flush=True,
            )

        if (not skip_eval) and (done_steps >= next_eval or upd == num_updates):
            next_eval += eval_every_steps
            ev_sum = evaluate_policy(policy, course, n_seeds=12, verbose=True)
            # Composite model selection score: prioritize Fierce win rate, then fastest Fierce race time
            score = ev_sum["fierce_win_rate"] * 2.0 - ev_sum["fierce_race_time"]
            rec = {
                "stage": stage,
                "steps": tot_steps,
                "fierce_win_rate": ev_sum["fierce_win_rate"],
                "fierce_race_time": ev_sum["fierce_race_time"],
                "fierce_best_lap": ev_sum["fierce_best_lap"],
                "cut_l1": ev_sum["cut_l1"],
                "cut_l2": ev_sum["cut_l2"],
                "cut_l3": ev_sum["cut_l3"],
                "rescues": ev_sum["rescues"],
                "elapsed_s": time.perf_counter() - t_stage_start,
            }
            history.append(rec)
            save_checkpoint(ckpt_dir / "latest.pt", policy, stage, tot_steps, rec)
            if score > best_score[0]:
                best_score[0] = score
                save_checkpoint(ckpt_dir / "best.pt", policy, stage, tot_steps, rec)
                print(f"  >>> New BEST checkpoint! score={score:.2f} (Fierce Win={ev_sum['fierce_win_rate']:.1f}%, Time={ev_sum['fierce_race_time']:.2f}s)", flush=True)

    save_checkpoint(ckpt_dir / f"stage{stage}.pt", policy, stage, global_steps_offset + done_steps, history[-1] if history else {})
    return global_steps_offset + done_steps


def run_stage4_league(
    policy: LagoonActorCritic,
    course: CourseData,
    *,
    num_envs_robot: int,
    num_envs_selfplay: int,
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
    skip_eval: bool = False,
) -> int:
    """
    Stage 4: League Self-Play + Fierce Mix.
      - sim_rob (B_r envs): player slot 4 vs 5 Fierce built-in rivals (1 learner/env).
      - sim_sp  (B_s envs): 6-boat fair self-play; slots [0,2,4] run live policy (3 learners/env),
                            slots [1,3,5] run frozen league opponent snapshot.
    Total active learners per step = B_r + 3 * B_s.
    """
    device = course.device
    B_r = num_envs_robot
    B_s = num_envs_selfplay
    L_tot = B_r + 3 * B_s
    T = rollout_steps
    max_ep_steps = 2600
    rank_table = torch.tensor(RANK_BONUSES, dtype=torch.float32, device=device)

    learner_slots = [0, 2, 4]
    opp_slots = [1, 3, 5]

    sim_rob = LagoonSim(course, num_envs=B_r, num_boats=6, frame_skip=6, device=device)
    sim_rob.reset(
        boat_types=torch.randint(0, 3, (B_r,), device=device),
        paces=torch.full((B_r,), 2, dtype=torch.long, device=device),
        skill_jitter=0.02,
    )

    sim_sp = LagoonSim(course, num_envs=B_s, num_boats=6, frame_skip=6, device=device)
    sim_sp.reset(
        boat_types=torch.randint(0, 3, (B_s,), device=device),
        all_rl_fair=True,
    )

    # League pool of frozen opponent state_dicts (starts with end-of-Stage-3 policy)
    league_pool: list[dict] = [copy.deepcopy(policy.state_dict())]
    opp_policy = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=policy.hidden).to(device)
    opp_policy.load_state_dict(league_pool[0])
    opp_policy.eval()

    ep_steps_r = torch.zeros(B_r, dtype=torch.long, device=device)
    ep_steps_s = torch.zeros(B_s, dtype=torch.long, device=device)
    sp_learner_alive = torch.ones((B_s, 3), dtype=torch.bool, device=device)
    recent_rob_wins: list[float] = []
    recent_rob_fin: list[float] = []
    recent_rob_cuts: list[tuple[float, float, float]] = []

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

    obs_r, priv_r = sim_rob.get_obs(slots=[4])
    obs_r, priv_r = obs_r[:, 0, :], priv_r[:, 0, :]
    obs_s_all, priv_s_all = sim_sp.get_obs(slots=None)  # [B_s, 6, D]

    num_updates = max(1, stage_steps // (T * L_tot))
    next_eval = eval_every_steps
    done_steps = 0
    t_stage_start = time.perf_counter()

    print(
        f"\n{'='*90}\n"
        f"STAGE 4 LEAGUE SELF-PLAY START | B_robot={B_r} B_selfplay={B_s} (learners={L_tot}) "
        f"updates={num_updates} target_steps={num_updates*T*L_tot:,}\n"
        f"{'='*90}"
    )

    for upd in range(1, num_updates + 1):
        frac = (upd - 1) / max(1, num_updates - 1)
        lr_now = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        ent_now = ent_start + (ent_end - ent_start) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # Periodically add snapshot to league pool & rotate active opponent policy
        if upd % 12 == 0:
            league_pool.append(copy.deepcopy(policy.state_dict()))
            if len(league_pool) > 8:
                league_pool.pop(1)  # always keep initial Stage-3 anchor at index 0
        if upd % 4 == 0:
            pick = int(torch.randint(0, len(league_pool), (1,)).item())
            opp_policy.load_state_dict(league_pool[pick])
            opp_policy.eval()

        t_upd = time.perf_counter()
        policy.eval()

        with torch.no_grad():
            for t in range(T):
                # Assemble combined learner batch [L_tot, D]
                obs_sp_l = obs_s_all[:, learner_slots, :].reshape(3 * B_s, OBS_DIM)
                priv_sp_l = priv_s_all[:, learner_slots, :].reshape(3 * B_s, PRIV_DIM)
                obs_all_l = torch.cat([obs_r, obs_sp_l], dim=0)
                priv_all_l = torch.cat([priv_r, priv_sp_l], dim=0)

                policy.obs_rms.update(obs_all_l)
                policy.priv_rms.update(priv_all_l)

                st_l, th_l, bo_l, raw_z_l, bo_act_l, logp_l, _, val_l = policy.get_action_and_value(obs_all_l, priv_all_l)

                # Opponent actions for self-play slots [1, 3, 5]
                obs_sp_o = obs_s_all[:, opp_slots, :].reshape(3 * B_s, OBS_DIM)
                st_o, th_o, bo_o, *_ = opp_policy.get_action_and_value(obs_sp_o, deterministic=False)

                buf_obs[t] = obs_all_l
                buf_priv[t] = priv_all_l
                buf_z[t] = raw_z_l
                buf_bo[t] = bo_act_l
                buf_logp[t] = logp_l
                buf_val[t] = val_l

                mask_r = torch.ones(B_r, dtype=torch.float32, device=device)
                mask_sp = sp_learner_alive.reshape(3 * B_s).to(torch.float32)
                buf_mask[t] = torch.cat([mask_r, mask_sp], dim=0)

                # Step sim_rob
                ev_r = sim_rob.step(st_l[:B_r], th_l[:B_r], bo_l[:B_r], control_all=False)
                ep_steps_r += 1
                rew_r = compute_step_reward(ev_r, sim_rob.rank, 4, False, 4, rank_table)
                fin_r = ev_r["just_finished"][:, 4]
                to_r = ep_steps_r >= max_ep_steps
                done_r = fin_r | to_r
                rew_r = rew_r - 4.0 * (to_r & (~fin_r)).to(torch.float32)

                # Step sim_sp (all 6 boats controlled by policies)
                st_sp_6 = torch.empty((B_s, 6), dtype=torch.float32, device=device)
                th_sp_6 = torch.empty((B_s, 6), dtype=torch.float32, device=device)
                bo_sp_6 = torch.empty((B_s, 6), dtype=torch.bool, device=device)
                st_sp_6[:, learner_slots] = st_l[B_r:].reshape(B_s, 3)
                th_sp_6[:, learner_slots] = th_l[B_r:].reshape(B_s, 3)
                bo_sp_6[:, learner_slots] = bo_l[B_r:].reshape(B_s, 3)
                st_sp_6[:, opp_slots] = st_o.reshape(B_s, 3)
                th_sp_6[:, opp_slots] = th_o.reshape(B_s, 3)
                bo_sp_6[:, opp_slots] = bo_o.reshape(B_s, 3)

                ev_s = sim_sp.step(st_sp_6, th_sp_6, bo_sp_6, control_all=True)
                ep_steps_s += 1
                rew_sp = compute_step_reward(ev_s, sim_sp.rank, learner_slots, False, 4, rank_table)  # [B_s, 3]
                fin_sp = ev_s["just_finished"][:, learner_slots]  # [B_s, 3]
                to_s = (ep_steps_s >= max_ep_steps).unsqueeze(1).expand(B_s, 3)
                done_sp = (fin_sp | to_s) & sp_learner_alive
                dnf_sp = to_s & sp_learner_alive & (~fin_sp)
                rew_sp = torch.where(sp_learner_alive, rew_sp - 4.0 * dnf_sp.to(torch.float32), torch.zeros_like(rew_sp))
                sp_learner_alive = sp_learner_alive & (~done_sp)

                buf_rew[t] = torch.cat([rew_r, rew_sp.reshape(3 * B_s)], dim=0)
                buf_done[t] = torch.cat([done_r.to(torch.float32), done_sp.reshape(3 * B_s).to(torch.float32)], dim=0)

                # Reset completed sim_rob envs
                if done_r.any():
                    d_ids = torch.nonzero(done_r, as_tuple=False).squeeze(-1)
                    recent_rob_wins.extend((fin_r[d_ids] & (sim_rob.rank[d_ids, 4] == 1)).float().cpu().tolist())
                    f_ids = d_ids[fin_r[d_ids]]
                    if f_ids.numel() > 0:
                        recent_rob_fin.extend(sim_rob.fin[f_ids, 4].cpu().tolist())
                    c_f = sim_rob.in_cut_flags[d_ids, 4].float().mean(dim=-1).cpu()
                    for row in c_f.tolist():
                        recent_rob_cuts.append((row[0], row[1], row[2]))
                    if len(recent_rob_wins) > 512:
                        recent_rob_wins = recent_rob_wins[-512:]
                        recent_rob_fin = recent_rob_fin[-512:]
                        recent_rob_cuts = recent_rob_cuts[-512:]
                    ep_steps_r[d_ids] = 0
                    sim_rob.reset(
                        d_ids,
                        boat_types=torch.randint(0, 3, (d_ids.numel(),), device=device),
                        paces=torch.full((d_ids.numel(),), 2, dtype=torch.long, device=device),
                        skill_jitter=0.02,
                    )

                # Reset sim_sp envs where all 3 learners finished or timed out
                sp_env_done = (~sp_learner_alive).all(dim=1)
                if sp_env_done.any():
                    s_ids = torch.nonzero(sp_env_done, as_tuple=False).squeeze(-1)
                    ep_steps_s[s_ids] = 0
                    sp_learner_alive[s_ids] = True
                    sim_sp.reset(
                        s_ids,
                        boat_types=torch.randint(0, 3, (s_ids.numel(),), device=device),
                        all_rl_fair=True,
                    )

                obs_r_raw, priv_r_raw = sim_rob.get_obs(slots=[4])
                obs_r, priv_r = obs_r_raw[:, 0, :], priv_r_raw[:, 0, :]
                obs_s_all, priv_s_all = sim_sp.get_obs(slots=None)

            # Bootstrap GAE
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
            buf_obs.reshape(-1, OBS_DIM),
            buf_priv.reshape(-1, PRIV_DIM),
            buf_z.reshape(-1, 2),
            buf_bo.reshape(-1),
            buf_logp.reshape(-1),
            adv.reshape(-1),
            ret.reshape(-1),
            buf_val.reshape(-1),
            buf_mask.reshape(-1),
            epochs=4,
            num_minibatches=8,
            ent_coef=ent_now,
        )

        done_steps += T * L_tot
        tot_steps = global_steps_offset + done_steps
        upd_dt = time.perf_counter() - t_upd
        sps = (T * L_tot) / max(1e-6, upd_dt)

        if upd % 10 == 0 or upd == 1 or upd == num_updates:
            std_st = math.exp(float(torch.clamp(policy.log_std[0], -2.5, 0.2).item()))
            std_th = math.exp(float(torch.clamp(policy.log_std[1], -2.5, 0.2).item()))
            wr = 100.0 * sum(recent_rob_wins[-256:]) / max(1, len(recent_rob_wins[-256:])) if recent_rob_wins else 0.0
            ft = sum(recent_rob_fin[-128:]) / max(1, len(recent_rob_fin[-128:])) if recent_rob_fin else 999.0
            cut_str = ""
            if recent_rob_cuts:
                rc = recent_rob_cuts[-256:]
                c1 = 100.0 * sum(x[0] for x in rc) / len(rc)
                c2 = 100.0 * sum(x[1] for x in rc) / len(rc)
                c3 = 100.0 * sum(x[2] for x in rc) / len(rc)
                cut_str = f" cut={c1:2.0f}/{c2:2.0f}/{c3:2.0f}%"
            print(
                f"S4 upd {upd:4d}/{num_updates} | steps={tot_steps/1e6:6.2f}M | sps={sps:7,.0f} | "
                f"pool={len(league_pool)} win={wr:4.1f}% fin={ft:6.2f}s{cut_str} | "
                f"vl={stats['v_loss']:.4f} ent={stats['ent']:.2f} kl={stats['kl']:.4f} std=({std_st:.2f},{std_th:.2f})",
                flush=True,
            )

        if (not skip_eval) and (done_steps >= next_eval or upd == num_updates):
            next_eval += eval_every_steps
            ev_sum = evaluate_policy(policy, course, n_seeds=12, verbose=True)
            score = ev_sum["fierce_win_rate"] * 2.0 - ev_sum["fierce_race_time"]
            rec = {
                "stage": 4,
                "steps": tot_steps,
                "fierce_win_rate": ev_sum["fierce_win_rate"],
                "fierce_race_time": ev_sum["fierce_race_time"],
                "fierce_best_lap": ev_sum["fierce_best_lap"],
                "cut_l1": ev_sum["cut_l1"],
                "cut_l2": ev_sum["cut_l2"],
                "cut_l3": ev_sum["cut_l3"],
                "rescues": ev_sum["rescues"],
                "elapsed_s": time.perf_counter() - t_stage_start,
            }
            history.append(rec)
            save_checkpoint(ckpt_dir / "latest.pt", policy, 4, tot_steps, rec)
            if score > best_score[0]:
                best_score[0] = score
                save_checkpoint(ckpt_dir / "best.pt", policy, 4, tot_steps, rec)
                print(f"  >>> New BEST checkpoint! score={score:.2f} (Fierce Win={ev_sum['fierce_win_rate']:.1f}%, Time={ev_sum['fierce_race_time']:.2f}s)", flush=True)

    save_checkpoint(ckpt_dir / "stage4.pt", policy, 4, global_steps_offset + done_steps, history[-1] if history else {})
    return global_steps_offset + done_steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--s1-steps", type=int, default=30_000_000)
    parser.add_argument("--s2-steps", type=int, default=25_000_000)
    parser.add_argument("--s3-steps", type=int, default=35_000_000)
    parser.add_argument("--s4-steps", type=int, default=60_000_000)
    parser.add_argument("--start-stage", type=int, default=1)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--ckpt-dir", type=str, default=str(ROOT / "checkpoints"))
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    course = CourseData(str(ROOT / "data"), device=device)

    policy = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=args.hidden).to(device)
    global_steps = 0
    best_score = [-1e9]
    history: list[dict] = []
    ckpt_dir = Path(args.ckpt_dir)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        global_steps = int(ckpt.get("total_steps", 0))
        print(f"Resumed from {args.resume} (stage={ckpt.get('stage')}, steps={global_steps:,})")

    t0 = time.perf_counter()

    if args.start_stage <= 1 and args.s1_steps > 0:
        global_steps = run_stage_single_sim(
            1, policy, course,
            num_envs=args.num_envs, stage_steps=args.s1_steps, rollout_steps=args.rollout_steps,
            lr_start=3e-4, lr_end=1.5e-4, ent_start=0.012, ent_end=0.005,
            gamma=0.996, gae_lambda=0.95, eval_every_steps=args.s1_steps + 1,
            ckpt_dir=ckpt_dir, global_steps_offset=global_steps, best_score=best_score, history=history,
            skip_eval=args.skip_eval,
        )

    if args.start_stage <= 2 and args.s2_steps > 0:
        global_steps = run_stage_single_sim(
            2, policy, course,
            num_envs=args.num_envs, stage_steps=args.s2_steps, rollout_steps=args.rollout_steps,
            lr_start=2e-4, lr_end=1e-4, ent_start=0.006, ent_end=0.003,
            gamma=0.996, gae_lambda=0.95, eval_every_steps=args.s2_steps + 1,
            ckpt_dir=ckpt_dir, global_steps_offset=global_steps, best_score=best_score, history=history,
            skip_eval=args.skip_eval,
        )

    if args.start_stage <= 3 and args.s3_steps > 0:
        global_steps = run_stage_single_sim(
            3, policy, course,
            num_envs=args.num_envs, stage_steps=args.s3_steps, rollout_steps=args.rollout_steps,
            lr_start=1.5e-4, lr_end=5e-5, ent_start=0.004, ent_end=0.0015,
            gamma=0.996, gae_lambda=0.95, eval_every_steps=max(1, args.s3_steps // 2),
            ckpt_dir=ckpt_dir, global_steps_offset=global_steps, best_score=best_score, history=history,
            skip_eval=args.skip_eval, critic_warmup_updates=2,
        )

    if args.start_stage <= 4 and args.s4_steps > 0:
        s4_rob = max(1, (args.num_envs * 3) // 8)
        s4_sp = max(1, (args.num_envs * 3) // 8)
        global_steps = run_stage4_league(
            policy, course,
            num_envs_robot=s4_rob,
            num_envs_selfplay=s4_sp,
            stage_steps=args.s4_steps, rollout_steps=args.rollout_steps,
            lr_start=1e-4, lr_end=1.5e-5, ent_start=0.002, ent_end=0.0005,
            gamma=0.996, gae_lambda=0.95, eval_every_steps=max(1, args.s4_steps // 2),
            ckpt_dir=ckpt_dir, global_steps_offset=global_steps, best_score=best_score, history=history,
            skip_eval=args.skip_eval,
        )

    with open(ckpt_dir / "train_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTRAINING COMPLETE in {(time.perf_counter() - t0)/60:.1f} min | Total steps: {global_steps:,}")
    best_path = ckpt_dir / "best.pt"
    if (not args.skip_eval) and best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        summary = evaluate_policy(policy, course, n_seeds=24, verbose=False)
        print_full_table(summary)


if __name__ == "__main__":
    main()
