"""
Cut-Discovery & Lap-2 Boost-Skim Fine-Tuning Loop (resumes from best.pt).

3 focused phases (~10-12 min on RTX 5090):
  Phase A (25M steps): Solo short-horizon (12s) cut-entrance exploration curriculum.
      65% of resets spawn 4..22 spline steps ahead of Cut 0, 1, or 2 at High/Mid/Low tide
      with fuel in [0.35, 1.0] + temporary wet-cut curiosity (+0.5) so the policy discovers
      all 3 Lap-1 cuts AND Lap-2 mid-tide boost-planing across Cuts 0, 1, 2.
  Phase B (25M steps): Solo full 3-lap dynamic-tide time trial with PURE race reward
      (wet-cut curiosity = 0.0) -> propagates Lap-2 cut value backward so the policy
      learns to budget ~0.25-0.35 boost fuel entering each Lap-2 cut!
  Phase C (35M steps): 6-boat Fierce + League Self-Play polish with PURE race reward ->
      locks in pack-racing dominance & faster lap times while guarding best.pt strictly.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import torch

sys.path.insert(0, str(ROOT / "env"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from sim_torch import CourseData, LagoonSim, OBS_DIM, PRIV_DIM
from networks import LagoonActorCritic
from benchmark import evaluate_policy, print_full_table
from ppo import (
    RANK_BONUSES,
    compute_step_reward,
    ppo_update,
    run_stage4_league,
    save_checkpoint,
)


def run_cut_phase_a(
    policy: LagoonActorCritic,
    course: CourseData,
    *,
    num_envs: int,
    stage_steps: int,
    rollout_steps: int,
    wet_cut_bonus: float,
    ckpt_dir: Path,
    global_steps_offset: int,
    best_score: list[float],
    history: list[dict],
) -> int:
    """Phase A: Solo cut-entrance exploration curriculum (12s episodes, 65% cut spawns)."""
    device = course.device
    max_ep_steps = 240  # 12s @ 20 Hz
    rank_table = torch.tensor(RANK_BONUSES, dtype=torch.float32, device=device)

    # Gently re-open action exploration std so policy discovers sharp cut entries & boost saves
    with torch.no_grad():
        policy.log_std.copy_(torch.tensor([-0.55, -0.55], dtype=torch.float32, device=device))

    sim = LagoonSim(course, num_envs=num_envs, num_boats=1, frame_skip=6, device=device)
    sim.no_finish = True
    sim.reset(
        boat_types=torch.randint(0, 3, (num_envs,), device=device),
        random_spawn=True,
        random_tide=True,
        cut_spawn_prob=0.65,
    )

    ep_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
    ep_ret = torch.zeros(num_envs, dtype=torch.float32, device=device)
    recent_ret: list[float] = []
    recent_cuts_by_tide = {0: [], 1: [], 2: []}  # 0=high, 1=mid, 2=low

    optimizer = torch.optim.Adam(policy.parameters(), lr=2.5e-4, eps=1e-5)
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

    obs_raw, priv_raw = sim.get_obs(slots=[0])
    obs, priv = obs_raw[:, 0, :], priv_raw[:, 0, :]

    num_updates = max(1, stage_steps // (T * B))
    gamma, gae_lambda = 0.996, 0.95
    done_steps = 0
    t0 = time.perf_counter()

    print(f"\n{'='*90}\nPHASE A (CUT-DISCOVERY CURRICULUM) | envs={B} updates={num_updates} steps={num_updates*T*B:,} wet_bonus={wet_cut_bonus}\n{'='*90}")

    for upd in range(1, num_updates + 1):
        frac = (upd - 1) / max(1, num_updates - 1)
        lr_now = 1.2e-4 + 0.5 * (2.5e-4 - 1.2e-4) * (1.0 + math.cos(math.pi * frac))
        ent_now = 0.008 + (0.004 - 0.008) * frac
        # Anneal temporary curiosity bonus down toward 0 in last 30% of Phase A
        bonus_now = wet_cut_bonus * max(0.0, 1.0 - max(0.0, frac - 0.5) / 0.5)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        t_u = time.perf_counter()
        policy.eval()
        with torch.no_grad():
            for t in range(T):
                policy.obs_rms.update(obs, active_end=106)
                st, th, bo, raw_z, bo_act, logp, _, val = policy.get_action_and_value(obs, priv)

                buf_obs[t] = obs
                buf_priv[t] = priv
                buf_z[t] = raw_z
                buf_bo[t] = bo_act
                buf_logp[t] = logp
                buf_val[t] = val

                ev = sim.step(st, th, bo, control_all=False)
                ep_steps += 1
                rew = compute_step_reward(ev, sim.rank, 0, True, 1, rank_table)
                rew = rew + bonus_now * ev["wet_cut_crossed"][:, 0]

                timed_out = ep_steps >= max_ep_steps
                ep_ret += rew

                next_obs_raw, next_priv_raw = sim.get_obs(slots=[0])
                next_obs, next_priv = next_obs_raw[:, 0, :], next_priv_raw[:, 0, :]

                if timed_out.any():
                    boot_v = policy.get_value(next_obs[timed_out], next_priv[timed_out])
                    rew[timed_out] = rew[timed_out] + gamma * boot_v

                buf_rew[t] = rew
                buf_done[t] = timed_out.to(torch.float32)

                if timed_out.any():
                    d_ids = torch.nonzero(timed_out, as_tuple=False).squeeze(-1)
                    recent_ret.extend(ep_ret[d_ids].cpu().tolist())
                    # Track cut crossing rate by tide bucket
                    tides_d = sim.tide[d_ids].cpu()
                    any_cut = sim.in_cut_flags[d_ids, 0].any(dim=-1).any(dim=-1).float().cpu()
                    for td, ac in zip(tides_d.tolist(), any_cut.tolist()):
                        bkt = 0 if td > 0.25 else (1 if td > 0.08 else 2)
                        recent_cuts_by_tide[bkt].append(ac)
                    if len(recent_ret) > 1024:
                        recent_ret = recent_ret[-1024:]
                    for k in (0, 1, 2):
                        if len(recent_cuts_by_tide[k]) > 512:
                            recent_cuts_by_tide[k] = recent_cuts_by_tide[k][-512:]

                    ep_steps[d_ids] = 0
                    ep_ret[d_ids] = 0.0
                    sim.reset(
                        d_ids,
                        boat_types=torch.randint(0, 3, (d_ids.numel(),), device=device),
                        random_spawn=True,
                        random_tide=True,
                        cut_spawn_prob=0.65,
                    )
                    rst_o, rst_p = sim.get_obs(slots=[0])
                    next_obs[d_ids] = rst_o[d_ids, 0, :]
                    next_priv[d_ids] = rst_p[d_ids, 0, :]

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
        )
        done_steps += T * B
        sps = (T * B) / max(1e-6, time.perf_counter() - t_u)
        if upd % 10 == 0 or upd == 1 or upd == num_updates:
            mr = sum(recent_ret[-256:]) / max(1, len(recent_ret[-256:])) if recent_ret else 0.0
            c_hi = 100.0 * sum(recent_cuts_by_tide[0][-256:]) / max(1, len(recent_cuts_by_tide[0][-256:]))
            c_mi = 100.0 * sum(recent_cuts_by_tide[1][-256:]) / max(1, len(recent_cuts_by_tide[1][-256:]))
            c_lo = 100.0 * sum(recent_cuts_by_tide[2][-256:]) / max(1, len(recent_cuts_by_tide[2][-256:]))
            std_st = math.exp(float(torch.clamp(policy.log_std[0], -2.5, 0.2).item()))
            std_th = math.exp(float(torch.clamp(policy.log_std[1], -2.5, 0.2).item()))
            print(
                f"PA upd {upd:3d}/{num_updates} | steps={(global_steps_offset+done_steps)/1e6:6.2f}M | sps={sps:7,.0f} | "
                f"ret={mr:5.2f} | cutHit(Hi/Mid/Lo)={c_hi:4.1f}/{c_mi:4.1f}/{c_lo:3.1f}% | "
                f"bonus={bonus_now:.2f} vl={stats['v_loss']:.4f} kl={stats['kl']:.4f} std=({std_st:.2f},{std_th:.2f})",
                flush=True,
            )

    ev_sum = evaluate_policy(policy, course, n_seeds=12, verbose=True)
    score = ev_sum["fierce_win_rate"] * 2.0 - ev_sum["fierce_race_time"]
    rec = {"stage": "FT_A", "steps": global_steps_offset + done_steps, **{k: ev_sum[k] for k in ("fierce_win_rate", "fierce_race_time", "fierce_best_lap", "cut_l1", "cut_l2", "cut_l3", "rescues")}, "elapsed_s": time.perf_counter() - t0}
    history.append(rec)
    save_checkpoint(ckpt_dir / "ft_phaseA.pt", policy, 5, global_steps_offset + done_steps, rec)
    if score > best_score[0]:
        best_score[0] = score
        save_checkpoint(ckpt_dir / "best.pt", policy, 5, global_steps_offset + done_steps, rec)
        print(f"  >>> New BEST checkpoint after Phase A! score={score:.2f} (Time={ev_sum['fierce_race_time']:.2f}s)", flush=True)
    return global_steps_offset + done_steps


def run_cut_phase_b(
    policy: LagoonActorCritic,
    course: CourseData,
    *,
    num_envs: int,
    stage_steps: int,
    rollout_steps: int,
    ckpt_dir: Path,
    global_steps_offset: int,
    best_score: list[float],
    history: list[dict],
) -> int:
    """Phase B: Full 3-lap solo dynamic-tide time trial with PURE race reward (boost-budget propagation)."""
    from ppo import run_stage_single_sim
    return run_stage_single_sim(
        2, policy, course,
        num_envs=num_envs, stage_steps=stage_steps, rollout_steps=rollout_steps,
        lr_start=1.5e-4, lr_end=5e-5, ent_start=0.004, ent_end=0.0015,
        gamma=0.996, gae_lambda=0.95, eval_every_steps=stage_steps + 1,
        ckpt_dir=ckpt_dir, global_steps_offset=global_steps_offset,
        best_score=best_score, history=history,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=str(ROOT / "checkpoints/best.pt"))
    parser.add_argument("--ckpt-dir", type=str, default=str(ROOT / "checkpoints"))
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--phase-a-steps", type=int, default=25_000_000)
    parser.add_argument("--phase-b-steps", type=int, default=25_000_000)
    parser.add_argument("--phase-c-steps", type=int, default=35_000_000)
    parser.add_argument("--wet-bonus", type=float, default=0.6)
    args = parser.parse_args()

    torch.manual_seed(1337)
    torch.cuda.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    course = CourseData(str(ROOT / "data"), device=device)

    ckpt_dir = Path(args.ckpt_dir)
    resume_path = Path(args.resume)
    backup_path = ckpt_dir / "best_pre_cut_ft.pt"
    if not backup_path.exists():
        shutil.copy2(resume_path, backup_path)
        print(f"Backed up baseline best.pt -> {backup_path}")

    ckpt = torch.load(resume_path, map_location=device, weights_only=False)
    policy = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=ckpt.get("hidden", 256)).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    global_steps = int(ckpt.get("total_steps", 0))
    prev_m = ckpt.get("metrics", {})
    prev_score = float(prev_m.get("fierce_win_rate", 100.0)) * 2.0 - float(prev_m.get("fierce_race_time", 77.74))
    best_score = [prev_score]
    history: list[dict] = []
    print(f"Loaded {resume_path} | baseline score={prev_score:.2f} (Fierce Time={prev_m.get('fierce_race_time', 0):.2f}s)")

    t0 = time.perf_counter()

    # Phase A: Cut-entrance discovery (High & Mid tide)
    global_steps = run_cut_phase_a(
        policy, course,
        num_envs=args.num_envs, stage_steps=args.phase_a_steps, rollout_steps=args.rollout_steps,
        wet_cut_bonus=args.wet_bonus, ckpt_dir=ckpt_dir, global_steps_offset=global_steps,
        best_score=best_score, history=history,
    )

    # Phase B: Full 3-lap dynamic-tide boost budgeting (pure race reward!)
    global_steps = run_cut_phase_b(
        policy, course,
        num_envs=args.num_envs, stage_steps=args.phase_b_steps, rollout_steps=args.rollout_steps,
        ckpt_dir=ckpt_dir, global_steps_offset=global_steps,
        best_score=best_score, history=history,
    )

    # Phase C: 6-boat Fierce + League Self-Play polish (pure race reward!)
    s4_rob = (args.num_envs * 3) // 8
    s4_sp = (args.num_envs * 3) // 8
    global_steps = run_stage4_league(
        policy, course,
        num_envs_robot=s4_rob, num_envs_selfplay=s4_sp,
        stage_steps=args.phase_c_steps, rollout_steps=args.rollout_steps,
        lr_start=8e-5, lr_end=1e-5, ent_start=0.002, ent_end=0.0005,
        gamma=0.996, gae_lambda=0.95, eval_every_steps=max(1, args.phase_c_steps // 2),
        ckpt_dir=ckpt_dir, global_steps_offset=global_steps,
        best_score=best_score, history=history,
    )

    with open(ckpt_dir / "finetune_cuts_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nCUT FINE-TUNE COMPLETE in {(time.perf_counter() - t0)/60:.1f} min | Total steps: {global_steps:,}")
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    policy.load_state_dict(best_ckpt["model_state_dict"])
    summary = evaluate_policy(policy, course, n_seeds=24, verbose=False)
    print_full_table(summary)


if __name__ == "__main__":
    main()
