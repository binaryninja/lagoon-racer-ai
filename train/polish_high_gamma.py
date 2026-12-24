"""
Option B: High-Gamma (gamma=0.9985) Full-Network PPO Polish initialized from Option A's WSP winner.

Key design choices to preserve & amplify Option A's WSP circuit gains:
  1. Raises discount factor from 0.996 -> 0.9985 (~33s effective horizon at 20 Hz, spanning >1 full lap)
     so banking fuel 2-3 seconds before Lap-2 cuts is strongly value-optimal.
  2. Runs 4 critic-only warmup updates first so the critic adapts cleanly to the higher gamma value scale
     and the Option A WSP-edited actor before moving a single actor gradient.
  3. Preserves gentle exploration std (~0.38) and small cosine LR (8e-5 -> 1e-5) so all 99,843 weights
     smoothly coordinate nonlinear drift entries around the newly injected WSP circuits.
  4. Strict monotonic gate: backs up Option A's checkpoint and only overwrites best.pt if it strictly
     improves the full 3-hull x 3-pace Fierce benchmark.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import torch

sys.path.insert(0, str(ROOT / "env"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from sim_torch import CourseData, OBS_DIM, PRIV_DIM
from networks import LagoonActorCritic
from benchmark import evaluate_policy, print_full_table
from ppo import run_stage_single_sim, run_stage4_league, save_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=str(ROOT / "checkpoints/best.pt"))
    parser.add_argument("--ckpt-dir", type=str, default=str(ROOT / "checkpoints"))
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--rollout-steps", type=int, default=96)
    parser.add_argument("--b1-steps", type=int, default=25_000_000)
    parser.add_argument("--b2-steps", type=int, default=35_000_000)
    parser.add_argument("--gamma", type=float, default=0.9985)
    parser.add_argument("--gae-lambda", type=float, default=0.97)
    args = parser.parse_args()

    torch.manual_seed(2027)
    torch.cuda.manual_seed(2027)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    course = CourseData(str(ROOT / "data"), device=device)

    ckpt_dir = Path(args.ckpt_dir)
    resume_path = Path(args.resume)
    backup_path = ckpt_dir / "best_after_wsp.pt"
    shutil.copy2(resume_path, backup_path)
    print(f"Backed up Option A checkpoint -> {backup_path}")

    ckpt = torch.load(resume_path, map_location=device, weights_only=False)
    policy = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=ckpt.get("hidden", 256)).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])

    # Keep exploration tight & controlled around the WSP solution (std ~ 0.37)
    with torch.no_grad():
        policy.log_std.copy_(torch.tensor([-1.0, -0.9], dtype=torch.float32, device=device))

    global_steps = int(ckpt.get("total_steps", 0))
    prev_m = ckpt.get("metrics", {})
    prev_score = float(prev_m.get("fierce_win_rate", 100.0)) * 2.0 - float(prev_m.get("fierce_race_time", 76.37))
    best_score = [prev_score]
    history: list[dict] = []
    print(f"Loaded {resume_path} | baseline score={prev_score:.2f} (Fierce {prev_m.get('fierce_race_time', 0):.2f}s) | gamma={args.gamma}, lam={args.gae_lambda}")

    t0 = time.perf_counter()

    # Phase B1: Solo 3-lap dynamic-tide high-gamma polish (4 critic-warmup updates first!)
    if args.b1_steps > 0:
        global_steps = run_stage_single_sim(
            2, policy, course,
            num_envs=args.num_envs, stage_steps=args.b1_steps, rollout_steps=args.rollout_steps,
            lr_start=8e-5, lr_end=3e-5, ent_start=0.002, ent_end=0.0008,
            gamma=args.gamma, gae_lambda=args.gae_lambda,
            eval_every_steps=args.b1_steps + 1,
            ckpt_dir=ckpt_dir, global_steps_offset=global_steps,
            best_score=best_score, history=history,
            critic_warmup_updates=4,
        )

    # Phase B2: 6-boat Fierce + League Self-Play high-gamma polish
    if args.b2_steps > 0:
        s4_rob = (args.num_envs * 3) // 8
        s4_sp = (args.num_envs * 3) // 8
        global_steps = run_stage4_league(
            policy, course,
            num_envs_robot=s4_rob, num_envs_selfplay=s4_sp,
            stage_steps=args.b2_steps, rollout_steps=args.rollout_steps,
            lr_start=5e-5, lr_end=1e-5, ent_start=0.001, ent_end=0.0003,
            gamma=args.gamma, gae_lambda=args.gae_lambda,
            eval_every_steps=max(1, args.b2_steps // 2),
            ckpt_dir=ckpt_dir, global_steps_offset=global_steps,
            best_score=best_score, history=history,
        )

    with open(ckpt_dir / "polish_high_gamma_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nOPTION B HIGH-GAMMA POLISH COMPLETE in {(time.perf_counter()-t0)/60:.1f} min | Total steps: {global_steps:,}")
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    policy.load_state_dict(best_ckpt["model_state_dict"])
    summary = evaluate_policy(policy, course, n_seeds=24, verbose=False)
    print_full_table(summary)


if __name__ == "__main__":
    main()
