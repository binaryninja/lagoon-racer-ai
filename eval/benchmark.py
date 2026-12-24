"""
Ultra-fast GPU-batched evaluation harness backed by LagoonCudaSim (~2s for 216 full races!).
Supports arbitrary control rates (frame_skip=2 for 60 Hz, 6 for 20 Hz) and either a single
shared policy or 3 per-hull specialist policies {0: skip_pol, 1: marl_pol, 2: barr_pol}.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import torch

sys.path.insert(0, str(ROOT / "env"))
sys.path.insert(0, str(ROOT / "train"))

from sim_torch import CourseData, LagoonSim, OBS_DIM, PRIV_DIM
from sim_cuda import LagoonCudaSim
from networks import LagoonActorCritic

HULL_NAMES = ["Skipjack", "Marlin", "Barracuda"]
PACE_NAMES = ["Easygoing", "Even", "Fierce"]


@torch.no_grad()
def evaluate_policy(
    policy: LagoonActorCritic | dict[int, LagoonActorCritic],
    course: CourseData,
    n_seeds: int = 24,
    frame_skip: int = 6,
    max_sec: float = 125.0,
    deterministic: bool = True,
    verbose: bool = True,
) -> dict:
    device = course.device
    is_multi = isinstance(policy, dict)
    if is_multi:
        for p in policy.values():
            p.eval()
    else:
        policy.eval()

    hull_ids = []
    pace_ids = []
    for h in range(3):
        for p in range(3):
            hull_ids.extend([h] * n_seeds)
            pace_ids.extend([p] * n_seeds)
    B = len(hull_ids)
    bt_t = torch.tensor(hull_ids, dtype=torch.long, device=device)
    pa_t = torch.tensor(pace_ids, dtype=torch.long, device=device)

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(2026)
    if device.type == "cuda":
        torch.cuda.manual_seed(2026)

    SimCls = LagoonCudaSim if device.type == "cuda" else LagoonSim
    sim = SimCls(course, num_envs=B, num_boats=6, frame_skip=frame_skip, device=device)
    sim.reset(boat_types=bt_t, paces=pa_t)

    p_slot = sim.player_slot
    max_steps = int(max_sec * 120.0 / frame_skip)
    min_check_step = int(68.0 * 120.0 / frame_skip)

    prev_st = torch.zeros(B, device=device)
    st_tv_sum = torch.zeros(B, device=device)
    boost_steps = torch.zeros(B, device=device)
    active_steps = torch.zeros(B, device=device)

    # Precompute hull slices if multi-specialist
    hull_slices = [slice(h * 3 * n_seeds, (h + 1) * 3 * n_seeds) for h in range(3)]
    st_all = torch.empty(B, dtype=torch.float32, device=device)
    th_all = torch.empty(B, dtype=torch.float32, device=device)
    bo_all = torch.empty(B, dtype=torch.bool, device=device)

    for step_i in range(max_steps):
        obs, _ = sim.get_obs(slots=[p_slot])
        obs_p = obs[:, 0, :]
        if is_multi:
            for h in range(3):
                sl = hull_slices[h]
                st_h, th_h, bo_h, *_ = policy[h].get_action_and_value(obs_p[sl], deterministic=deterministic)
                st_all[sl] = st_h
                th_all[sl] = th_h
                bo_all[sl] = bo_h
            st, th, bo = st_all, th_all, bo_all
        else:
            st, th, bo, *_ = policy.get_action_and_value(obs_p, deterministic=deterministic)

        not_fin = sim.fin[:, p_slot] == 0.0
        st_tv_sum += torch.where(not_fin, torch.abs(st - prev_st), torch.zeros_like(st))
        prev_st = st.clone()
        boost_steps += (not_fin & bo & (sim.fuel[:, p_slot] > 0.0)).to(torch.float32)
        active_steps += not_fin.to(torch.float32)

        sim.step(st, th, bo, control_all=False)
        if step_i >= min_check_step and step_i % 50 == 0:
            if (sim.fin[:, p_slot] > 0.0).all():
                break

    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)

    fin_t = sim.fin[:, p_slot]
    finished = fin_t > 0.0
    ranks = sim.rank[:, p_slot].to(torch.float32)
    wins = finished & (sim.rank[:, p_slot] == 1)
    best_laps = sim.best_lap[:, p_slot]
    cuts = sim.in_cut_flags[:, p_slot, :, :].to(torch.float32)
    rescues = sim.total_rescues[:, p_slot].to(torch.float32)
    buoy_hits = sim.total_buoy_hits[:, p_slot].to(torch.float32)
    ground_sec = sim.total_ground_ticks[:, p_slot].to(torch.float32) / 120.0
    st_tv = st_tv_sum / torch.clamp(active_steps, min=1.0)
    boost_pct = 100.0 * boost_steps / torch.clamp(active_steps, min=1.0)

    breakdown = {}
    idx = 0
    for h in range(3):
        for p in range(3):
            sl = slice(idx, idx + n_seeds)
            idx += n_seeds
            f_m = finished[sl]
            ft = fin_t[sl]
            bl = best_laps[sl]
            breakdown[(HULL_NAMES[h], PACE_NAMES[p])] = {
                "win_rate": 100.0 * wins[sl].float().mean().item(),
                "finish_rate": 100.0 * f_m.float().mean().item(),
                "mean_rank": ranks[sl].mean().item(),
                "race_time": ft[f_m].mean().item() if f_m.any() else 999.0,
                "best_lap": bl[bl < 900].mean().item() if (bl < 900).any() else 999.0,
                "cut_l1": 100.0 * cuts[sl, 0, :].mean().item(),
                "cut_l2": 100.0 * cuts[sl, 1, :].mean().item(),
                "cut_l3": 100.0 * cuts[sl, 2, :].mean().item(),
                "rescues": rescues[sl].mean().item(),
                "buoys": buoy_hits[sl].mean().item(),
                "ground_s": ground_sec[sl].mean().item(),
                "boost_pct": boost_pct[sl].mean().item(),
                "st_tv": st_tv[sl].mean().item(),
            }

    fierce_mask = pa_t == 2
    ff = finished & fierce_mask
    summary = {
        "frame_skip": frame_skip,
        "hz": int(round(120 / frame_skip)),
        "overall_win_rate": 100.0 * wins.float().mean().item(),
        "fierce_win_rate": 100.0 * wins[fierce_mask].float().mean().item(),
        "fierce_mean_rank": ranks[fierce_mask].mean().item(),
        "fierce_race_time": fin_t[ff].mean().item() if ff.any() else 999.0,
        "fierce_best_lap": best_laps[fierce_mask & (best_laps < 900)].mean().item() if (fierce_mask & (best_laps < 900)).any() else 999.0,
        "overall_race_time": fin_t[finished].mean().item() if finished.any() else 999.0,
        "overall_best_lap": best_laps[best_laps < 900].mean().item() if (best_laps < 900).any() else 999.0,
        "cut_l1": 100.0 * cuts[:, 0, :].mean().item(),
        "cut_l2": 100.0 * cuts[:, 1, :].mean().item(),
        "cut_l3": 100.0 * cuts[:, 2, :].mean().item(),
        "rescues": rescues.mean().item(),
        "buoys": buoy_hits.mean().item(),
        "ground_s": ground_sec.mean().item(),
        "boost_pct": boost_pct.mean().item(),
        "st_tv": st_tv.mean().item(),
        "breakdown": breakdown,
    }

    if verbose:
        print(
            f"[EVAL {summary['hz']}Hz] Fierce Win={summary['fierce_win_rate']:5.1f}% | Rank={summary['fierce_mean_rank']:.2f} | "
            f"Time={summary['fierce_race_time']:6.2f}s | BestLap={summary['fierce_best_lap']:5.2f}s | "
            f"Cuts(L1/L2/L3)={summary['cut_l1']:4.0f}%/{summary['cut_l2']:4.0f}%/{summary['cut_l3']:3.0f}% | "
            f"Resc={summary['rescues']:.2f} Grd={summary['ground_s']:.2f}s Buoy={summary['buoys']:.1f} "
            f"Boost={summary['boost_pct']:.0f}% TV={summary['st_tv']:.3f}",
            flush=True,
        )
    return summary


def print_full_table(summary: dict):
    print("\n" + "=" * 116)
    print(f"{'Hull':<10} {'Pace':<10} | {'Win%':>6} {'Rank':>5} {'Time':>7} {'BestLp':>7} | {'Cut L1':>6} {'Cut L2':>6} {'Cut L3':>6} | {'Resc':>5} {'Grd(s)':>6} {'Buoy':>5} {'Bo%':>4} {'TV':>5}")
    print("-" * 116)
    for (hull, pace), e in summary["breakdown"].items():
        print(
            f"{hull:<10} {pace:<10} | {e['win_rate']:5.1f}% {e['mean_rank']:5.2f} {e['race_time']:6.2f}s {e['best_lap']:6.2f}s | "
            f"{e['cut_l1']:5.1f}% {e['cut_l2']:5.1f}% {e['cut_l3']:5.1f}% | "
            f"{e['rescues']:5.2f} {e['ground_s']:6.2f} {e['buoys']:5.1f} {e['boost_pct']:3.0f}% {e['st_tv']:5.3f}"
        )
    print("=" * 116)
    print(
        f"OVERALL ({summary['hz']}Hz): Win={summary['overall_win_rate']:.1f}% | Fierce Win={summary['fierce_win_rate']:.1f}% "
        f"(Time={summary['fierce_race_time']:.2f}s, BestLap={summary['fierce_best_lap']:.2f}s vs Fierce AI 100.33s / 32.78s)"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--frame-skip", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    course = CourseData(str(ROOT / "data"), device=device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    fs = args.frame_skip if args.frame_skip > 0 else int(ckpt.get("frame_skip", 6))

    if "specialists" in ckpt:
        pols = {}
        for h in range(3):
            p = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=ckpt["hidden"]).to(device)
            p.load_state_dict(ckpt["specialists"][h])
            pols[h] = p
        summary = evaluate_policy(pols, course, n_seeds=args.seeds, frame_skip=fs, verbose=False)
    else:
        policy = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=ckpt.get("hidden", 256)).to(device)
        policy.load_state_dict(ckpt["model_state_dict"])
        summary = evaluate_policy(policy, course, n_seeds=args.seeds, frame_skip=fs, verbose=False)
    print_full_table(summary)


if __name__ == "__main__":
    main()
