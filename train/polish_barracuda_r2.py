"""
Round-2 Cross-Transfer LoRA-WSP Specialization for Barracuda (Hull 2).
Starts from Skipjack's Round-1 specialist (which already unlocks L1=[100,100,100] + L2=[0,100,100]
and a 23.85s lap zero-shot on Barracuda!) and specializes its 20 WSP registers + Rank-4 PCA-LoRA
for Barracuda's low-grip, high-top-speed hull (v=420, turn=2.25, grip=3.0) over 45 solo + 35 Fierce
race generations (40,960 full 3-lap races in ~2.5 min).
Strictly accepts ONLY if it beats the current 73.18s Barracuda specialist with 100% win & 0 rescues
across ALL 3 paces (Easygoing, Even, Fierce; 72 held-out races)!
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import torch

sys.path.insert(0, str(ROOT / "env"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "train"))

from sim_torch import CourseData, OBS_DIM, PRIV_DIM
from sim_cuda import LagoonCudaSim
from networks import LagoonActorCritic
from benchmark import evaluate_policy, print_full_table
from wsp_lora_specialists import audit_hull_neurons_and_pca, FoldableLoRAWSPSubspace, eval_hull_pop
from wsp_cmaes import SepCMAES


def eval_barracuda_all_paces(pol: LagoonActorCritic, course: CourseData, frame_skip: int = 2, n_seeds: int = 24):
    dev = course.device
    res = {}
    for p, pname in [(0, "Easy"), (1, "Even"), (2, "Fierce")]:
        torch.manual_seed(7777 + p); torch.cuda.manual_seed(7777 + p)
        s = LagoonCudaSim(course, num_envs=n_seeds, num_boats=6, frame_skip=frame_skip, device=dev)
        s.reset(boat_types=torch.full((n_seeds,), 2, dtype=torch.long, device=dev), paces=torch.full((n_seeds,), p, dtype=torch.long, device=dev))
        for si in range(int(95.0 * 120.0 / frame_skip)):
            o, _ = s.get_obs(slots=[4])
            with torch.no_grad():
                st, th, bo, *_ = pol.get_action_and_value(o[:, 0, :], deterministic=True)
            s.step(st, th, bo, control_all=False)
            if si > int(62.0 * 120.0 / frame_skip) and si % 50 == 0 and (s.fin[:, 4] > 0).all():
                break
        fin = s.fin[:, 4]; ok = fin > 0
        wr = 100.0 * (ok & (s.rank[:, 4] == 1)).float().mean().item()
        tm = fin[ok].mean().item() if ok.any() else 999.0
        bl = s.best_lap[ok, 4].mean().item() if ok.any() else 999.0
        resc = s.total_rescues[:, 4].float().mean().item()
        grd = s.total_ground_ticks[:, 4].float().mean().item() / 120.0
        c = s.in_cut_flags[:, 4].float().mean(dim=0)
        res[pname] = {"wr": wr, "tm": tm, "bl": bl, "resc": resc, "grd": grd, "l1": c[0].mean().item()*100, "l2": c[1].mean().item()*100}
    return res


def main():
    dev = "cuda"
    course = CourseData(str(ROOT / "data"), device=dev)
    spec_path = ROOT / "checkpoints_60hz/specialists_best.pt"
    ckpt = torch.load(spec_path, map_location=dev, weights_only=False)
    hidden = int(ckpt["hidden"])
    frame_skip = int(ckpt["frame_skip"])

    cur_barr = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=hidden).to(dev)
    cur_barr.load_state_dict(ckpt["specialists"][2]); cur_barr.eval()

    # Cross-transfer seed: Skipjack specialist (which already unlocks L1=3/3 & L2=2/3!)
    seed_pol = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=hidden).to(dev)
    seed_pol.load_state_dict(ckpt["specialists"][0]); seed_pol.eval()

    print("Cross-transfer Round-2 Barracuda specialization from Skipjack-spec (5 cuts, 23.85s lap)...", flush=True)
    # Audit seed_pol on Barracuda: automatically picks 20 NEW free zero-impact neurons from the 236 remaining in 256..511!
    low_fc1, low_fc2, act_fc2, h2_std, h2_imp, B2_pca = audit_hull_neurons_and_pca(
        seed_pol, course, hull_id=2, frame_skip=frame_skip, n_reclaim=20, n_active_lora=256, lora_rank=4,
    )
    sub = FoldableLoRAWSPSubspace(
        seed_pol, low_fc1, low_fc2, act_fc2, h2_std, h2_imp, B2_pca,
        top_head_k=192, top_b2_k=64, device=dev,
    )

    u_chk = torch.randn(sub.dim, device=dev) * 0.2
    pol_chk = sub.materialize_policy(u_chk)
    x_chk = torch.randn((4, OBS_DIM), device=dev)
    st_b, th_b, bo_b = sub.forward_batched(x_chk, sub.unpack_batched(u_chk.unsqueeze(0).expand(4, -1)))
    st_m, th_m, bo_m, *_ = pol_chk.get_action_and_value(x_chk, deterministic=True)
    assert (st_b - st_m).abs().max().item() < 1e-4 and (bo_b == bo_m).all()
    print(f"[Barracuda R2] Subspace D={sub.dim} | Fold parity err={(st_b-st_m).abs().max().item():.2e}", flush=True)

    cma = SepCMAES(sub.dim, pop_size=512, sigma0=0.30, device=dev)
    best_u = torch.zeros(sub.dim, device=dev)
    best_fit = 1e9
    t0 = time.perf_counter()

    # 45 Solo gens (pure time, zero bridge needed since Skipjack-spec already takes all 5 cuts!)
    for g in range(1, 46):
        tg = time.perf_counter()
        u_pop, z_pop = cma.ask(include_mean_and_elite=best_u)
        if g == 1:
            u_pop[0].zero_(); z_pop[0].zero_()
        fit, info = eval_hull_pop(sub, course, u_pop, hull_id=2, num_boats=1, frame_skip=frame_skip, seed=9100 + g, cut_bridge=0.0)
        if info["best_pure_fit"] < best_fit:
            best_fit = info["best_pure_fit"]
            best_u = u_pop[info["best_idx"]].clone()
        cma.tell(u_pop, z_pop, fit)
        if g % 5 == 0 or g == 1 or g == 45:
            print(f"  [Barr R2 Solo g{g:2d}/45] ({time.perf_counter()-tg:4.1f}s) | best={info['best_time']:5.2f}s (lap {info['best_lap']:.2f}s) | cuts={info['cuts']} | grd={info['grd']:.2f}s buoy={info['buoys']:.0f} | med={info['med_fit']:.2f}", flush=True)

    # 35 Live 6-boat Fierce Race gens with CRN!
    cma2 = SepCMAES(sub.dim, pop_size=512, sigma0=max(0.08, cma.sigma * 0.70), device=dev)
    cma2.mean.copy_(best_u)
    cma2.C_diag.copy_(cma.C_diag)
    best_r_u = best_u.clone()
    best_r_fit = 1e9
    for g in range(1, 36):
        tg = time.perf_counter()
        u_pop, z_pop = cma2.ask(include_mean_and_elite=best_r_u)
        if g == 1:
            u_pop[0].copy_(best_u); u_pop[2].zero_()
        fit, info = eval_hull_pop(sub, course, u_pop, hull_id=2, num_boats=6, frame_skip=frame_skip, seed=9500 + g, cut_bridge=0.0)
        if info["best_pure_fit"] < best_r_fit:
            best_r_fit = info["best_pure_fit"]
            best_r_u = u_pop[info["best_idx"]].clone()
        cma2.tell(u_pop, z_pop, fit)
        if g % 5 == 0 or g == 1 or g == 35:
            print(f"  [Barr R2 Race g{g:2d}/35] ({time.perf_counter()-tg:4.1f}s) | best={info['best_time']:5.2f}s rk={info['rank']:.1f} (lap {info['best_lap']:.2f}s) | cuts={info['cuts']} | grd={info['grd']:.2f}s buoy={info['buoys']:.0f} | med={info['med_fit']:.2f}", flush=True)

    # Strict 72-race (Easy/Even/Fierce x 24 seeds) comparison against current Barracuda specialist!
    cur_res = eval_barracuda_all_paces(cur_barr, course, frame_skip, n_seeds=24)
    print(f"\n[CURRENT Barracuda-spec] Easy={cur_res['Easy']['tm']:.2f}s Even={cur_res['Even']['tm']:.2f}s Fierce={cur_res['Fierce']['tm']:.2f}s (lap {cur_res['Fierce']['bl']:.2f}s, win={cur_res['Fierce']['wr']:.1f}%)", flush=True)

    best_cand, best_name, best_ft = None, None, 999.0
    for cname, uvec in [("solo_best", best_u), ("solo_mean", cma.mean), ("race_mean", cma2.mean), ("race_best", best_r_u)]:
        pol = sub.materialize_policy(uvec)
        r = eval_barracuda_all_paces(pol, course, frame_skip, n_seeds=24)
        all_win = min(r[p]["wr"] for p in ("Easy", "Even", "Fierce"))
        max_resc = max(r[p]["resc"] for p in ("Easy", "Even", "Fierce"))
        print(f"  [{cname:<9}] Easy={r['Easy']['tm']:.2f}s({r['Easy']['wr']:.0f}%) Even={r['Even']['tm']:.2f}s({r['Even']['wr']:.0f}%) Fierce={r['Fierce']['tm']:.2f}s({r['Fierce']['wr']:.0f}%) lap={r['Fierce']['bl']:.2f}s resc={max_resc:.2f} L1/L2={r['Fierce']['l1']:.0f}/{r['Fierce']['l2']:.0f}%", flush=True)
        if all_win >= 100.0 and max_resc == 0.0 and r["Fierce"]["tm"] < best_ft:
            best_ft = r["Fierce"]["tm"]
            best_cand = pol
            best_name = cname

    if best_cand is not None and best_ft < cur_res["Fierce"]["tm"]:
        print(f"\n>>> ACCEPTED BARRACUDA ROUND-2 SPECIALIST ({best_name}): {cur_res['Fierce']['tm']:.2f}s -> {best_ft:.2f}s ({best_ft - cur_res['Fierce']['tm']:+.2f}s) in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)
        ckpt["specialists"][2] = best_cand.state_dict()
        ckpt["stage"] = "60Hz_Rank4_LoRA_WSP_Specialists_R2"
        # Re-run full 216-race benchmark & save!
        specs = {}
        for h in range(3):
            p = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=hidden).to(dev)
            p.load_state_dict(ckpt["specialists"][h]); p.eval()
            specs[h] = p
        summary = evaluate_policy(specs, course, n_seeds=24, frame_skip=frame_skip, verbose=False)
        print_full_table(summary)
        ckpt["metrics"] = {
            "hz": summary["hz"],
            "fierce_win_rate": summary["fierce_win_rate"],
            "fierce_race_time": summary["fierce_race_time"],
            "fierce_best_lap": summary["fierce_best_lap"],
            "cut_l1": summary["cut_l1"], "cut_l2": summary["cut_l2"], "cut_l3": summary["cut_l3"],
            "rescues": summary["rescues"], "buoys": summary["buoys"],
        }
        torch.save(ckpt, spec_path)
        print(f"Updated {spec_path} with new Round-2 Barracuda specialist!", flush=True)
    else:
        print(f"\n>>> Kept Round-1 Barracuda specialist ({cur_res['Fierce']['tm']:.2f}s).", flush=True)


if __name__ == "__main__":
    main()
