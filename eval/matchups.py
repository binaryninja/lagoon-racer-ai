"""
Race the saved networks against each other as well as against the built-in rivals.

Every network gets the same starts and the same opposition. All six boats that a network drives in one race are the same
boat type, the setting is Fierce, and the contestant starts fifth of six (level with its rival when there is only one).
Usage: python eval/matchups.py [--races 200] [--seeds 31 32 33]     races are per boat, per matchup and per seed
The write-up quotes seeds 31, 32 and 33 together: 1,800 races per matchup. One seed takes under a minute on an RTX 5090.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import torch
sys.path[:0] = [str(ROOT / d) for d in ("env", "train")]
from sim_torch import CourseData
from sim_cuda import LagoonCudaSim
from wsp_strong_rivals import load_nets

NETS = {
    "ppo": "checkpoints/best_pre_wsp.pt",                            # best network trained with PPO alone
    "wsp20": "checkpoints/best_after_wsp.pt",                        # after the first weight search, 20 Hz
    "final": "checkpoints_60hz/specialists_best.pt",                 # the network in the game
    "control": "checkpoints_60hz/specialists_traffic_control.pt",    # tuned further against built-in rivals only
    "traffic": "checkpoints_60hz/specialists_traffic.pt",            # tuned further with strong rivals in the mix
}
BOT, MAX_SEC = -1, 115


def lineups():
    """Six drivers per matchup in grid order. The contestant is slot 4."""
    i = {n: k for k, n in enumerate(NETS)}; P = i["ppo"]; out = {}
    for c, k in i.items():
        out[f"{c} v built-in"] = [BOT] * 4 + [k, BOT]
        for r in ("ppo", "final"):
            out[f"{c} v 1 {r}"] = [BOT] * 4 + [k, i[r]]; out[f"{c} v 5 {r}"] = [i[r]] * 4 + [k, i[r]]
        if k != P: out[f"3v3 {c} a"] = [k, P, P, k, k, P]; out[f"3v3 {c} b"] = [P, k, k, P, P, k]
    out["traffic v 5 traffic"] = [i["traffic"]] * 6
    return out


@torch.no_grad()
def run(course, nets, table, n, seed):
    dev = course.device; keys = list(table); C = len(keys); B = C * 3 * n
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    drv = torch.tensor([table[k] for k in keys], device=dev).repeat_interleave(3 * n, 0); trained = drv != BOT
    hull = torch.arange(3, device=dev).repeat_interleave(n).repeat(C); cfg = torch.arange(C, device=dev).repeat_interleave(3 * n)
    sim = LagoonCudaSim(course, num_envs=B, num_boats=6, frame_skip=2, device=dev)
    sim.reset(boat_types=hull, paces=torch.full((B,), 2, device=dev))
    sim.is_ai[:] = ~trained
    sim.boat_type[:] = torch.where(trained, hull[:, None].expand(B, 6), sim.boat_type.long()).to(torch.int32)
    sim.skill[trained] = 1.0; sim.lane[trained] = 0.0
    js = ((torch.rand(3 * n, 6, device=dev) * 2 - 1) * 12).repeat(C, 1); jo = ((torch.rand(3 * n, 6, device=dev) * 2 - 1) * 10).repeat(C, 1)
    s0 = course.grid_s[None].expand(B, 6).clone(); one = torch.tensor([" v 1 " in k for k in keys], device=dev)[cfg]; s0[one, 5] = s0[one, 4]
    s0 += js; sim._place_masked(torch.arange(B, device=dev), s0, course.grid_o[None].expand(B, 6) + jo); sim.prog[:] = s0
    sim.burst[:] = sim.burst[:3 * n].clone().repeat(C, 1); sim._update_rank_all()
    groups = [(net[h], every, ((drv == k) & (hull[:, None] == h)).flatten().nonzero()[:, 0]) for k, (net, every) in enumerate(nets) for h in range(3)]
    st = torch.zeros(B * 6, device=dev); th = torch.zeros(B * 6, device=dev); bo = torch.zeros(B * 6, dtype=torch.bool, device=dev)
    for t in range(60 * MAX_SEC):
        ob = sim.get_obs()[0].reshape(B * 6, -1)
        for net, every, idx in groups:
            if t % every == 0:
                mu, bl = net._actor_logits(net.obs_rms(ob[idx])); a = torch.tanh(mu); st[idx], th[idx], bo[idx] = a[:, 0], a[:, 1], bl > 0
        sim.step(st.view(B, 6), th.view(B, 6), bo.view(B, 6), control_all=2)
        if t > 4200 and t % 60 == 0 and (sim.fin[trained] > 0).all(): break
    return dict(fin=sim.fin.cpu(), drv=drv.cpu(), hull=hull.cpu(), cfg=cfg.cpu())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--races", type=int, default=200); ap.add_argument("--seeds", type=int, nargs="+", default=[31, 32, 33]); a = ap.parse_args()
    course = CourseData(str(ROOT / "data"), device="cuda"); table = lineups(); keys = list(table); nets = [load_nets(ROOT / p, "cuda") for p in NETS.values()]
    parts = [run(course, nets, table, a.races, s) for s in a.seeds]; fin, drv, hull, cfg = [torch.cat([p[k] for p in parts]) for k in ("fin", "drv", "hull", "cfg")]
    f = torch.where(fin > 0, fin, torch.tensor(1e9)); place = 1 + (f[:, :, None] > f[:, None, :]).sum(2); place[fin <= 0] = 6
    print(f"{'contestant v rivals':22}{'races':>6}{'mean s':>9}{'median s':>10}{'first':>8}{'beat trained':>14}{'mean place':>12}{'unfinished':>12}   mean s by boat")
    for k in [k for k in keys if not k.startswith("3v3")]:
        m = cfg == keys.index(k); t = fin[m, 4]; ok = t > 0; riv = f[m].clone(); riv[:, 4] = 1e9; riv[drv[m] == BOT] = 1e9
        beat = f"{100 * (f[m, 4] < riv.min(1).values).float().mean():.1f}%" if "built-in" not in k else "-"
        print(f"{k:22}{int(m.sum()):6}{t[ok].mean():9.2f}{t[ok].median():10.2f}{100 * (place[m, 4] == 1).float().mean():7.1f}%{beat:>14}{place[m, 4].float().mean():12.2f}{int((~ok).sum()):12}   "
              + " ".join(f"{t[ok & (hull[m] == h)].mean():.2f}" for h in range(3)))
    print("\nThree boats each against ppo, both grid orders")
    for c in [c for c in NETS if c != "ppo"]:
        m = torch.isin(cfg, torch.tensor([keys.index(f"3v3 {c} {z}") for z in "ab"])); o = drv[m] != 0; won = o.gather(1, f[m].argmin(1)[:, None]).float().mean()
        print(f"{c:22}{int(m.sum()):6} races, wins {100 * won:.1f}%, unfinished {int((fin[m][o] <= 0).sum())} of {int(o.sum())}, ppo unfinished {int((fin[m][~o] <= 0).sum())}")


if __name__ == "__main__":
    main()
