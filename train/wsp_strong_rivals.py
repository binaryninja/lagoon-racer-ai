"""
Continue the per-boat weight search with opponents as fast as the network itself.

The earlier searches only ever raced the game's built-in rivals. In traffic the resulting specialists sometimes turned
into the dried-out second shortcut and never got free. Here every candidate in a round is scored on the same 8 races:
  --rivals strong   2 against built-in rivals, 6 with trained rivals (one, three or five; best PPO-only and current final)
  --rivals builtin  8 against built-in rivals (the control: same starting network and budget, no strong rivals)

Run once per boat, then join the three files. One boat takes about 45 to 70 minutes on an RTX 2080 Ti shared three ways.
  for h in 0 1 2; do python train/wsp_strong_rivals.py --hull $h --rivals strong --out strong$h.pt; done
  python train/wsp_strong_rivals.py --combine strong0.pt strong1.pt strong2.pt --out checkpoints_60hz/specialists_traffic.pt
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import torch
import torch.nn.functional as F
sys.path[:0] = [str(ROOT / d) for d in ("env", "eval", "train")]
from sim_torch import CourseData, OBS_DIM, PRIV_DIM
from sim_cuda import LagoonCudaSim
from networks import LagoonActorCritic
from wsp_cmaes import SepCMAES
from wsp_lora_specialists import audit_hull_neurons_and_pca, FoldableLoRAWSPSubspace

BOT, ME, PPO, FIN = -1, -2, 0, 1
STRONG = [[BOT] * 4 + [ME, BOT], [BOT] * 4 + [ME, BOT], [BOT] * 4 + [ME, PPO], [BOT] * 4 + [ME, FIN],
          [PPO] * 4 + [ME, PPO], [FIN] * 4 + [ME, FIN], [FIN, PPO, PPO, FIN, ME, PPO], [PPO, FIN, FIN, PPO, ME, FIN]]
BUILTIN = [[BOT] * 4 + [ME, BOT]] * 8
MAX_SEC = 92.0


def load_nets(path, dev):
    c = torch.load(path, map_location=dev, weights_only=False)
    sds = c["specialists"] if "specialists" in c else {h: c["model_state_dict"] for h in range(3)}
    out = []
    for h in range(3):
        m = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=c.get("hidden", 256)).to(dev)
        m.load_state_dict(sds[h]); out.append(m.eval())
    return out, int(c.get("frame_skip", 6)) // 2


@torch.no_grad()
def race(course, drivers, hull, me_fn, rivals, copies, seed, max_sec=MAX_SEC):
    """Race `drivers` ([M][6] codes) for each of `copies` candidates on identical starts. Returns [copies, M] results."""
    dev = course.device; M = len(drivers); B = copies * M
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    d = torch.tensor(drivers, device=dev); drv = d.repeat(copies, 1); trained = drv != BOT
    sim = LagoonCudaSim(course, num_envs=B, num_boats=6, frame_skip=2, device=dev)
    sim.reset(boat_types=torch.full((B,), hull, device=dev), paces=torch.full((B,), 2, device=dev))
    sim.is_ai[:] = ~trained
    sim.boat_type[:] = torch.where(trained, torch.full_like(sim.boat_type, hull), sim.boat_type)
    sim.skill[trained] = 1.0; sim.lane[trained] = 0.0
    s0 = course.grid_s[None].repeat(M, 1); one = (d[:, :4] == BOT).all(1) & (d[:, 5] != BOT); s0[one, 5] = s0[one, 4]
    s0 = (s0 + (torch.rand(M, 6, device=dev) * 2 - 1) * 12).repeat(copies, 1)
    o0 = (course.grid_o[None] + (torch.rand(M, 6, device=dev) * 2 - 1) * 10).repeat(copies, 1)
    sim._place_masked(torch.arange(B, device=dev), s0, o0); sim.prog[:] = s0
    sim.burst[:] = sim.burst[:M].clone().repeat(copies, 1); sim.rng_state[:] = sim.rng_state[:M].clone().repeat(copies)
    sim._update_rank_all()
    flat = drv.flatten(); me = (flat == ME).nonzero()[:, 0]
    groups = [(net[hull], ev, (flat == code).nonzero()[:, 0]) for code, (net, ev) in rivals.items()]
    groups = [g for g in groups if len(g[2])]
    st = torch.zeros(B * 6, device=dev); th = torch.zeros(B * 6, device=dev); bo = torch.zeros(B * 6, dtype=torch.bool, device=dev)
    for t in range(int(max_sec * 60)):
        ob = sim.get_obs()[0].reshape(B * 6, -1)
        st[me], th[me], bo[me] = me_fn(ob[me])
        for net, ev, idx in groups:
            if t % ev == 0:
                mu, bl = net._actor_logits(net.obs_rms(ob[idx])); a = torch.tanh(mu)
                st[idx], th[idx], bo[idx] = a[:, 0], a[:, 1], bl > 0
        sim.step(st.view(B, 6), th.view(B, 6), bo.view(B, 6), control_all=2)
        if t > 4200 and t % 60 == 0 and (sim.fin[:, 4] > 0).float().mean() > 0.995: break
    v = lambda x: x[:, 4].float().view(copies, M)
    fin = v(sim.fin); left = torch.clamp(3 * course.LEN - v(sim.prog), min=0)
    f = torch.where(sim.fin > 0, sim.fin, 1e6 - sim.prog); place = 1 + (f < f[:, 4:5]).sum(1).view(copies, M).float()
    return dict(fin=fin, time=torch.where(fin > 0, fin, max_sec + left / 200), dnf=(fin <= 0).float(), place=place,
                resc=v(sim.total_rescues), ground=v(sim.total_ground_ticks) / 120, strong=(d >= 0).any(1).float()[None])


def score(r):
    """Same terms as the earlier search. A lost place costs 15 s against built-in rivals and 1 s against trained ones."""
    return r["time"] + 15 * r["resc"] + 1.5 * r["ground"] + 30 * r["dnf"] + (r["place"] - 1) * (15 - 14 * r["strong"])


def pop_forward(sub, mats, P, M):
    W1, b1, W2, b2, A2, b2d, Wh, bh = mats
    def f(obs):
        x = sub.base.actor_ln(sub.base.obs_rms(obs)); h = F.silu(F.linear(x, sub.W1_base, sub.b1_base))
        hw = F.silu(torch.bmm(x.view(P, M, -1), W1.transpose(1, 2)) + b1[:, None])
        z = F.linear(h, sub.W2_base, sub.b2_base).view(P, M, -1) + b2d[:, None] + torch.bmm(F.linear(h, sub.B2_pca).view(P, M, -1), A2.transpose(1, 2))
        h2 = F.silu(z); h2[:, :, sub.low_fc2_t] = F.silu(torch.bmm(hw, W2.transpose(1, 2)) + b2[:, None])
        raw = (torch.bmm(h2, Wh.transpose(1, 2)) + bh[:, None]).view(P * M, 3)
        a = torch.tanh(5 * torch.tanh(raw[:, :2] / 5)); return a[:, 0], a[:, 1], raw[:, 2] > 0
    return f


def net_forward(p):
    def f(obs):
        mu, bl = p._actor_logits(p.obs_rms(obs)); a = torch.tanh(mu); return a[:, 0], a[:, 1], bl > 0
    return f


def combine(paths, base, out):
    """Put three single-boat results into one checkpoint with the same layout as specialists_best.pt."""
    c = torch.load(base, map_location="cpu", weights_only=False); parts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    assert [p["hull"] for p in parts] == [0, 1, 2] and len({p["rivals"] for p in parts}) == 1, "give boats 0, 1, 2 from the same kind of run"
    c.update(specialists={h: parts[h]["state_dict"] for h in range(3)}, stage=f"60Hz_Specialists_{parts[0]['rivals']}_rivals", metrics={}, hull_stats={})
    torch.save(c, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hull", type=int, choices=[0, 1, 2]); ap.add_argument("--rivals", choices=["strong", "builtin"]); ap.add_argument("--combine", nargs=3)
    ap.add_argument("--out", required=True); ap.add_argument("--gens", type=int, default=60); ap.add_argument("--pop", type=int, default=512)
    ap.add_argument("--sigma", type=float, default=0.15); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints_60hz/specialists_best.pt"))
    a = ap.parse_args()
    if a.combine: return combine(a.combine, a.checkpoint, a.out)
    if a.hull is None or a.rivals is None: ap.error("--hull and --rivals are required")
    dev = "cuda"; h = a.hull; course = CourseData(str(ROOT / "data"), device=dev)
    rivals = {PPO: load_nets(ROOT / "checkpoints/best_pre_wsp.pt", dev), FIN: load_nets(ROOT / "checkpoints_60hz/specialists_best.pt", dev)}
    base = load_nets(a.checkpoint, dev)[0][h]; D = STRONG if a.rivals == "strong" else BUILTIN; M = len(D)
    torch.manual_seed(a.seed); torch.cuda.manual_seed(a.seed)
    l1, l2, act, sd, imp, pca = audit_hull_neurons_and_pca(base, course, h, 2)
    sub = FoldableLoRAWSPSubspace(base, l1, l2, act, sd, imp, pca, device=dev)
    u = torch.randn(4, sub.dim, device=dev) * 0.2; x = torch.randn(8, OBS_DIM, device=dev)
    got = pop_forward(sub, sub.unpack_batched(u), 4, 2)(x)
    want = [torch.cat(z) for z in zip(*[net_forward(sub.materialize_policy(u[i]))(x[2 * i:2 * i + 2]) for i in range(4)])]
    assert (got[0] - want[0]).abs().max() < 1e-4 and (got[2] == want[2]).all(), "folded weights disagree with the search"
    cma = SepCMAES(sub.dim, pop_size=a.pop, sigma0=a.sigma, device=dev); keep = {"start": torch.zeros(sub.dim, device=dev)}
    best = torch.zeros(sub.dim, device=dev); t0 = time.time()
    for g in range(1, a.gens + 1):
        U, Z = cma.ask(include_mean_and_elite=best)
        r = race(course, D, h, pop_forward(sub, sub.unpack_batched(U), a.pop, M), rivals, a.pop, 1_000_000 * (h + 1) + g + 10_000 * a.seed)
        fit = score(r).mean(1); best = U[fit.argmin()].clone(); cma.tell(U, Z, fit)
        if g % 10 == 0: keep[f"mean{g}"] = cma.mean.clone()
        if g == 1 or g % 5 == 0:
            print(f"boat {h} {a.rivals} gen {g:2d} {time.time()-t0:5.0f}s  median score {fit.median():.2f}  best {fit.min():.2f}  unfinished {100*r['dnf'].mean():.2f}%  "
                  f"time {r['time'].median(0).values.tolist()}  sigma {cma.sigma:.3f}", flush=True)
    # choose among the saved search centres on fresh races of the same kind the search used
    res = {}
    for k, v in keep.items():
        r = race(course, D * 64, h, net_forward(sub.materialize_policy(v)), rivals, 1, 77_000 + h)
        res[k] = score(r).mean().item(); print(f"boat {h} {a.rivals} validate {k:7} score {res[k]:.3f} unfinished {int(r['dnf'].sum())}/{r['dnf'].numel()}", flush=True)
    k = min(res, key=res.get); print(f"boat {h} {a.rivals} chose {k}  total {time.time()-t0:.0f}s", flush=True)
    torch.save({"state_dict": sub.materialize_policy(keep[k]).state_dict(), "hull": h, "rivals": a.rivals, "chosen": k, "validation": res}, a.out)


if __name__ == "__main__":
    main()
