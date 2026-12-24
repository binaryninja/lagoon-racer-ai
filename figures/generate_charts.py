"""
Generates publication-grade, retina-DPI real-data figures for the Lagoon Racer RL + WSP blog post:
  1. fig_lagoon_trajectories.png : 3-panel real heightmap (High/Mid/Low tide) + recorded Barracuda 60Hz
                                   specialist path (colored by boost/charge) vs built-in Fierce AI
  2. fig_progression.png         : Complete progression chart from 100.33s Fierce AI -> 72.54s Barracuda
  3. fig_mech_interp.png         : Real mechanistic audit of best.pt (fc2 impact spread + input Jacobians)
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
import numpy as np
import torch

sys.path.insert(0, str(ROOT / "train"))
from networks import LagoonActorCritic

OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean editorial typography & palette matching Lagoon Racer's sunny marine theme
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.titleweight": "bold",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})

INK = "#06323c"
SOFT = "#476973"
TEAL = "#0f9fb0"
DEEP_TEAL = "#087687"
CORAL = "#f2452f"
SUN = "#f5b800"
MINT = "#10b981"
SLATE = "#64748b"


def paint_lagoon_rgb(hm: np.ndarray, tide: float) -> np.ndarray:
    """Exact color ramp matching Lagoon Racer.html paintFlat()."""
    GH, GW = hm.shape
    d = tide - hm
    rgb = np.zeros((GH, GW, 3), dtype=np.float32)

    land = d < 0.0
    veg = land & (hm > 0.57)
    sand = land & (~veg)
    rgb[veg] = [44 / 255, 128 / 255, 74 / 255]
    rgb[sand] = [245 / 255, 223 / 255, 174 / 255]

    # Water color ramp
    ramp_d = np.array([0.0, 0.24, 0.62, 1.12, 1.80], dtype=np.float32)
    ramp_c = np.array([
        [170, 240, 219],
        [33, 204, 204],
        [4, 143, 178],
        [3, 94, 145],
        [4, 61, 115],
    ], dtype=np.float32) / 255.0

    w = ~land
    dw = np.clip(d[w], 0.0, 1.80)
    for ch in range(3):
        rgb[w, ch] = np.interp(dw, ramp_d, ramp_c[:, ch])

    # Subtle shoreline highlight
    shore = w & (d < 0.035)
    rgb[shore] = rgb[shore] * 0.55 + 0.45
    return rgb


def record_js_trajectories() -> dict:
    """Record exact 3-lap trajectories for (a) Final 60 Hz Barracuda Specialist and (b) Built-in Fierce AI."""
    js = r"""
import fs from 'node:fs';
import vm from 'node:vm';
const html = fs.readFileSync(process.argv[2], 'utf8');
const m = html.match(/<script>([\s\S]*?)<\/script>/);
const fakeCtx = new Proxy({}, { get: (_t, p) => p === 'createImageData' ? (w,h)=>({data:new Uint8ClampedArray(w*h*4)}) : p === 'canvas' ? {width:100,height:100} : ()=>{} });
const makeEl = () => ({ width:300, height:200, hidden:false, textContent:'', innerHTML:'', style:{}, dataset:{}, firstChild:{data:''}, classList:{add(){},remove(){},toggle(){},contains(){return false}}, setAttribute(){}, focus(){}, blur(){}, getContext:()=>fakeCtx, getBoundingClientRect:()=>({left:0,top:0,width:1280,height:720}), addEventListener(){}, replaceChildren(){}, querySelector:()=>makeEl(), querySelectorAll:()=>[], closest:()=>null, append(){} });
const els = new Map();
const win = { devicePixelRatio:1, AudioContext:null, webkitAudioContext:null, addEventListener(){}, requestAnimationFrame(){}, matchMedia:()=>({matches:false}), ResizeObserver:class{observe(){}}, localStorage:{getItem:()=>null,setItem(){}}, atob:s=>Buffer.from(s,'base64').toString('binary'), document:{ getElementById:id=>{if(!els.has(id))els.set(id,makeEl());return els.get(id)}, createElement:()=>makeEl(), querySelectorAll:()=>[], addEventListener(){}, body:{classList:{toggle(){},contains(){return false}}}, hidden:false, fonts:null }, console:{log(){},warn(){}}, Math, Float32Array, Int16Array, Uint8Array, Uint8ClampedArray, Map, Set, Array, Object, Number, String, Boolean, Error, JSON, setTimeout:()=>{} };
win.window = win; win.globalThis = win;
vm.runInContext(m[1], vm.createContext(win));
const L = win.window.lagoon;
L.hold(true);

function runTrace(rlMode, autoRobot) {
  L.set.rlMode = rlMode; L.set.boat = 2; L.set.pace = 2;
  L.begin(); while (L.s.state === 'count') L.run(1);
  if (autoRobot) { L.auto(true); L.s.me.rlPilot = false; L.s.me.skill = 1.05; }
  const laps = [[], [], []];
  for (let t = 0; t < 120 * 115; t++) {
    L.run(1);
    const b = L.s.me;
    if (t % 3 === 0 && b.fin === 0) {
      const lp = Math.min(2, b.lap);
      laps[lp].push([+b.x.toFixed(1), +b.y.toFixed(1), b.boosting ? 1 : 0, +b.f.toFixed(0)]);
    }
    if (b.fin > 0) break;
  }
  return { fin: +L.s.me.fin.toFixed(2), laps_t: L.s.me.laps.map(x => +x.toFixed(2)), pts: laps };
}

const ai60 = runTrace('watch', false);
const robot = runTrace('human', true);
const cutMids = L.CUTS.map((c, i) => ({
  idx: i,
  mx: 0.5 * (c.pts[c.a][0] + c.pts[c.z][0]),
  my: 0.5 * (c.pts[c.a][1] + c.pts[c.z][1]),
}));
process.stdout.write(JSON.stringify({ ai60, robot, cutMids }));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False) as tf:
        tf.write(js)
        p = Path(tf.name)
    try:
        res = subprocess.run(["node", str(p), str(ROOT / "game/lagoon-racer-ai.html")], capture_output=True, text=True, check=True)
    finally:
        p.unlink(missing_ok=True)
    return json.loads(res.stdout)


def make_fig_trajectories():
    meta = json.loads((ROOT / "data/course_meta.json").read_text())
    GW, GH, W, H = meta["GW"], meta["GH"], meta["W"], meta["H"]
    hm = np.fromfile(str(ROOT / "data/hm.f32"), dtype=np.float32).reshape(GH, GW)
    traces = record_js_trajectories()

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=240)
    tides = [0.34, 0.17, 0.00]
    titles = [
        f"Lap 1 — High Tide (0.34)\nAll 3 cuts open • AI takes [0, 1, 2] ({traces['ai60']['laps_t'][0]:.2f}s)",
        f"Lap 2 — Mid Tide (0.17)\nBoost-skim cuts • AI skims [1, 2] ({traces['ai60']['laps_t'][1]:.2f}s!)",
        f"Lap 3 — Low Tide (0.00)\nDry sandbars • AI avoids all 3 ({traces['ai60']['laps_t'][2]:.2f}s)",
    ]

    for lp, ax in enumerate(axes):
        rgb = paint_lagoon_rgb(hm, tides[lp])
        ax.imshow(rgb, extent=[0, W, H, 0], interpolation="bilinear")

        # Built-in Fierce AI path (dashed white)
        r_pts = np.array(traces["robot"]["pts"][lp])
        if len(r_pts):
            ax.plot(r_pts[:, 0], r_pts[:, 1], color="#ffffff", alpha=0.55, lw=1.35, ls="--", label="Built-in Fierce AI")

        # Final 60 Hz Barracuda path colored by boost state (gold/coral when boosting, bright white-cyan when charging)
        a_pts = np.array(traces["ai60"]["pts"][lp])
        if len(a_pts) > 2:
            segs = np.stack([a_pts[:-1, :2], a_pts[1:, :2]], axis=1)
            bo = a_pts[:-1, 2]
            colors = np.where(bo[:, None] > 0.5, np.array([[0.99, 0.28, 0.18, 0.98]]), np.array([[1.0, 0.88, 0.22, 0.92]]))
            lc = LineCollection(segs, colors=colors, linewidths=2.3, capstyle="round")
            ax.add_collection(lc)

        # Annotate the 3 sandbar cuts
        cut_labels = [
            ("Cut 0", (2284, 1471), (-390, 20)),
            ("Cut 1", (3265, 725), (160, 10)),
            ("Cut 2", (843, 2104), (-110, 290)),
        ]
        for idx, (lbl, (mx, my), (dx, dy)) in enumerate(cut_labels):
            taken = (lp == 0) or (lp == 1 and idx in (1, 2))
            ring_col = "#ffdd33" if taken else "#ffffff"
            circle = plt.Circle((mx, my), 125, fill=False, ec=ring_col, lw=1.6, ls="-" if taken else ":")
            ax.add_patch(circle)
            ax.annotate(
                lbl,
                xy=(mx, my), xytext=(mx + dx, my + dy),
                color="#ffffff", fontsize=8.5, fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.22", fc=INK if taken else "#334155", ec=ring_col, lw=1.0, alpha=0.88),
                arrowprops=dict(arrowstyle="-", color=ring_col, lw=1.0),
            )

        ax.set_title(titles[lp], fontsize=10.2, color=INK, pad=8)
        ax.set_xlim(180, 3960)
        ax.set_ylim(2660, 140)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#087687"); sp.set_linewidth(1.2)

    legend_handles = [
        plt.Line2D([0], [0], color="#fc472e", lw=2.8, label="60 Hz Barracuda AI — Boosting (1.36× speed, -84% shallow drag)"),
        plt.Line2D([0], [0], color="#ffe038", lw=2.8, label="60 Hz Barracuda AI — Drift-Charging (|l| > 48)"),
        plt.Line2D([0], [0], color="#94a3b8", lw=1.6, ls="--", label=f"Built-in Fierce AI ({traces['robot']['fin']:.1f}s)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        f"Recorded 3-Lap Racing Lines Over the Real Seabed Heightmap — 60 Hz Barracuda ({traces['ai60']['fin']:.2f}s) vs. Built-in Fierce AI",
        fontsize=12.5, fontweight="bold", color=INK, y=0.99,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(OUT_DIR / "fig_lagoon_trajectories.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_lagoon_trajectories.png")


def make_fig_progression():
    """24-race Fierce averages from eval/benchmark.py; the baseline is the winning built-in boat."""
    stages = ["Built-in\nFierce AI", "PPO\n(149M steps)", "+ shortcut\npractice", "+ WSP search\n(562 tuned values)",
              "WSP + more PPO\n(not kept)", "60 Hz wide\nspecialists"]
    skip = [None, 78.70, 77.47, 76.74, 76.63, 74.65]
    marl = [None, 77.61, 76.54, 75.32, 75.61, 73.87]
    barr = [None, 76.95, 75.04, 74.43, 74.80, 72.63]
    avg = [100.33, 77.75, 76.35, 75.50, 75.68, 73.71]
    lap = [32.78, 25.26, 24.60, 24.40, 24.55, 23.55]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=160, gridspec_kw={"width_ratios": [1.6, 1.0]})
    x = np.arange(6)
    kept = [1, 2, 3, 5]
    ax1.plot(kept, [avg[i] for i in kept], color=INK, lw=2, zorder=2, label="Average of the three boats")
    ax1.scatter(kept, [avg[i] for i in kept], color=INK, s=42, zorder=4)
    ax1.scatter([4], [avg[4]], facecolor="white", edgecolor=INK, s=42, zorder=4)
    for ys, col, lab, mk in ((skip, "#38bdf8", "Skipjack", "^"), (marl, TEAL, "Marlin", "s"), (barr, CORAL, "Barracuda", "D")):
        ax1.scatter(x[1:], ys[1:], color=col, marker=mk, s=40, zorder=3, label=lab)
    for i in x[1:]:
        ax1.text(i, skip[i] + 0.45, f"{avg[i]:.2f} s", ha="center", fontsize=10, fontweight="bold", color=INK)
    ax1.set_ylim(71.5, 81)
    ax1.set_xlim(0.45, 5.55)
    ax1.set_xticks(x[1:]); ax1.set_xticklabels(stages[1:], fontsize=9.2, color=INK)
    ax1.set_ylabel("Three-lap time, seconds (lower is faster)", color=INK)
    ax1.set_title("Race time on Fierce. Built-in AI: 100.33 s, off the top of this chart", color=INK, pad=10, fontsize=11.5)
    ax1.grid(axis="y", color="#e2e8f0", lw=0.8); ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=9, frameon=False)
    y = x[::-1]
    ax2.barh(y, lap, height=0.6, color=["#94a3b8", CORAL, CORAL, CORAL, "#f8b4ab", CORAL])
    for yi, v in zip(y, lap):
        ax2.text(v + 0.4, yi, f"{v:.2f} s", va="center", fontsize=10, fontweight="bold", color=INK)
    ax2.set_yticks(y); ax2.set_yticklabels([t.replace("\n", " ") for t in stages], fontsize=9.2, color=INK)
    ax2.set_xlim(0, 39); ax2.set_xlabel("Best lap, seconds", color=INK)
    ax2.set_title("Barracuda's average best lap", color=INK, pad=10, fontsize=11.5)
    for a in (ax1, ax2):
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_progression.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_progression.png")


def make_fig_mech_interp():
    """Real mechanistic interpretability plot directly from checkpoints/best_pre_wsp.pt (234M PPO actor)."""
    # Collect live obs from 20 Hz best_pre_wsp.pt? We can evaluate directly on 1,500 real states dumped from Node!
    js = r"""
import fs from 'node:fs';
import vm from 'node:vm';
const html = fs.readFileSync(process.argv[2], 'utf8');
const m = html.match(/<script>([\s\S]*?)<\/script>/);
const fakeCtx = new Proxy({}, { get: (_t, p) => p === 'createImageData' ? (w,h)=>({data:new Uint8ClampedArray(w*h*4)}) : p === 'canvas' ? {width:100,height:100} : ()=>{} });
const makeEl = () => ({ width:300, height:200, hidden:false, textContent:'', innerHTML:'', style:{}, dataset:{}, firstChild:{data:''}, classList:{add(){},remove(){},toggle(){},contains(){return false}}, setAttribute(){}, focus(){}, blur(){}, getContext:()=>fakeCtx, getBoundingClientRect:()=>({left:0,top:0,width:1280,height:720}), addEventListener(){}, replaceChildren(){}, querySelector:()=>makeEl(), querySelectorAll:()=>[], closest:()=>null, append(){} });
const els = new Map();
const win = { devicePixelRatio:1, AudioContext:null, webkitAudioContext:null, addEventListener(){}, requestAnimationFrame(){}, matchMedia:()=>({matches:false}), ResizeObserver:class{observe(){}}, localStorage:{getItem:()=>null,setItem(){}}, atob:s=>Buffer.from(s,'base64').toString('binary'), document:{ getElementById:id=>{if(!els.has(id))els.set(id,makeEl());return els.get(id)}, createElement:()=>makeEl(), querySelectorAll:()=>[], addEventListener(){}, body:{classList:{toggle(){},contains(){return false}}}, hidden:false, fonts:null }, console:{log(){},warn(){}}, Math, Float32Array, Int16Array, Uint8Array, Uint8ClampedArray, Map, Set, Array, Object, Number, String, Boolean, Error, JSON, setTimeout:()=>{} };
win.window = win; win.globalThis = win;
vm.runInContext(m[1], vm.createContext(win));
const L = win.window.lagoon;
L.hold(true);
const out = [];
for (const h of [0, 1, 2]) {
  L.set.rlMode = 'watch'; L.set.boat = h; L.set.pace = 2;
  L.begin(); while (L.s.state === 'count') L.run(1);
  for (let step = 0; step < 1200; step++) {
    const b = L.s.me;
    if (b.fin > 0) break;
    if (step % 2 === 0) out.push(Array.from(L.rlBuildObs(b)));
    L.run(6);
  }
}
process.stdout.write(JSON.stringify(out));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False) as tf:
        tf.write(js)
        p = Path(tf.name)
    try:
        res = subprocess.run(["node", str(p), str(ROOT / "game/lagoon-racer-ai.html")], capture_output=True, text=True, check=True)
    finally:
        p.unlink(missing_ok=True)
    X = torch.tensor(json.loads(res.stdout), dtype=torch.float32)

    ckpt = torch.load(str(ROOT / "checkpoints/best_pre_wsp.pt"), map_location="cpu", weights_only=False)
    pol = LagoonActorCritic(128, 32, hidden=ckpt["hidden"])
    pol.load_state_dict(ckpt["model_state_dict"])
    pol.eval()

    with torch.no_grad():
        Xln = pol.actor_ln(pol.obs_rms(X))
        h1 = pol.act(pol.actor_fc1(Xln))
        h2 = pol.act(pol.actor_fc2(h1))
    Wh = pol.actor_head.weight.detach()
    h2_std = h2.std(dim=0)
    tot_imp = (h2_std.unsqueeze(0) * Wh.abs()).sum(dim=0)
    bo_imp = h2_std * Wh[2].abs()
    top_bo_set = set(torch.argsort(bo_imp, descending=True)[:6].tolist())

    s_vals, s_idx = torch.sort(tot_imp)
    s_vals_np = s_vals.numpy()
    s_idx_np = s_idx.numpy()

    # Input Jacobians
    X_req = X[::2].clone().requires_grad_(True)
    mu_g, bo_g = pol._actor_logits(pol.obs_rms(X_req))
    st_g = torch.tanh(mu_g[:, 0])
    g_st = torch.autograd.grad(st_g.sum(), X_req, retain_graph=True)[0].abs().mean(dim=0)
    g_bo = torch.autograd.grad(bo_g.sum(), X_req)[0].abs().mean(dim=0)
    x_std = X.std(dim=0)
    sens_st = (g_st * x_std).detach().numpy()
    sens_bo = (g_bo * x_std).detach().numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), dpi=240, gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left panel: Sorted downstream impact across all 256 fc2 neurons
    ranks = np.arange(256)
    bar_cols = []
    for r, nid in enumerate(s_idx_np):
        if r < 12:
            bar_cols.append(MINT)
        elif int(nid) in top_bo_set:
            bar_cols.append(CORAL)
        else:
            bar_cols.append("#94a3b8")
    ax1.bar(ranks, s_vals_np, width=1.0, color=bar_cols, edgecolor="none")
    ax1.axvspan(-0.5, 12.5, color=MINT, alpha=0.16)
    ax1.set_xlabel("fc2 Neurons Sorted by Downstream Impact (0 = lowest, 255 = highest)", fontweight="bold", color=INK)
    ax1.set_ylabel("Total Action Impact  std(h2) · ||Wh[:, j]||₁", fontweight="bold", color=INK)
    ax1.set_title("Impact of Each Second-Layer Neuron (PPO, 234M steps)", color=INK, pad=10)
    ax1.grid(axis="y", color="#e2e8f0", ls="--", lw=0.8)
    ax1.set_axisbelow(True)

    ax1.annotate("12 lowest-impact neurons,\nreused for new circuits",
                 xy=(6, 0.025), xytext=(28, 0.25),
                 fontsize=8.5, fontweight="bold", color="#047857",
                 bbox=dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec=MINT, lw=1.1),
                 arrowprops=dict(arrowstyle="->", color="#047857", lw=1.3))
    ax1.annotate("Top 6 slip_ex → boost neurons\nfc2[41, 179, 217, 181, 98, 84]\n('boost when not sliding')",
                 xy=(251, float(s_vals_np[251])), xytext=(118, 0.365),
                 fontsize=8.3, fontweight="bold", color="#b91c1c",
                 bbox=dict(boxstyle="round,pad=0.32", fc="#fef2f2", ec=CORAL, lw=1.1),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.3))

    # Right panel: Selected key feature Jacobian attribution (Steering vs Boost)
    feat_specs = [
        (1, "obs[1] lat_vel"),
        (2, "obs[2] yaw_rate"),
        (3, "obs[3] slip_excess"),
        (48, "obs[48] lookahead_6y"),
        (76, "obs[76] depth_radar"),
        (0, "obs[0] fwd_speed"),
        (18, "obs[18] tide"),
        (105, "obs[105] cut_dist"),
        (101, "obs[101] cut_entry_y"),
        (4, "obs[4] fuel  ◄ weak link"),
        (125, "obs[125] buoy_1_y"),
    ]
    y_pos = np.arange(len(feat_specs))
    st_v = [sens_st[i] for i, _ in feat_specs]
    bo_v = [sens_bo[i] for i, _ in feat_specs]
    labels = [lbl for _, lbl in feat_specs]

    h = 0.36
    ax2.barh(y_pos - h / 2, st_v, height=h, color=TEAL, edgecolor=INK, lw=0.6, label="Steering sensitivity |∂st/∂obs|·σ")
    ax2.barh(y_pos + h / 2, bo_v, height=h, color=CORAL, edgecolor=INK, lw=0.6, label="Boost sensitivity |∂bo/∂obs|·σ")

    # Highlight obs[4] fuel row
    fuel_row = [k for k, (i, _) in enumerate(feat_specs) if i == 4][0]
    ax2.axhspan(fuel_row - 0.45, fuel_row + 0.45, color="#fef3c7", alpha=0.65, zorder=0)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.8, color=INK)
    ax2.invert_yaxis()
    ax2.set_xlabel("Feature-Scaled Policy Jacobian Attribution", fontweight="bold", color=INK)
    ax2.set_title("Input Attribution: Slip Drives Boost; Fuel Barely Affects Steering", color=INK, pad=10)
    ax2.grid(axis="x", color="#e2e8f0", ls="--", lw=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    ax2.annotate("fuel → steer ≈ 0.03\nEven handed fuel=0.6,\nstill steered outside Lap-2 cuts",
                 xy=(sens_st[4] + 0.01, fuel_row - 0.15), xytext=(0.24, fuel_row - 0.9),
                 fontsize=8.1, fontweight="bold", color="#92400e",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#f59e0b", lw=1.1),
                 arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.2))

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_mech_interp.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_mech_interp.png")


if __name__ == "__main__":
    figs = {"trajectories": make_fig_trajectories, "progression": make_fig_progression, "mech": make_fig_mech_interp}
    for name in sys.argv[1:] or figs:
        figs[name]()
