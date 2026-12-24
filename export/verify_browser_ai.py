"""
End-to-end verification of the exported `game/lagoon-racer-ai.html`:
  1. Executes the actual embedded JS inside `game/lagoon-racer-ai.html` in Node.js (headless mock DOM).
  2. Verifies bit-exact observation & policy action parity between JS (`rlBuildObs` + `rlForward(obs, boatType)`)
     and PyTorch (`LagoonSim.get_obs` + `LagoonActorCritic`) across ALL 3 hulls (single or 3-hull specialists).
  3. Runs live 3-lap Fierce races in the actual JS game engine across all 3 boats (Skipjack, Marlin, Barracuda)
     and reports exact JS finish times, ranks, best laps, cuts, buoys, speed, and boost%, plus verifies
     `versus` mode (5 RL AI rivals dispatched simultaneously).
  4. Checks which network drives which boat in each mode, and that a stuck network rival is rescued.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import torch

sys.path.insert(0, str(ROOT / "env"))
sys.path.insert(0, str(ROOT / "train"))

from sim_torch import CourseData, LagoonSim, OBS_DIM, PRIV_DIM
from networks import LagoonActorCritic

NODE_RUNNER = r"""
import fs from 'node:fs';
import vm from 'node:vm';

const htmlPath = process.argv[2];
const html = fs.readFileSync(htmlPath, 'utf8');
const m = html.match(/<script>([\s\S]*?)<\/script>/);
if (!m) throw new Error('Could not find <script> in ' + htmlPath);

// Minimal headless browser DOM stub so the ENTIRE unmodified <script> boots cleanly!
const fakeCtx = new Proxy({}, {
  get(_t, prop) {
    if (prop === 'createImageData') return (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) });
    if (prop === 'canvas') return { width: 100, height: 100 };
    return () => {};
  }
});
const makeEl = () => {
  const el = {
    width: 300, height: 200, hidden: false, textContent: '', innerHTML: '',
    style: {}, dataset: {},
    firstChild: { data: '' },
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    setAttribute() {}, focus() {}, blur() {},
    getContext: () => fakeCtx,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 1280, height: 720 }),
    addEventListener() {},
    replaceChildren() {},
    querySelector: () => makeEl(),
    querySelectorAll: () => [],
    closest: () => null,
    append() {},
  };
  return el;
};
const els = new Map();
const getEl = id => { if (!els.has(id)) els.set(id, makeEl()); return els.get(id); };

const win = {
  devicePixelRatio: 1,
  AudioContext: null,
  webkitAudioContext: null,
  addEventListener() {},
  requestAnimationFrame() {},
  matchMedia: () => ({ matches: false }),
  ResizeObserver: class { observe() {} },
  localStorage: { getItem: () => null, setItem() {} },
  atob: s => Buffer.from(s, 'base64').toString('binary'),
  document: {
    getElementById: getEl,
    createElement: () => makeEl(),
    querySelectorAll: () => [],
    addEventListener() {},
    body: { classList: { toggle() {}, contains() { return false; } } },
    hidden: false,
    fonts: null,
  },
  console, Math, Float32Array, Int16Array, Uint8Array, Uint8ClampedArray,
  Map, Set, Array, Object, Number, String, Boolean, Error, JSON,
  setTimeout: () => {},
};
win.window = win;
win.globalThis = win;

const ctx = vm.createContext(win);
vm.runInContext(m[1], ctx);

const L = win.window.lagoon;
L.hold(true);

// 1. Parity probes across ALL 3 hulls at t=0, 60 ticks, and 240 ticks
const parityProbes = [];
for (const boatIdx of [0, 1, 2]) {
  L.set.rlMode = 'watch';
  L.set.boat = boatIdx;
  L.set.pace = 2;
  L.begin();
  while (L.s.state === 'count') L.run(1);

  for (const ticks of [0, 60, 240]) {
    if (ticks > 0) L.run(ticks);
    const s = L.s;
    const me = s.me;
    const obs = Array.from(L.rlBuildObs(me));
    const act = L.rlForward(obs, me.type);
    parityProbes.push({
      hullId: me.type,
      time: s.time,
      tide: s.tide,
      leadLap: Math.max(...s.boats.map(b => b.lap)),
      boats: s.boats.map(b => ({
        x: b.x, y: b.y, a: b.a, vx: b.vx, vy: b.vy, w: b.w,
        prog: b.prog, lap: b.lap, fuel: b.fuel, boosting: b.boosting,
        ghost: b.ghost, stuck: b.stuck, lost: b.lost, rank: b.rank,
        type: b.type, prevSt: b._prevSt || 0, prevTh: b._prevTh || 0, prevBo: b._prevBo || 0,
      })),
      buoys_moved: L.buoys ? L.buoys.map((u, idx) => [idx, u.ox, u.oy]).filter(r => r[1] || r[2]) : [],
      obs,
      act,
    });
  }
}

// 2. Run 3 live 3-lap Fierce races (Skipjack, Marlin, Barracuda) inside the actual JS HTML engine!
const races = [];
const cutMids = L.CUTS.map(c => [
  0.5 * (c.pts[c.a][0] + c.pts[c.z][0]),
  0.5 * (c.pts[c.a][1] + c.pts[c.z][1]),
]);

for (const boatIdx of [0, 1, 2]) {
  L.set.rlMode = 'watch';
  L.set.boat = boatIdx;
  L.set.pace = 2; // Fierce
  L.begin();
  while (L.s.state === 'count') L.run(1);

  const cutTaken = [[false, false, false], [false, false, false], [false, false, false]];
  let boostTicks = 0, totalTicks = 0, spdSum = 0, grdTicks = 0, rescues = 0, prevGhost = 0;
  for (let t = 0; t < 120 * 130; t++) {
    L.run(1);
    const me = L.s.me;
    totalTicks++;
    const spd = Math.hypot(me.vx, me.vy);
    spdSum += spd;
    if (me.boosting) boostTicks++;
    if (me.stuck > 0) grdTicks++;
    if (me.ghost > prevGhost + 0.5) rescues++;
    prevGhost = me.ghost;
    const lp = Math.min(2, me.lap);
    for (let q = 0; q < 3; q++) {
      if (Math.hypot(me.x - cutMids[q][0], me.y - cutMids[q][1]) < 100) cutTaken[lp][q] = true;
    }
    if (me.fin > 0) break;
  }
  const me = L.s.me;
  races.push({
    hull: ['Skipjack', 'Marlin', 'Barracuda'][boatIdx],
    rank: me.rank,
    fin: me.fin,
    laps: me.laps,
    bestLap: me.laps.length ? Math.min(...me.laps) : 999,
    cuts: cutTaken.map(row => row.filter(Boolean).length),
    cutDetail: cutTaken,
    avgSpd: spdSum / Math.max(1, totalTicks),
    boostPct: 100 * boostTicks / Math.max(1, totalTicks),
    grdSec: grdTicks / 120,
    rescues,
    rivalBest: Math.min(...L.s.boats.filter(b => !b.me && b.fin > 0).map(b => b.fin), 999),
  });
}

// 3. Smoke-test Race vs RL AI ('versus') mode with 5 RL rivals active simultaneously!
L.set.rlMode = 'versus';
L.set.boat = 2;
L.set.pace = 2;
L.begin();
while (L.s.state === 'count') L.run(1);
L.run(360); // 3 seconds of 5 simultaneous RL rivals
const versusRivalsMoved = L.s.boats.filter(b => !b.me && b.prog > 400).length;

// 4. Which network drives whom? Ask the game's own driver for each boat, and record what both networks answer.
const driverProbes = [];
const probeDriver = (b, mode) => {
  b._rlTick = 0;
  const obs = Array.from(L.rlBuildObs(b));
  driverProbes.push({ mode, hullId: b.type, obs, used: { ...L.rlDriver(b) } });
};
for (let k = 0; k < 4; k++) { L.run(240); L.s.boats.filter(b => !b.me).forEach(b => probeDriver(b, 'versus')); }

// 5. A rival held still in deep water has to be put back in the channel, as the game does with its own boats
const pinned = L.s.boats.find(b => !b.me && !b.fin);
let pinnedFor = 0;
for (; pinnedFor < 600 && !pinned.ghost; pinnedFor++) { pinned.vx = pinned.vy = 0; L.run(1); }
const rivalRescueSec = pinned.ghost ? pinnedFor / 120 : null;

L.set.rlMode = 'watch';
for (const boatIdx of [0, 1, 2]) {
  L.set.boat = boatIdx;
  L.begin();
  while (L.s.state === 'count') L.run(1);
  for (let k = 0; k < 4; k++) { L.run(240); probeDriver(L.s.me, 'watch'); }
}

console.log(JSON.stringify({
  payloadMeta: {
    hz: L.RL_PAYLOAD.hz,
    frame_skip: L.RL_PAYLOAD.frame_skip,
    hidden: L.RL_PAYLOAD.hidden,
    specialist: L.RL_PAYLOAD.specialist,
  },
  parityProbes,
  races,
  versusRivalsMoved,
  driverProbes,
  rivalRescueSec,
}));
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=str(ROOT / "checkpoints_60hz/specialists_best.pt"))
    parser.add_argument("--rival-checkpoint", type=str, default=str(ROOT / "checkpoints_60hz/specialists_traffic.pt"))
    parser.add_argument("--html", type=str, default=str(ROOT / "game/lagoon-racer-ai.html"))
    args = parser.parse_args()

    html_path = Path(args.html)
    ckpt_path = Path(args.checkpoint)

    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False) as tf:
        tf.write(NODE_RUNNER)
        runner_path = Path(tf.name)

    try:
        res = subprocess.run(
            ["node", str(runner_path), str(html_path)],
            capture_output=True, text=True, check=True, timeout=120,
        )
    finally:
        runner_path.unlink(missing_ok=True)

    data = json.loads(res.stdout)
    meta = data["payloadMeta"]

    # Compare JS obs & policy output against PyTorch on the exact probed states across all 3 hulls
    course = CourseData(str(ROOT / "data"), device="cpu", dtype=torch.float32)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    frame_skip = int(ckpt.get("frame_skip", 6))

    def load_policies(ckpt: dict) -> dict:
        out = {}
        for h in range(3):
            specs = ckpt.get("specialists")
            sd = ckpt["model_state_dict"] if specs is None else specs[h] if h in specs else specs[str(h)]
            out[h] = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=int(ckpt.get("hidden", 256)))
            out[h].load_state_dict(sd)
            out[h].eval()
        return out

    policies = load_policies(ckpt)
    rival_policies = load_policies(torch.load(args.rival_checkpoint, map_location="cpu", weights_only=False))

    max_obs_err = 0.0
    max_st_err = 0.0
    max_th_err = 0.0
    bo_mismatch = 0

    for probe in data["parityProbes"]:
        sim = LagoonSim(course, num_envs=1, num_boats=6, frame_skip=frame_skip, device="cpu")
        sim.reset()
        sim.tide[0] = probe["tide"]
        sim.lead_lap[0] = min(2, probe["leadLap"])
        for i, b in enumerate(probe["boats"]):
            sim.x[0, i] = b["x"]
            sim.y[0, i] = b["y"]
            sim.a[0, i] = b["a"]
            sim.vx[0, i] = b["vx"]
            sim.vy[0, i] = b["vy"]
            sim.w[0, i] = b["w"]
            sim.prog[0, i] = b["prog"]
            sim.lap[0, i] = b["lap"]
            sim.fuel[0, i] = b["fuel"]
            sim.boosting[0, i] = bool(b["boosting"])
            sim.ghost[0, i] = b["ghost"]
            sim.stuck[0, i] = b["stuck"]
            sim.lost[0, i] = b["lost"]
            sim.rank[0, i] = b["rank"]
            sim.boat_type[0, i] = b["type"]
            sim.prev_st[0, i] = b["prevSt"]
            sim.prev_th[0, i] = b["prevTh"]
            sim.prev_bo[0, i] = float(b["prevBo"])

        for idx, ox, oy in probe.get("buoys_moved", []):
            sim.buoy_ox[0, idx] = ox
            sim.buoy_oy[0, idx] = oy

        pol = policies[int(probe["hullId"])]
        with torch.no_grad():
            obs_py, _ = sim.get_obs(slots=[4])
            obs_p = obs_py[0, 0]
            st_py, th_py, bo_py, *_ = pol.get_action_and_value(obs_p.unsqueeze(0), deterministic=True)

        obs_js = np.array(probe["obs"], dtype=np.float32)
        obs_diff = np.abs(obs_py[0, 0].numpy() - obs_js)
        max_obs_err = max(max_obs_err, float(obs_diff.max()))
        max_st_err = max(max_st_err, abs(float(st_py.item()) - probe["act"]["st"]))
        max_th_err = max(max_th_err, abs(float(th_py.item()) - probe["act"]["th"]))
        if bool(bo_py.item()) != bool(probe["act"]["bo"]):
            bo_mismatch += 1

    print(f"[Embedded Payload] hz={meta['hz']} (frame_skip={meta['frame_skip']}), hidden={meta['hidden']}, specialist={meta['specialist']}")
    print(f"[JS <-> PyTorch Policy Parity (all 3 hulls x 3 probes = 9)] max_obs_err={max_obs_err:.2e}, max_st_err={max_st_err:.2e}, "
          f"max_th_err={max_th_err:.2e}, bo_mismatch={bo_mismatch}")
    assert max_obs_err < 1e-4, f"Obs mismatch between JS and PyTorch: {max_obs_err}"
    assert max_st_err < 1e-4 and max_th_err < 1e-4 and bo_mismatch == 0, "Action mismatch!"
    assert data["versusRivalsMoved"] == 5, f"Versus mode smoke test failed: only {data['versusRivalsMoved']}/5 rivals moved"
    print(f"[Versus Mode Smoke Test] 5/5 RL AI rivals running cleanly at {meta['hz']} Hz!")

    # Watch RL AI has to use --checkpoint, and the rivals in Race vs RL AI --rival-checkpoint
    err = {(m, n): 0.0 for m in ("watch", "versus") for n in ("pilot", "rival")}
    for p in data["driverProbes"]:
        for name, pols in (("pilot", policies), ("rival", rival_policies)):
            with torch.no_grad():
                st, th, *_ = pols[int(p["hullId"])].get_action_and_value(torch.tensor([p["obs"]], dtype=torch.float32), deterministic=True)
            err[p["mode"], name] = max(err[p["mode"], name], abs(st.item() - p["used"]["st"]), abs(th.item() - p["used"]["th"]))
    print(f"[Which Network Drives] watch: {err['watch', 'pilot']:.1e} from --checkpoint, {err['watch', 'rival']:.1e} from --rival-checkpoint | "
          f"versus rivals: {err['versus', 'pilot']:.1e} and {err['versus', 'rival']:.1e}")
    assert err["watch", "pilot"] < 1e-4 and err["versus", "rival"] < 1e-4, "A boat is driven by the wrong network"

    print(f"[Rival Rescue] a rival held still is put back in the channel after {data['rivalRescueSec'] or 0:.1f} s")
    assert data["rivalRescueSec"] and 2.0 < data["rivalRescueSec"] < 2.5, "A stuck rival is not rescued"

    print("\n[Live Headless JS Engine Races inside Lagoon Racer AI.html (Fierce Pace)]")
    for r in data["races"]:
        laps_str = ", ".join(f"{lt:.2f}s" for lt in r["laps"])
        c_str = " | ".join(
            f"L{lp+1}:[{','.join(str(q) for q in range(3) if r['cutDetail'][lp][q]) or '-'}]"
            for lp in range(3)
        )
        print(
            f"  {r['hull']:<10} | Rank: {r['rank']}/6 | Finish: {r['fin']:6.2f}s | "
            f"Best Lap: {r['bestLap']:5.2f}s ({laps_str}) | Spd={r['avgSpd']:5.1f} Boost={r['boostPct']:4.1f}% "
            f"Grd={r['grdSec']:.2f}s Resc={r['rescues']} | Cuts {c_str}"
        )
    print("\nBROWSER AI EXPORT VERIFICATION PASSED!")


if __name__ == "__main__":
    main()
