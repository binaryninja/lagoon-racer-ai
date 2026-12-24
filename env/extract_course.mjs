#!/usr/bin/env node
/**
 * Extracts exact static course data (HM, NEAR, spline T, Q, VT, CUTS, buoys, BOATS, RIVALS)
 * and deterministic golden physics rollouts directly from the verbatim JS inside
 * `game/lagoon-racer.html` so the Python/GPU simulator has zero geometry or physics drift.
 */
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const HTML_PATH = path.join(ROOT, 'game/lagoon-racer.html');
const DATA_DIR = process.argv[2] || path.join(ROOT, 'data');
fs.mkdirSync(DATA_DIR, { recursive: true });

const html = fs.readFileSync(HTML_PATH, 'utf8');
const lines = html.split(/\r?\n/);

function sliceRange(startLine, endLine) {
  return lines.slice(startLine - 1, endLine).join('\n');
}

// Verify anchor comments so line slicing is guaranteed safe
if (!lines[122].includes('helpers') || !lines[177].includes('rays=')) {
  throw new Error('Unexpected line layout in Lagoon Racer.html (helpers/scenery)');
}
if (!lines[194].startsWith('const BOATS=') || !lines[196].startsWith('const RIVALS=')) {
  throw new Error('Unexpected line layout in Lagoon Racer.html (BOATS/RIVALS)');
}
if (!lines[299].startsWith('const TIDES=') || !lines[367].includes('toastT')) {
  throw new Error('Unexpected line layout in Lagoon Racer.html (race/step)');
}

// Extract verbatim code chunks
const chunk1 = sliceRange(124, 178); // helpers, spline T, Q, VT, CUTS, HM, NEAR, hAt, scenery/buoys
const chunk2 = sliceRange(195, 197); // BOATS, MINE, RIVALS
const chunk3 = sliceRange(300, 368); // TIDES, place, newRace, rank, human, robot, rescue, drive, step

const sandboxCode = `
${chunk1}
${chunk2}
const set = { boat: 1, pace: 2, mute: true };
let GLX = null;
const beep = () => {};
const thump = () => {};
const lapDone = () => {};
const boatImg = () => null;
${chunk3}

// Helper for deterministic external action injection (overrides human/robot during Trace A)
let externalActionFn = null;
function stepWithExternal(dt) {
  now += dt;
  time += dt;
  for (let idx = 0; idx < boats.length; idx++) {
    const b = boats[idx];
    const inp = externalActionFn(b, idx, time);
    drive(b, dt, inp);
  }
  for (let i = 0; i < boats.length; i++) {
    for (let j = i + 1; j < boats.length; j++) {
      const a = boats[i], b = boats[j], dx = b.x - a.x, dy = b.y - a.y, d = hypot(dx, dy);
      if (d < 34 && d > 0 && !a.ghost && !b.ghost) {
        const nx = dx / d, ny = dy / d, p = (34 - d) / 2, v = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny;
        a.x -= nx * p; a.y -= ny * p; b.x += nx * p; b.y += ny * p;
        if (v < 0) {
          const q = -v * .8;
          a.vx -= nx * q; a.vy -= ny * q; b.vx += nx * q; b.vy += ny * q;
        }
      }
    }
  }
  for (const u of buoys) {
    const x = u.x + u.ox, y = u.y + u.oy;
    for (const b of boats) {
      const dx = x - b.x, dy = y - b.y;
      if (abs(dx) < 26 && abs(dy) < 26) {
        const d = hypot(dx, dy) || 1;
        if (d < 24) {
          const v = max(60, (b.vx * dx + b.vy * dy) / d);
          u.vx += dx / d * v * .5; u.vy += dy / d * v * .5;
          if (!u.hit) { b.vx *= .965; b.vy *= .965; }
          u.hit = .4;
        }
      }
    }
    u.hit = max(0, (u.hit || 0) - dt);
    u.vx += (-u.ox * 22 - u.vx * 2.6) * dt;
    u.vy += (-u.oy * 22 - u.vy * 2.6) * dt;
    u.ox += u.vx * dt;
    u.oy += u.vy * dt;
  }
  rank();
  const ll = clamp(max(...boats.map(b => b.lap)), 0, LAPS - 1);
  if (ll > leadLap) leadLap = ll;
  const g = TIDES[leadLap];
  tide += clamp(g - tide, -.026 * dt, .026 * dt);
}

function resetBuoys() {
  for (const u of buoys) { u.ox = 0; u.oy = 0; u.vx = 0; u.vy = 0; u.hit = 0; }
}

function snapState() {
  return {
    time,
    tide,
    leadLap,
    boats: boats.map(b => ({
      x: b.x, y: b.y, a: b.a, vx: b.vx, vy: b.vy, w: b.w,
      prog: b.prog, lap: b.lap, fin: b.fin, fuel: b.fuel,
      slip: b.slip, boosting: b.boosting, stuck: b.stuck,
      lost: b.lost, ghost: b.ghost, rank: b.rank,
      cut: b.cut, cutI: b.cutI, burst: b.burst
    })),
    buoys_moved: buoys.map((u, idx) => [idx, u.ox, u.oy, u.vx, u.vy, u.hit || 0]).filter(r => Math.abs(r[1]) > 1e-6 || Math.abs(r[2]) > 1e-6 || r[5] > 0)
  };
}

globalThis.__EXPORT__ = {
  constants: { W, H, CS, GW, GH, LAPS, N, LEN, DS, TIDES },
  T, off: Array.from(off), Q_pts: Array.from({ length: N }, (_, i) => Q(i)), VT,
  CUTS: CUTS.map((c, idx) => {
    let maxH = -9;
    for (const p of c.pts) maxH = Math.max(maxH, hAt(p[0], p[1]));
    return {
      idx,
      from: c.from,
      to: c.to,
      a: c.a,
      z: c.z,
      maxH,
      entry: c.pts[c.a],
      exit: c.pts[c.z],
      pts: c.pts
    };
  }),
  buoys: buoys.map(u => ({ x: u.x, y: u.y, sd: u.sd })),
  BOATS,
  RIVALS: RIVALS.map(r => ({ name: r[0], type: r[1] })),
  HM,
  NEAR,
  hAt,
  runGoldenTraces() {
    const dt = 1 / 120;

    // Trace 1: Pure deterministic control inputs over 3,000 ticks (25s)
    // Exercises accel, hard drift + fuel charge, boost, boat-boat collision, buoy hit,
    // grounding on sand/shore, tide transition, and rescue.
    resetBuoys();
    set.boat = 1;
    set.pace = 2;
    state = 'race';
    newRace(false);
    // Zero out random burst so initial state is 100% deterministic
    boats.forEach((b, i) => { b.burst = 3.0 + i * 0.5; });
    const trace1_actions = [];
    const trace1_snaps = [snapState()];

    // 500 RL steps @ 20 Hz (frame_skip = 6 -> 3,000 physics ticks)
    for (let stepIdx = 0; stepIdx < 500; stepIdx++) {
      // Deterministic varied actions per boat
      const stepActs = boats.map((b, i) => {
        if (i === 4) {
          // Player boat: straight launch, then veer into pack/buoys, carve hard, boost, and test grounding
          if (stepIdx < 40) return { st: 0.0, th: 1.0, bo: false };
          if (stepIdx < 90) return { st: 0.85, th: 1.0, bo: false };
          if (stepIdx < 130) return { st: -0.75, th: 1.0, bo: true };
          if (stepIdx < 220) return { st: Math.sin(stepIdx * 0.11), th: 1.0, bo: (stepIdx % 25) < 10 };
          if (stepIdx < 300) return { st: 1.0, th: 1.0, bo: false }; // intentionally hits shore/buoys
          if (stepIdx < 380) return { st: -0.4, th: -0.5, bo: false }; // reverse / slow -> may trigger stuck
          return { st: Math.cos(stepIdx * 0.09) * 0.6, th: 1.0, bo: stepIdx > 430 };
        }
        // Other boats steer gently to follow spline + weave slightly to induce collisions
        const lookI = mod(floor(b.prog / DS + 4), N);
        const tgt = T[lookI];
        const e = wrapA(atan2(tgt.y - b.y, tgt.x - b.x) - b.a);
        const st = clamp(e * 2.2 + 0.15 * Math.sin(stepIdx * 0.15 + i), -1, 1);
        const th = 1.0;
        const bo = (stepIdx > 100 && stepIdx < 140 && i % 2 === 0);
        return { st, th, bo };
      });
      trace1_actions.push(stepActs);
      externalActionFn = (_b, idx) => stepActs[idx];
      for (let sub = 0; sub < 6; sub++) stepWithExternal(dt);
      if ((stepIdx + 1) % 10 === 0 || stepIdx < 5) {
        trace1_snaps.push({ rl_step: stepIdx + 1, ...snapState() });
      }
    }

    // Trace 2: Special shallow-water + cut + tide-drop + rescue stress test
    resetBuoys();
    state = 'race';
    newRace(false);
    // Place player right before Cut 0 (index 135) at mid tide (0.17) with full fuel
    place(boats[4], 135 * DS, 0);
    boats[4].prog = 135 * DS;
    boats[4].fuel = 1.0;
    // Place boat 0 right before Lap 1 finish to trigger tide transition!
    place(boats[0], (N - 5) * DS, 0);
    boats[0].prog = (N - 5) * DS;
    boats[0].vx = 350;
    // Place boat 1 far off-course to trigger lost->rescue
    boats[1].x = 100; boats[1].y = 100; boats[1].vx = 0; boats[1].vy = 0;
    tide = 0.22;
    const trace2_init = snapState();
    const trace2_actions = [];
    const trace2_snaps = [];
    for (let stepIdx = 0; stepIdx < 120; stepIdx++) {
      const stepActs = boats.map((b, i) => {
        if (i === 4) {
          // Aim toward Cut 0 midpoint (2300, 1650) then exit (2500, 1080) with boost
          const tgt = stepIdx < 45 ? [2300, 1650] : [2500, 1080];
          const e = wrapA(atan2(tgt[1] - b.y, tgt[0] - b.x) - b.a);
          return { st: clamp(e * 2.5, -1, 1), th: 1.0, bo: stepIdx >= 15 && stepIdx < 65 };
        }
        return { st: 0.0, th: 1.0, bo: false };
      });
      trace2_actions.push(stepActs);
      externalActionFn = (_b, idx) => stepActs[idx];
      for (let sub = 0; sub < 6; sub++) stepWithExternal(dt);
      if ((stepIdx + 1) % 6 === 0) trace2_snaps.push({ rl_step: stepIdx + 1, ...snapState() });
    }

    // Trace 3: Verbatim robot() AI parity check over 180 RL steps (9s) with deterministic Math.random
    resetBuoys();
    state = 'race';
    set.boat = 1;
    set.pace = 2;
    const origRand = Math.random;
    const detRand = seeded(12345);
    Math.random = detRand;
    newRace(false);
    // Make player also AI-driven here to check robot() on all 6 boats (but keep me=boats[4] for rubber-banding!)
    boats[4].ai = true;
    const trace3_init = snapState();
    const trace3_robot_outputs = [];
    const trace3_snaps = [];
    for (let tick = 0; tick < 600; tick++) {
      // Record exact robot() output at select ticks
      if (tick % 60 === 0) {
        trace3_snaps.push({ tick, ...snapState() });
      }
      step(dt);
    }
    trace3_snaps.push({ tick: 600, ...snapState() });
    Math.random = origRand;

    return {
      trace1: { actions: trace1_actions, snaps: trace1_snaps },
      trace2: { init: trace2_init, actions: trace2_actions, snaps: trace2_snaps },
      trace3: { init: trace3_init, snaps: trace3_snaps }
    };
  }
};
`;

const fakeEl = () => ({ textContent: '', classList: { add() {}, remove() {}, toggle() {} }, style: {} });
const context = vm.createContext({
  Math,
  Float32Array,
  Int16Array,
  Uint8Array,
  Map,
  Set,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Error,
  console,
  document: { getElementById: fakeEl },
  matchMedia: () => ({ matches: true }),
});

vm.runInContext(sandboxCode, context);
const exp = context.__EXPORT__;

// Write binary HM (Float32) and NEAR (Int16)
fs.writeFileSync(path.join(DATA_DIR, 'hm.f32'), Buffer.from(exp.HM.buffer, exp.HM.byteOffset, exp.HM.byteLength));
fs.writeFileSync(path.join(DATA_DIR, 'near.i16'), Buffer.from(exp.NEAR.buffer, exp.NEAR.byteOffset, exp.NEAR.byteLength));

// Write course metadata JSON
const meta = {
  ...exp.constants,
  T: exp.T,
  off: exp.off,
  Q_pts: exp.Q_pts,
  VT: exp.VT,
  CUTS: exp.CUTS,
  buoys: exp.buoys,
  BOATS: exp.BOATS,
  RIVALS: exp.RIVALS,
};
fs.writeFileSync(path.join(DATA_DIR, 'course_meta.json'), JSON.stringify(meta));

// Run and write golden traces
const golden = exp.runGoldenTraces();
fs.writeFileSync(path.join(DATA_DIR, 'golden_rollout.json'), JSON.stringify(golden));

console.log('Extracted course data successfully:');
console.log(`  HM: ${exp.HM.length} float32s (${exp.constants.GW}x${exp.constants.GH})`);
console.log(`  NEAR: ${exp.NEAR.length} int16s`);
console.log(`  Spline N=${exp.constants.N}, LEN=${exp.constants.LEN.toFixed(2)}, DS=${exp.constants.DS.toFixed(4)}`);
console.log(`  Buoys: ${exp.buoys.length}, Cuts: ${exp.CUTS.length}`);
exp.CUTS.forEach(c => {
  console.log(`  Cut ${c.idx}: from=${c.from} to=${c.to} a=${c.a} z=${c.z} maxH=${c.maxH.toFixed(4)} entry=[${c.entry.map(v=>v.toFixed(1))}] exit=[${c.exit.map(v=>v.toFixed(1))}]`);
});
console.log(`  Trace1 snaps: ${golden.trace1.snaps.length}, Trace2 snaps: ${golden.trace2.snaps.length}, Trace3 snaps: ${golden.trace3.snaps.length}`);
const t2End = golden.trace2.snaps[golden.trace2.snaps.length - 1];
console.log(`  Trace2 final: tide=${t2End.tide.toFixed(4)}, leadLap=${t2End.leadLap}, P4 prog=${t2End.boats[4].prog.toFixed(1)} (start ${(135*exp.constants.DS).toFixed(1)}), B1 rescued ghost=${t2End.boats[1].ghost.toFixed(2)}`);
