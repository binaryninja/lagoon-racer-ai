/**
 * Record the trained network driving, one frame at a time, through the game's own render loop at an exact 60 fps.
 * Randomness is seeded, so every run (and every parallel worker) sees the same race.
 *
 * usage: node figures/record_lap.mjs <out dir> <first frame> <last frame> [seed] [boat 0|1|2]
 * needs: npm install playwright-core, and Chrome (set CHROME if it is not at /usr/bin/google-chrome)
 *
 * The clip in the post is seed 24, frames 1588 to 3001, with the last 20 frames cross-faded into frames 1568 to 1587:
 *        node figures/record_lap.mjs out 1568 3001 24
 *
 *        frames count from the start of the race; pass 0 0 to only print lap times and the best frames to loop between
 */
import fs from 'node:fs';
import { chromium } from 'playwright-core';

const [out, first, last, seed = 7, boat = 2] = [process.argv[2], ...process.argv.slice(3).map(Number)];
fs.mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  executablePath: process.env.CHROME || '/usr/bin/google-chrome',
  args: ['--use-angle=gl-egl', '--ignore-gpu-blocklist', '--enable-gpu'],
});
const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 4 / 3 });
await page.addInitScript((s) => {
  let a = s >>> 0;
  Math.random = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let cb = null, clock = 0;
  window.requestAnimationFrame = (f) => ((cb = f), 1);
  window.__frame = () => { clock += 1000 / 60; const f = cb; cb = null; f?.(clock); };
}, seed);
await page.goto(new URL('../game/lagoon-racer-ai.html', import.meta.url).href);
await page.evaluate(() => document.fonts.ready);
await page.addStyleTag({ content: '#radarBtn,#mute,#pauseBtn{visibility:hidden!important}' });
const info = await page.evaluate((b) => {
  const c = document.createElement('canvas').getContext('webgl2'), e = c.getExtension('WEBGL_debug_renderer_info');
  const L = window.lagoon;
  Object.assign(L.set, { rlMode: 'watch', boat: b, pace: 2 });
  document.getElementById('radarBtn').click();
  L.begin();
  while (L.s.state === 'count') window.__frame();
  return { gpu: c.getParameter(e.UNMASKED_RENDERER_WEBGL), gl: L.s.gl, buttons: [...document.querySelectorAll('button')].map((x) => x.id).filter(Boolean) };
}, boat);
if (!last) {
  const r = await page.evaluate(() => {
    const L = window.lagoon, laps = [], tr = [];
    let f = 0;
    for (let lap = 0; !(L.s.me.fin > 0) && f < 8000; f++) {
      window.__frame();
      const { me, cam } = L.s;
      tr.push([cam.x, cam.y, cam.z * 1500, me.x, me.y, me.a * 60, me.vx * 0.15, me.vy * 0.15]);
      if (me.lap !== lap) { lap = me.lap; laps.push(f + 1); }
    }
    // find the pair of frames one lap apart where the boat and the camera line up best, for a clean loop
    let best = [1e9];
    for (let i = laps[0] - 120; i < laps[0] + 300; i++) for (let j = i + 1380; j < i + 1460; j++) {
      const d = Math.hypot(...tr[i - 1].map((v, k) => v - tr[j - 1][k]));
      if (d < best[0]) best = [d, i, j];
    }
    const cuts = L.CUTS.map((c) => {
      const m = [(c.pts[c.a][0] + c.pts[c.z][0]) / 2, (c.pts[c.a][1] + c.pts[c.z][1]) / 2];
      return Math.min(...tr.slice(best[1], best[2]).map((v) => Math.hypot(v[3] - m[0], v[4] - m[1]))) | 0;
    });
    return { finish: L.s.me.fin, laps: L.s.me.laps, lapEndFrames: laps, loop: { mismatch: best[0], from: best[1], to: best[2] }, closestToCuts: cuts };
  });
  console.log(JSON.stringify({ ...info, ...r }));
} else {
  await page.evaluate((n) => { for (let i = 0; i < n; i++) window.__frame(); }, first - 1);
  for (let f = first; f <= last; f++) {
    await page.evaluate(() => window.__frame());
    await page.screenshot({ path: `${out}/${String(f).padStart(5, '0')}.jpg`, type: 'jpeg', quality: 97 });
  }
  console.log(JSON.stringify({ first, last, t: await page.evaluate(() => [window.lagoon.s.time, window.lagoon.s.me.lap]) }));
}
await browser.close();
