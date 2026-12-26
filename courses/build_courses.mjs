#!/usr/bin/env node
/**
 * Builds, validates, and extracts the 10 extra Lagoon Racer courses using the EXACT verbatim
 * spline, heightmap (HM), nearest-index (NEAR), buoy, and physics code from `game/lagoon-racer.html`.
 *
 * Outputs:
 *   courses/course_defs.json          (compact definitions for multi-course HTML export)
 *   courses/<course_id>/hm.f32        (700x467 Float32 heightmap)
 *   courses/<course_id>/near.i16      (700x467 Int16 nearest spline index)
 *   courses/<course_id>/course_meta.json
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const HTML_PATH = new URL('../game/lagoon-racer.html', import.meta.url);
const OUT_ROOT = path.dirname(fileURLToPath(import.meta.url));
fs.mkdirSync(OUT_ROOT, { recursive: true });

const html = fs.readFileSync(HTML_PATH, 'utf8');
const lines = html.split(/\r?\n/);
const sliceRange = (a, b) => lines.slice(a - 1, b).join('\n');

// Verify anchor lines in Lagoon Racer.html
if (!lines[122].includes('helpers') || !lines[177].includes('rays=')) {
  throw new Error('Unexpected line layout in Lagoon Racer.html');
}

const chunk1Raw = sliceRange(124, 178);
const chunk2 = sliceRange(195, 197);
const chunk3 = sliceRange(300, 368);

/**
 * 10 extra courses with distinct directions (CW vs CCW), channel widths, corner profiles,
 * shortcut phases, and terrain seeds.
 * World: W=4200, H=2802. Keep all CP comfortably inside superellipse r < 0.84 and
 * non-adjacent channels separated by >= 320 units.
 */
const NEW_COURSES = [
  {
    id: 'c1_serpent',
    name: 'Serpent Shoals',
    tagline: 'Clockwise alternating S-bends through shifting coral reefs',
    seed: 29,
    // Clockwise on screen: starts top-left heading RIGHT, drops east, snakes back & forth, returns up west
    CP: [
      [1150, 440, 132], [1850, 420, 135], [2600, 430, 132], [3300, 500, 128],
      [3660, 820, 122], [3560, 1220, 118], [3080, 1340, 116], [2600, 1140, 116],
      [2120, 1020, 118], [1640, 1140, 116], [1480, 1520, 118], [1940, 1680, 116],
      [2520, 1660, 118], [3120, 1740, 120], [3540, 2020, 124], [3340, 2360, 128],
      [2680, 2400, 132], [1950, 2380, 132], [1260, 2360, 128], [760, 2120, 124],
      [620, 1680, 120], [920, 1320, 118], [620, 960, 122], [720, 560, 128],
    ],
    // 3 hairpin cuts across bends:
    // Cut 0: east bend [3300,500]->[3660,820]->[3560,1220]->[3080,1340]
    // Cut 1: mid-west loop [2120,1020]->[1640,1140]->[1480,1520]->[1940,1680]->[2520,1660]
    // Cut 2: SE hairpin [3120,1740]->[3540,2020]->[3340,2360]->[2680,2400] (shallowest 0.135)
    CUTS: [
      [[3120, 480], [3300, 760], [3280, 1080], [3060, 1340]],
      [[2060, 1030], [1920, 1240], [1940, 1480], [2200, 1670]],
      [[3000, 1730], [3180, 1950], [3150, 2190], [2840, 2395]],
    ],
    huts: [[8, 4, -1], [95, 4, 1], [240, 4, -1], [380, 4, 1]],
  },
  {
    id: 'c2_trident',
    name: 'Trident Bay',
    tagline: 'Three deep peninsulas with massive high-risk hairpin shortcuts',
    seed: 47,
    // CCW: starts bottom-left heading RIGHT, 3 massive deep hairpin fingers (SE, North, West)
    CP: [
      [1150, 2400, 138], [1850, 2420, 142], [2560, 2380, 138], [3260, 2320, 132],
      [3660, 2000, 126], [3580, 1580, 120], [3060, 1540, 118], [2620, 1820, 118],
      [2300, 1500, 122], [2620, 1140, 120], [3220, 1080, 122], [3620, 800, 126],
      [3380, 440, 130], [2740, 420, 128], [2280, 620, 120], [2020, 1040, 118],
      [1640, 1040, 118], [1480, 600, 122], [1040, 420, 130], [600, 580, 130],
      [540, 1040, 126], [960, 1280, 118], [1340, 1540, 118], [1020, 1860, 122],
      [580, 1980, 128], [640, 2320, 132],
    ],
    // 3 big peninsula cuts:
    // Cut 0: SE hairpin around [2620,1820]->[2300,1500]->[2620,1140]
    // Cut 1: North peninsula around [2280,620]->[2020,1040]->[1640,1040]->[1480,600]
    // Cut 2: West peninsula around [960,1280]->[1340,1540]->[1020,1860] (shallowest 0.135)
    CUTS: [
      [[2940, 1575], [2690, 1540], [2670, 1320], [2880, 1110]],
      [[2420, 520], [2060, 570], [1680, 570], [1320, 490]],
      [[640, 1130], [820, 1410], [840, 1690], [650, 1960]],
    ],
    huts: [[10, 4, 1], [155, 4, 1], [295, 4, -1], [420, 4, 1]],
  },
  {
    id: 'c3_speedway',
    name: 'Coral Speedway',
    tagline: 'Blistering wide reef sweepers plunging into a tight center chicane',
    seed: 73,
    // CW: huge fast wide outer arcs (w=145-160) broken by a sharp inner lagoon chicane (w=104)
    CP: [
      [1400, 420, 155], [2200, 400, 158], [3020, 460, 152], [3580, 740, 145],
      [3720, 1260, 145], [3560, 1820, 142], [3120, 2240, 142], [2480, 2380, 145],
      [1820, 2320, 138], [1480, 1980, 114], [1860, 1660, 106], [2440, 1740, 106],
      [2780, 1400, 106], [2400, 1080, 106], [1800, 1180, 108], [1340, 1480, 114],
      [960, 1880, 132], [620, 2140, 138], [490, 1740, 142], [520, 1140, 145],
      [740, 620, 150],
    ],
    // 3 fast cuts:
    // Cut 0: South-to-chicane hairpin [2480,2380]->[1820,2320]->[1480,1980]->[1860,1660]
    // Cut 1: Inner chicane east hairpin [1860,1660]->[2440,1740]->[2780,1400]->[2400,1080]
    // Cut 2: SW hairpin [1340,1480]->[960,1880]->[620,2140]->[490,1740] (shallowest 0.135)
    CUTS: [
      [[2320, 2365], [2020, 2110], [1930, 1880], [2060, 1685]],
      [[2160, 1720], [2370, 1500], [2360, 1280], [2140, 1115]],
      [[1020, 1820], [820, 1740], [660, 1620], [500, 1400]],
    ],
    huts: [[6, 5, -1], [115, 4, -1], [245, 3, 1], [395, 4, -1]],
  },
  {
    id: 'c4_labyrinth',
    name: 'Atoll Labyrinth',
    tagline: 'Longest narrow archipelago gauntlet with relentless switchbacks',
    seed: 109,
    // CCW: dense winding narrow channel (w=100-118), longest track ~14,100u
    CP: [
      [980, 2400, 115], [1660, 2420, 116], [2380, 2400, 115], [3120, 2380, 114],
      [3640, 2120, 112], [3580, 1740, 108], [3060, 1780, 104], [2540, 1980, 104],
      [2040, 1860, 104], [2140, 1480, 104], [2720, 1380, 104], [3340, 1300, 106],
      [3680, 960, 110], [3520, 540, 112], [2960, 440, 112], [2500, 680, 106],
      [2260, 1040, 104], [1820, 1060, 104], [1620, 660, 106], [1180, 440, 112],
      [660, 520, 114], [520, 920, 110], [920, 1120, 104], [1340, 1360, 104],
      [1120, 1720, 104], [620, 1780, 110], [560, 2180, 114],
    ],
    // 3 tight labyrinth cuts:
    // Cut 0: SE S-bend [3120,2380]->[3640,2120]->[3580,1740]->[3060,1780]
    // Cut 1: Central-north valley [2960,440]->[2500,680]->[2260,1040]->[1820,1060]->[1620,660]->[1180,440]
    // Cut 2: West bend [920,1120]->[1340,1360]->[1120,1720]->[620,1780] (shallowest 0.135)
    CUTS: [
      [[3080, 2380], [3320, 2150], [3310, 1920], [3040, 1785]],
      [[2720, 540], [2280, 610], [1840, 610], [1400, 520]],
      [[840, 1085], [890, 1320], [870, 1560], [680, 1770]],
    ],
    huts: [[8, 4, 1], [140, 4, 1], [275, 4, -1], [410, 4, 1]],
  },
  {
    id: 'c5_twin_reef',
    name: 'Twin Reef',
    tagline: 'Asymmetric dual-basin circuit with back-to-back late-lap boost cuts',
    seed: 137,
    // CW: West basin -> northern crossing -> East basin -> back-to-back south/west hairpins
    CP: [
      [880, 520, 136], [1560, 440, 140], [2260, 460, 138], [2960, 460, 136],
      [3520, 660, 130], [3680, 1120, 126], [3360, 1500, 120], [2820, 1360, 118],
      [2560, 960, 118], [2140, 1080, 122], [2160, 1540, 122], [2680, 1840, 122],
      [3240, 1960, 124], [3440, 2320, 128], [2840, 2420, 132], [2180, 2340, 128],
      [1660, 2060, 120], [1260, 2340, 126], [680, 2280, 130], [540, 1840, 126],
      [960, 1620, 118], [1460, 1560, 118], [1420, 1140, 120], [880, 1100, 126],
      [560, 820, 132],
    ],
    // Cut 0 (early, ~0.18): East cape [2960,460]->[3520,660]->[3680,1120]->[3360,1500]->[2820,1360]
    // Cut 1 (mid,   ~0.46): South-East lobe [2680,1840]->[3240,1960]->[3440,2320]->[2840,2420]
    // Cut 2 (late,  ~0.82): West reef lobe [960,1620]->[1460,1560]->[1420,1140]->[880,1100] (shallowest 0.135)
    CUTS: [
      [[3020, 470], [3260, 770], [3250, 1120], [2960, 1410]],
      [[2700, 1845], [3020, 2020], [3060, 2240], [2840, 2415]],
      [[980, 1615], [1160, 1440], [1160, 1240], [920, 1110]],
    ],
    huts: [[12, 4, -1], [120, 4, 1], [270, 4, -1], [410, 4, -1]],
  },
  // ---- second set: shapes the first five do not cover (sweeper, star, vertical comb, coil, hourglass) ----
  {
    id: 'c6_horseshoe',
    name: 'Horseshoe Key',
    tagline: 'Flat-out sweepers around one giant bay, there and back again',
    seed: 163,
    // CW: long outer sweep, tight tip hairpin, then back along the inside of the same horseshoe.
    // Cut 0: SW tip. Cut 1: straight over the mouth of the inner cove. Cut 2: NW tip just before the line (shallowest 0.135)
    CP: [
      [1450, 385, 152], [2100, 375, 156], [2750, 410, 156], [3300, 620, 152], [3640, 1010, 150], [3710, 1460, 150],
      [3560, 1920, 150], [3180, 2270, 152], [2600, 2420, 154], [1900, 2425, 152], [1200, 2410, 146], [720, 2370, 134],
      [500, 2140, 126], [700, 1910, 126], [1200, 1870, 132], [1800, 1920, 138], [2420, 1920, 140], [2880, 1730, 138],
      [3080, 1370, 136], [2920, 1010, 132], [2540, 940, 124], [2280, 1200, 120], [2040, 1430, 120], [1760, 1290, 120], [1600, 960, 122],
      [1200, 870, 126], [720, 860, 126], [500, 640, 128], [720, 430, 138],
    ],
    CUTS: [
      [[1250, 2410], [960, 2270], [960, 2030], [1250, 1875]],
      [[2720, 945], [2350, 830], [2000, 830], [1500, 910]],
      [[1200, 870], [920, 760], [920, 530], [1180, 390]],
    ],
    huts: [[8, 4, -1], [120, 4, -1], [255, 4, 1], [400, 4, 1]],
  },
  {
    id: 'c7_starfish',
    name: 'Starfish Cay',
    tagline: 'Five-armed sprint with a hairpin at every fingertip',
    seed: 191,
    // CCW: shortest lap, ~11,500u. Channel traces a five-armed star: arm tips turn left, valleys turn right.
    // Cut 0: SE arm. Cut 1: east arm. Cut 2: SW arm, the last bend before the line (shallowest 0.135)
    CP: [
      [2100, 1960, 130], [2640, 2150, 126], [3120, 2430, 124], [3440, 2300, 120], [3300, 1980, 118],
      [2960, 1620, 118], [3260, 1300, 118], [3680, 1130, 120], [3700, 760, 120], [3260, 720, 118], [2720, 960, 118],
      [2400, 780, 118], [2360, 440, 120], [2080, 290, 122], [1800, 450, 120], [1760, 800, 118],
      [1440, 960, 118], [920, 720, 118], [500, 780, 120], [510, 1150, 120], [940, 1310, 118], [1240, 1620, 118],
      [920, 1980, 118], [780, 2300, 120], [1080, 2430, 124], [1560, 2140, 128],
    ],
    CUTS: [
      [[2700, 2190], [2940, 2200], [3060, 2090], [3040, 1700]],
      [[3300, 1290], [3380, 1100], [3320, 900], [3050, 810]],
      [[1160, 1700], [1080, 1960], [1180, 2190], [1450, 2210]],
    ],
    huts: [[6, 4, 1], [120, 4, 1], [300, 4, 1], [400, 4, 1]],
  },
  {
    id: 'c8_mangrove',
    name: 'Mangrove Comb',
    tagline: 'Tall north-south switchbacks, then one long blast home',
    seed: 223,
    // CW: south straight heading LEFT, then vertical fingers of uneven height across to the east side.
    // Cut 0: west finger top. Cut 1: tall middle finger top. Cut 2: bottom of the short east valley (shallowest 0.135)
    CP: [
      [2700, 2420, 142], [2050, 2430, 146], [1400, 2420, 142], [820, 2330, 130], [560, 2000, 120], [530, 1450, 116], [530, 900, 114],
      [770, 520, 112], [1080, 660, 110], [1140, 1100, 108], [1160, 1580, 108], [1430, 1900, 108], [1720, 1640, 108],
      [1730, 1080, 108], [1760, 580, 110], [2060, 320, 112], [2360, 560, 110], [2380, 980, 108], [2410, 1340, 108],
      [2700, 1600, 108], [2990, 1340, 108], [3010, 900, 108], [3110, 560, 110], [3420, 440, 114], [3680, 760, 116], [3710, 1350, 118], [3660, 1950, 124], [3300, 2340, 134],
    ],
    CUTS: [
      [[530, 1060], [660, 850], [960, 850], [1145, 1120]],
      [[1735, 1000], [1880, 720], [2230, 700], [2380, 980]],
      [[2385, 1060], [2530, 1310], [2860, 1310], [3000, 1060]],
    ],
    huts: [[8, 4, 1], [70, 4, -1], [205, 4, 1], [395, 4, 1]],
  },
  {
    id: 'c9_nautilus',
    name: 'Nautilus Coil',
    tagline: 'Spiral into the eye of the shell and unwind back out',
    seed: 251,
    // CCW: outer whorl winds in, hairpin in the eye, inner whorl unwinds. Longest lap, ~15,000u.
    // Authored unmirrored, then flipped in x so the coil winds in anticlockwise.
    // Cut 0: the eye. Cut 1: inner whorl turn. Cut 2: shell mouth just before the line (shallowest 0.135)
    CP: [
      [2480, 385, 138], [2950, 440, 136], [3400, 660, 134], [3660, 1010, 132], [3720, 1450, 132], [3570, 1920, 132], [3160, 2280, 134],
      [2560, 2425, 134], [1880, 2430, 132], [1280, 2330, 130], [860, 2030, 128], [740, 1620, 126], [920, 1250, 122], [1360, 1100, 116], [1840, 1120, 112],
      [2260, 1190, 110], [2470, 1400, 110], [2270, 1620, 110], [1820, 1600, 110], [1400, 1500, 110],
      [1130, 1700, 112], [1300, 1970, 112], [1720, 2030, 116], [2300, 2030, 118], [2840, 1900, 120], [3190, 1590, 120], [3220, 1190, 120], [2960, 880, 120],
      [2480, 770, 118], [1980, 780, 116], [1640, 590, 118], [1850, 395, 130],
    ].map(([x, y, w]) => [4200 - x, y, w]),
    CUTS: [
      [[1840, 1120], [2150, 1230], [2150, 1500], [1840, 1605]],
      [[1800, 1595], [1440, 1690], [1480, 1870], [1800, 2030]],
      [[2520, 780], [2080, 680], [2050, 520], [2230, 385]],
    ].map(c => c.map(([x, y]) => [4200 - x, y])),
    huts: [[10, 4, 1], [100, 4, 1], [190, 4, 1], [385, 4, 1]],
  },
  {
    id: 'c10_hourglass',
    name: 'Hourglass Narrows',
    tagline: 'Two wide-open basins joined by a pinched, slanted waist',
    seed: 283,
    // CCW: widest water (w=160) for passing in each basin, narrowest (w=102) through the waist, twice a lap.
    // Cut 0: SE tip. Cut 1: NE tip. Cut 2: NW tip (shallowest 0.135)
    CP: [
      [1400, 2420, 156], [2050, 2430, 160], [2750, 2420, 158], [3340, 2370, 146], [3670, 2120, 132], [3480, 1860, 122], [3060, 1840, 114], [2680, 1690, 106],
      [2400, 1400, 102], [2310, 1090, 106], [2560, 910, 114], [2980, 930, 118], [3440, 960, 122], [3690, 700, 130], [3380, 440, 146],
      [2800, 385, 158], [2150, 380, 160], [1450, 390, 156], [840, 440, 146], [510, 700, 132], [720, 960, 122], [1160, 960, 114], [1530, 1110, 106],
      [1800, 1400, 102], [1880, 1710, 106], [1630, 1890, 114], [1200, 1870, 118], [760, 1850, 122], [510, 2100, 130], [820, 2360, 146],
    ],
    CUTS: [
      [[2960, 2410], [3260, 2260], [3260, 2010], [3000, 1820]],
      [[2960, 930], [3260, 800], [3260, 560], [2920, 395]],
      [[1240, 400], [930, 550], [930, 800], [1200, 965]],
    ],
    huts: [[8, 4, 1], [150, 4, 1], [250, 4, -1], [385, 4, 1]],
  },
];

function buildAndValidate(course) {
  // Replace seed, CP, CUTS, and huts in exact verbatim chunk1
  let c1 = chunk1Raw;
  c1 = c1.replace(/const rnd=seeded\(11\)/, `const rnd=seeded(${course.seed})`);
  c1 = c1.replace(/const CP=\[\[[\s\S]*?\]\];/, `const CP=${JSON.stringify(course.CP)};`);
  c1 = c1.replace(
    /const CUTS=\[\[\[[\s\S]*?\]\]\]\.map/,
    `const CUTS=${JSON.stringify(course.CUTS)}.map`
  );
  c1 = c1.replace(
    /\[\[8,5,1\],\[60,4,1\],\[250,4,-1\],\[362,4,1\]\]\.forEach/,
    `${JSON.stringify(course.huts)}.forEach`
  );

  const sandboxCode = `
${c1}
${chunk2}
const set = { boat: 1, pace: 2, mute: true };
let GLX = null;
const beep = () => {};
const thump = () => {};
const lapDone = () => {};
const boatImg = () => null;
${chunk3}

function runRobotBaseline(seeds = 4) {
  const dt = 1 / 120;
  const times = [], bestLaps = [], rescues = [], groundSec = [];
  const origRand = Math.random;
  for (let sd = 0; sd < seeds; sd++) {
    for (const u of buoys) { u.ox = 0; u.oy = 0; u.vx = 0; u.vy = 0; u.hit = 0; }
    Math.random = seeded(7000 + sd * 31);
    set.boat = 1; set.pace = 2; state = 'race';
    newRace(false);
    boats[4].ai = true;
    boats[4].skill = 1.05; // Fierce winner skill
    let gTicks = 0, resc = 0, prevGhost = 0;
    for (let tick = 0; tick < 120 * 150; tick++) {
      step(dt);
      if (boats[4].dep < 0.012 && boats[4].fin === 0) gTicks++;
      if (boats[4].ghost > prevGhost + 0.5) resc++;
      prevGhost = boats[4].ghost;
      if (boats[4].fin > 0) break;
    }
    times.push(boats[4].fin > 0 ? boats[4].fin : 999);
    bestLaps.push(boats[4].laps.length ? Math.min(...boats[4].laps) : 999);
    rescues.push(resc);
    groundSec.push(gTicks / 120);
  }
  Math.random = origRand;
  const mean = arr => arr.reduce((a, b) => a + b, 0) / arr.length;
  return {
    fierce_time: mean(times),
    fierce_best_lap: mean(bestLaps),
    fierce_rescues: mean(rescues),
    fierce_ground_s: mean(groundSec),
  };
}

// Compute geometric diagnostics
let signedArea = 0;
let maxSuperR = 0;
for (let i = 0; i < N; i++) {
  const p = T[i], q = T[(i + 1) % N];
  signedArea += (p.x * q.y - q.x * p.y) * 0.5;
  const r = (Math.abs(p.x / W * 2 - 1) ** 4 + Math.abs(p.y / H * 2 - 1) ** 4) ** 0.25;
  if (r > maxSuperR) maxSuperR = r;
}
// Minimum clearance between non-adjacent spline segments (gap >= 30 indices)
let minNonAdjDist = 1e9, minPair = [0, 0];
for (let i = 0; i < N; i++) {
  for (let j = i + 30; j < N; j++) {
    if (N - (j - i) < 30) continue;
    const d = Math.hypot(T[i].x - T[j].x, T[i].y - T[j].y);
    if (d < minNonAdjDist) { minNonAdjDist = d; minPair = [i, j]; }
  }
}

const cutsInfo = CUTS.map((c, idx) => {
  let maxH = -9;
  for (const p of c.pts) maxH = Math.max(maxH, hAt(p[0], p[1]));
  const fwdIdx = mod(c.to - c.from, N);
  const mainDist = (fwdIdx + 10) * DS; // c.pts spans p(from-5)..p(to+5)
  let cutDist = 0;
  for (let k = 0; k < c.pts.length - 1; k++) {
    cutDist += Math.hypot(c.pts[k + 1][0] - c.pts[k][0], c.pts[k + 1][1] - c.pts[k][1]);
  }
  // Check actual entry/exit validity
  const valid = c.a > 0 && c.z > c.a + 3 && c.z < c.pts.length - 1 && fwdIdx >= 15 && fwdIdx <= 140;
  // Progress jumps above 13.5% of a lap are ignored by drive(), which then rescues the boat mid-cut
  let maxJump = 0;
  for (let k = 1; k < c.pts.length; k++) {
    const a = NEAR[cell(c.pts[k - 1][0], c.pts[k - 1][1])], b = NEAR[cell(c.pts[k][0], c.pts[k][1])];
    maxJump = Math.max(maxJump, Math.abs(mod(b - a + N / 2, N) - N / 2) / (N * .135));
  }
  return {
    idx,
    from: c.from,
    to: c.to,
    a: c.a,
    z: c.z,
    fwdIdx,
    saved: mainDist - cutDist,
    maxH,
    maxJump,
    valid,
    entry: c.pts[Math.max(0, Math.min(c.pts.length - 1, c.a))],
    exit: c.pts[Math.max(0, Math.min(c.pts.length - 1, c.z))],
    pts: c.pts,
  };
});

globalThis.__OUT__ = {
  constants: { W, H, CS, GW, GH, LAPS, N, LEN, DS, TIDES },
  T, off: Array.from(off), Q_pts: Array.from({ length: N }, (_, i) => Q(i)), VT,
  CUTS: cutsInfo,
  buoys: buoys.map(u => ({ x: u.x, y: u.y, sd: u.sd })),
  BOATS,
  RIVALS: RIVALS.map(r => ({ name: r[0], type: r[1] })),
  HM, NEAR,
  diag: {
    direction: signedArea > 0 ? 'CW' : 'CCW',
    maxSuperR,
    minNonAdjDist,
    minPair,
    numBuoys: buoys.length,
    minW: Math.min(...T.map(p => p.w)),
    maxW: Math.max(...T.map(p => p.w)),
  },
  baseline: runRobotBaseline(4),
};
`;

  const fakeEl = () => ({ textContent: '', classList: { add() {}, remove() {}, toggle() {} }, style: {} });
  const ctx = vm.createContext({
    Math, Float32Array, Int16Array, Uint8Array, Map, Set, Array, Object, Number, String, Boolean, Error, console,
    document: { getElementById: fakeEl },
    matchMedia: () => ({ matches: true }),
  });
  vm.runInContext(sandboxCode, ctx);
  return ctx.__OUT__;
}

const manifest = [];
let allOk = true;

for (const course of NEW_COURSES) {
  const out = buildAndValidate(course);
  const d = out.diag;
  const b = out.baseline;
  const issues = [];
  if (d.maxSuperR > 0.86) issues.push(`maxSuperR=${d.maxSuperR.toFixed(3)} > 0.86`);
  if (d.minNonAdjDist < 280) issues.push(`minNonAdjDist=${d.minNonAdjDist.toFixed(1)} < 280 at ${d.minPair}`);
  if (d.numBuoys > 160) issues.push(`numBuoys=${d.numBuoys} > 160`);
  if (b.fierce_time > 200 || b.fierce_rescues > 0.5) issues.push(`robot baseline issue: time=${b.fierce_time.toFixed(1)} resc=${b.fierce_rescues.toFixed(2)}`);
  for (const c of out.CUTS) {
    if (!c.valid) issues.push(`Cut ${c.idx} invalid (a=${c.a}, z=${c.z}, fwdIdx=${c.fwdIdx})`);
    if (c.saved < 180) issues.push(`Cut ${c.idx} small saving (${c.saved.toFixed(0)}u)`);
    if (c.maxH < 0.07 || c.maxH > 0.155) issues.push(`Cut ${c.idx} maxH=${c.maxH.toFixed(3)} out of [0.07, 0.155]`);
  }

  const jumps = out.CUTS.map(c => c.maxJump);
  out.CUTS.forEach(c => delete c.maxJump); // keep course_meta.json's schema unchanged
  jumps.forEach((j, i) => { if (j > 0.85) issues.push(`Cut ${i} progress jump at ${(j * 100).toFixed(0)}% of the game's limit`); });

  const cDir = path.join(OUT_ROOT, course.id);
  fs.mkdirSync(cDir, { recursive: true });
  fs.writeFileSync(path.join(cDir, 'hm.f32'), Buffer.from(out.HM.buffer, out.HM.byteOffset, out.HM.byteLength));
  fs.writeFileSync(path.join(cDir, 'near.i16'), Buffer.from(out.NEAR.buffer, out.NEAR.byteOffset, out.NEAR.byteLength));
  const meta = {
    id: course.id,
    name: course.name,
    tagline: course.tagline,
    seed: course.seed,
    direction: d.direction,
    baseline: b,
    ...out.constants,
    T: out.T,
    off: out.off,
    Q_pts: out.Q_pts,
    VT: out.VT,
    CUTS: out.CUTS,
    buoys: out.buoys,
    BOATS: out.BOATS,
    RIVALS: out.RIVALS,
  };
  fs.writeFileSync(path.join(cDir, 'course_meta.json'), JSON.stringify(meta));

  manifest.push({
    ...course,
    direction: d.direction,
    LEN: +out.constants.LEN.toFixed(1),
    numBuoys: d.numBuoys,
    minW: +d.minW.toFixed(1),
    maxW: +d.maxW.toFixed(1),
    baseline: b,
    cuts: out.CUTS.map(c => ({ idx: c.idx, from: c.from, to: c.to, saved: +c.saved.toFixed(0), maxH: +c.maxH.toFixed(4) })),
  });

  const status = issues.length === 0 ? 'OK' : `WARN: ${issues.join('; ')}`;
  if (issues.length > 0) allOk = false;
  console.log(`\n[${course.id}] ${course.name} (${d.direction}) | LEN=${out.constants.LEN.toFixed(0)} | w=${d.minW.toFixed(0)}-${d.maxW.toFixed(0)} | buoys=${d.numBuoys} | minDist=${d.minNonAdjDist.toFixed(0)} | maxR=${d.maxSuperR.toFixed(3)}`);
  console.log(`  Built-in Fierce AI: ${b.fierce_time.toFixed(2)}s (best lap ${b.fierce_best_lap.toFixed(2)}s, resc=${b.fierce_rescues.toFixed(2)}, grd=${b.fierce_ground_s.toFixed(2)}s)`);
  for (const c of out.CUTS) {
    console.log(`  Cut ${c.idx}: ${c.from}->${c.to} (dIdx=${c.fwdIdx}, phase=${(c.from/480).toFixed(2)}) a=${c.a} z=${c.z} saved=${c.saved.toFixed(0)}u maxH=${c.maxH.toFixed(4)}`);
  }
  console.log(`  Status: ${status}`);
}

fs.writeFileSync(path.join(OUT_ROOT, 'course_defs.json'), JSON.stringify(manifest, null, 2));
console.log(`\nDone building ${NEW_COURSES.length} courses. All clean: ${allOk}`);
process.exit(allOk ? 0 : 1);
