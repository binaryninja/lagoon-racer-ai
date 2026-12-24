/**
 * Record the final network racing the best network trained with PPO alone, frame by frame at an exact 60 fps.
 *
 * Both drive a Barracuda in the same Fierce race and start level, in place of one of the five usual rivals. The game
 * file is not changed: the second network is added in memory and runs through a copy of the game's own driver code.
 * Randomness is seeded, so every run (and every parallel worker) sees the same race.
 *
 * needs: npm install playwright-core, and Chrome (set CHROME if it is not at /usr/bin/google-chrome)
 *
 *   python -c "import sys,json,pathlib; sys.path.insert(0,'export'); from to_browser import extract_actor_payload as x; \
 *     print(json.dumps(x(pathlib.Path('checkpoints/best_pre_wsp.pt'))))" > ppo.json
 *   node figures/record_duel.mjs ppo.json scan 0 144         # lap times and gaps for seeds 0 to 143
 *   node figures/record_duel.mjs ppo.json out 1426 3149 34   # frames 1426 to 3149 of the race with seed 34
 *
 * That is the clip in the post: lap 2 of a race whose 2.56 s lead is close to the 2.50 s median of those 144. Frames 1426 to 1449
 * are only used to cross-fade the end into the start:
 *
 *   ffmpeg -framerate 60 -start_number 1450 -i out/%05d.jpg -framerate 60 -start_number 1426 -t 0.4 -i out/%05d.jpg \
 *     -filter_complex "[0][1]xfade=duration=0.4:offset=27.9333,scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p" \
 *     -c:v libx264 -preset slow -crf 32 -g 120 -movflags +faststart -an winning-lap.mp4
 */
import fs from 'node:fs';
import { chromium } from 'playwright-core';

const [ppoFile, out, first, last, seed] = [...process.argv.slice(2, 4), ...process.argv.slice(4).map(Number)];
const PPO = { main: '#ffd21f', dark: '#7a5a00', trim: '#1b1b1b', hat: '#1b1b1b', no: '2' };

const swap = (s, a, b) => {
  if (s.split(a).length !== 2) throw new Error(`expected exactly one match: ${a.slice(0, 60)}`);
  return s.replace(a, () => b);
};
let html = fs.readFileSync(new URL('../game/lagoon-racer-ai.html', import.meta.url), 'utf8');
const end = 'let rlRadarOn = false;';
const driver = html.slice(html.indexOf('const RL_DEC_F32'), html.indexOf(end));
html = swap(html, end, `const ppoDriver=(()=>{const RL_PAYLOAD=${fs.readFileSync(ppoFile, 'utf8')};\n${driver}return rlDriver})();

/* gap between the two boats, read at fixed points along the course and outside the shortcuts */
const MARK=LEN/36,inCut=s=>CUTS.some(c=>{const i=mod(s,LEN)/DS;return i>c.from-14&&i<c.to+14});let passed=[],gap=null,gapAt=0;
const duelGap=(a,b)=>{for(let k=passed.length;k*MARK<=a.prog;k++)passed.push(time);
  const k=floor(b.prog/MARK);if(k>gapAt&&k>0&&passed[k]!==undefined&&!inCut(k*MARK)){gapAt=k;gap=time-passed[k]}};
/* camera that keeps both boats in view */
const duelLook=(dt,a,b)=>{const L=.42,px=[a.x,b.x,a.x+a.vx*L,b.x+b.vx*L],py=[a.y,b.y,a.y+a.vy*L,b.y+b.vy*L];
  const x0=min(...px),x1=max(...px),y0=min(...py),y1=max(...py),zz=min(sqrt(vw*vh)/830,(vw-330)/(x1-x0+1),(vh-190)/(y1-y0+1));
  const k=1-exp(-dt*3.2),lag=1/3.2;cam.z=lerp(cam.z,zz,1-exp(-dt*(zz<cam.z?2.6:1.1)));
  cam.x=lerp(cam.x,(x0+x1)/2+(a.vx+b.vx)/2*lag,k);cam.y=lerp(cam.y,(y0+y1)/2+(a.vy+b.vy)/2*lag,k)};
const duelTags=(g,a,b)=>{g.setTransform(dp,0,0,dp,0,0);g.textBaseline='middle';g.textAlign='left';
  const tag=(o,t,extra,bg,fg)=>{g.font='700 21px "Barlow Semi Condensed",sans-serif';const w1=g.measureText(t).width,w2=extra?g.measureText(extra).width+18:0,w=w1+22+w2;
    const x=(o.x-cam.x)*z+vw/2,y=(o.y-cam.y)*z+vh/2,below=o===(a.y>b.y?a:b),h=31,ty=below?y+34*z+12:y-34*z-12-h,tx=clamp(x-w/2,ty<180?166:ty>400?120:6,vw-w-(ty<130?176:6)),ax=clamp(x,tx+12,tx+w-12);
    g.fillStyle='rgba(3,30,40,.35)';g.beginPath();g.roundRect(tx+2,ty+3,w,h,8);g.fill();
    g.fillStyle=bg;g.beginPath();g.roundRect(tx,ty,w,h,8);g.fill();g.beginPath();if(below){g.moveTo(ax-7,ty+1);g.lineTo(ax,ty-8);g.lineTo(ax+7,ty+1)}else{g.moveTo(ax-7,ty+h-1);g.lineTo(ax,ty+h+8);g.lineTo(ax+7,ty+h-1)}g.fill();
    g.fillStyle=fg;g.fillText(t,tx+11,ty+h/2+1);
    if(extra){g.fillStyle='#06323c';g.beginPath();g.roundRect(tx+w-w2,ty+3,w2-3,h-6,6);g.fill();g.fillStyle='#fff';g.fillText(extra,tx+w-w2+7.5,ty+h/2+1)}};
  tag(b,'PPO only',gap===null?'':(gap<0?'\\u2212':'+')+abs(gap).toFixed(1)+' s','#ffd21f','#1b1b1b');tag(a,'PPO + weight edits','','#e23a24','#fff')};
const rival=()=>me&&boats.find(b=>b.ppo);
${end}`);
html = swap(html, 'const inp=b.fin?robot(b,dt):', 'const inp=b.fin?robot(b,dt):b.ppo?ppoDriver(b):');
html = swap(html, 'me=demo?null:mine;', `me=demo?null:mine;if(!demo){boats[5]={name:'PPO only',type:set.boat,col:${JSON.stringify(PPO)},ai:false,ppo:true,skill:1,lane:0,me:false};passed=[];gap=null;gapAt=0}`);
html = swap(html, 'const s=-60-floor(i/2)*82-(i%2)*30;', 'const s=-60-floor(i/2)*82-(!demo&&i>3?0:(i%2)*30);');
html = swap(html, 'const look=(dt,snap)=>{', "const look=(dt,snap)=>{const pp=rival();if(pp&&!snap&&state!=='menu')return duelLook(dt,me,pp);");
html = swap(html, "if(!$('hud').hidden)hud()};", "const pp=rival();if(pp){duelGap(me,pp);duelTags(g,me,pp)}if(!$('hud').hidden)hud()};");
html = swap(html, 'o.me?13:8', '(o.me||o.ppo)?13:8');
html = swap(html, 'o.me?10:6', '(o.me||o.ppo)?10:6');
html = swap(html, 'sort((a,c)=>(a.me?1:0)-(c.me?1:0))', 'sort((a,c)=>(a.me?2:a.ppo?1:0)-(c.me?2:c.ppo?1:0))');
html = html.replace('</style>', '#radarBtn,#mute,#pauseBtn,#rlBadge,#toast,#boost,#boostBtn{visibility:hidden!important}</style>');

const browser = await chromium.launch({
  executablePath: process.env.CHROME || '/usr/bin/google-chrome',
  args: ['--use-angle=gl-egl', '--ignore-gpu-blocklist', '--enable-gpu'],
});
const start = async (s) => {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 4 / 3 });
  page.on('pageerror', (e) => { console.error(e.message); process.exitCode = 1; });
  await page.addInitScript((sd) => {
    let a = sd >>> 0;
    Math.random = () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    let cb = null, clock = 0;
    window.requestAnimationFrame = (f) => ((cb = f), 1);
    window.__frame = () => { clock += 1000 / 60; const f = cb; cb = null; f?.(clock); };
  }, s);
  await page.route('http://duel.local/', (r) => r.fulfill({ contentType: 'text/html', body: html }));
  await page.goto('http://duel.local/');
  await page.evaluate(() => document.fonts.ready);
  await page.evaluate(() => {
    const L = window.lagoon;
    Object.assign(L.set, { rlMode: 'watch', boat: 2, pace: 2 });
    L.begin();
    while (L.s.state === 'count') window.__frame();
  });
  return page;
};

if (out === 'scan') {
  for (let s = first; s < last; s++) {
    const page = await start(s);
    console.log(JSON.stringify(await page.evaluate((sd) => {
      const L = window.lagoon, a = L.s.me, b = L.s.boats.find((x) => x.ppo), at = [[], []];
      for (let f = 1; f < 6900 && !(a.fin && b.fin); f++) {
        window.__frame();
        [a, b].forEach((o, i) => { if (o.lap > at[i].length) at[i].push(f); });
      }
      const r = (x) => +x.toFixed(2);
      return { seed: sd, gl: L.s.gl, final: r(a.fin), ppo: r(b.fin), lead: r(b.fin - a.fin), finalLaps: a.laps.map(r), ppoLaps: b.laps.map(r), finalLapFrames: at[0], ppoLapFrames: at[1] };
    }, s)));
    await page.close();
  }
} else {
  fs.mkdirSync(out, { recursive: true });
  const page = await start(seed);
  await page.evaluate((n) => { for (let i = 0; i < n; i++) window.__frame(); }, first - 1);
  for (let f = first; f <= last; f++) {
    await page.evaluate(() => window.__frame());
    await page.screenshot({ path: `${out}/${String(f).padStart(5, '0')}.jpg`, type: 'jpeg', quality: 97 });
  }
}
await browser.close();
