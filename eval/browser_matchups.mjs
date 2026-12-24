/**
 * Race any mix of networks in the real game code, without graphics or a GPU.
 *
 * Six comma-separated drivers in grid order: "-" is a built-in rival, "final" is the network inside the game, and any
 * other name is loaded from <name>.json. Every network drives the same boat (0 Skipjack, 1 Marlin, 2 Barracuda).
 * Starts depend only on the boat and race number, so different line-ups can be compared race by race.
 *
 *   python -c "import sys,json,pathlib; sys.path.insert(0,'export'); from to_browser import extract_actor_payload as x; \
 *     print(json.dumps(x(pathlib.Path('checkpoints_60hz/specialists_traffic.pt'))))" > traffic.json
 *   (the same with checkpoints/best_pre_wsp.pt for ppo.json)
 *   node eval/browser_matchups.mjs ppo,ppo,ppo,ppo,traffic,ppo 2 0 1 2     # Barracuda, races 0 to 2, one JSON line each
 */
import vm from 'node:vm';import fs from 'node:fs';
const [,,lineup,boat,...races]=process.argv,who=lineup.split(',').map(x=>x==='-'?null:x),extra=[...new Set(who)].filter(x=>x&&x!=='final');
if(who.length!==6||!races.length)throw new Error('usage: browser_matchups.mjs <six drivers> <boat> <race>...');
const once=(s,a,b)=>{if(s.split(a).length!==2)throw new Error('match: '+a.slice(0,50));return s.replace(a,()=>b)};
let h=fs.readFileSync(new URL('../game/lagoon-racer-ai.html',import.meta.url),'utf8');const end='let rlRadarOn = false;',code=h.slice(h.indexOf('const RL_DEC_F32'),h.indexOf(end));
h=once(h,end,`const DRV={final:rlDriver,${extra.map(n=>`${n}:(()=>{const RL_PAYLOAD=${fs.readFileSync(n+'.json','utf8')};\n${code}return rlDriver})()`).join(',')}};\n${end}`);
h=once(h,'const inp=b.fin?robot(b,dt):','const inp=b.fin?robot(b,dt):b.drv?DRV[b.drv](b):');
let seed=1;const M=Object.fromEntries(Object.getOwnPropertyNames(Math).map(k=>[k,Math[k]]));const rng=()=>{seed=(seed+0x6d2b79f5)|0;let t=Math.imul(seed^(seed>>>15),1|seed);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296};M.random=rng;
const ctx=new Proxy({}, {get:(_t,p)=>p==='createImageData'?(w,h)=>({data:new Uint8ClampedArray(w*h*4)}):p==='canvas'?{width:100,height:100}:()=>{}});
const el=()=>({width:300,height:200,hidden:false,textContent:'',innerHTML:'',style:{},dataset:{},firstChild:{data:''},classList:{add(){},remove(){},toggle(){},contains(){return false}},setAttribute(){},focus(){},blur(){},getContext:()=>ctx,getBoundingClientRect:()=>({left:0,top:0,width:1280,height:720}),addEventListener(){},replaceChildren(){},querySelector:()=>el(),querySelectorAll:()=>[],closest:()=>null,append(){}});
const els=new Map(),win={devicePixelRatio:1,AudioContext:null,webkitAudioContext:null,addEventListener(){},requestAnimationFrame(){},matchMedia:()=>({matches:false}),ResizeObserver:class{observe(){}},localStorage:{getItem:()=>null,setItem(){}},atob:s=>Buffer.from(s,'base64').toString('binary'),document:{getElementById:id=>{if(!els.has(id))els.set(id,el());return els.get(id)},createElement:()=>el(),querySelectorAll:()=>[],addEventListener(){},body:{classList:{toggle(){},contains(){return false}}},hidden:false,fonts:null},console:{log(){},warn(){}},Math:M,Float32Array,Int16Array,Uint8Array,Uint8ClampedArray,Map,Set,Array,Object,Number,String,Boolean,Error,JSON,setTimeout:()=>{}};
win.window=win;win.globalThis=win;vm.runInContext(h.match(/<script>([\s\S]*?)<\/script>/)[1],vm.createContext(win));const L=win.window.lagoon;L.hold(true);
const level=who.slice(0,4).every(x=>!x)&&who[5],S0=[-60,-90,-142,-172,-224,level?-224:-254];
for(const r of races.map(Number)){
  seed=100000+r*977+(+boat);const j=Array.from({length:6},()=>[(rng()*2-1)*12,(rng()*2-1)*10]);
  L.set.rlMode='watch';L.set.boat=+boat;L.set.pace=2;L.begin();const bs=L.s.boats,me=L.s.me;
  // place every boat with the shared start jitter, using the game's own placement on the player's boat and copying it over
  bs.forEach((b,i)=>{const s=S0[i]+j[i][0],o=(i%2?1:-1)*46+j[i][1];L.put(s,o);const {x,y,a}=me;Object.assign(b,{_p:{x,y,a,s}})});
  bs.forEach((b,i)=>{const {x,y,a,s}=b._p;Object.assign(b,{x,y,a,vx:0,vy:0,w:0,prog:s});if(who[i]){Object.assign(b,{drv:who[i],ai:false,skill:1,lane:0,type:+boat})}});
  while(L.s.state==='count')L.run(1);
  const live=()=>bs.some((b,i)=>who[i]&&!b.fin);
  for(let t=0;t<120*115&&live();t++)L.run(1);
  console.log(JSON.stringify({boat:+boat,race:r,who,fin:bs.map(b=>+b.fin.toFixed(3)),laps:bs.map(b=>b.laps.map(x=>+x.toFixed(2))),end:bs.map(b=>[b.x|0,b.y|0])}))}
