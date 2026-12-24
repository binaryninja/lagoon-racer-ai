/**
 * Race vs RL AI as shipped: the real game code with its five network rivals and a stand-in for the human player.
 *
 *   node eval/versus_mode.mjs <idle|bot|ppo> <boat> <race>...     one JSON line per race
 *
 * idle never leaves the start, bot is a built-in Fierce boat, and ppo is the network in ./ppo.json (the header of
 * browser_matchups.mjs shows how to make it). The boat (0 Skipjack, 1 Marlin, 2 Barracuda) is the player's. A finish
 * time of 0 means the boat never got there. Slot 4 is the player, and the race stops when the five rivals are home.
 */
import vm from 'node:vm';import fs from 'node:fs';const [,,seat,boat,...races]=process.argv;
const once=(s,a,b)=>{if(s.split(a).length!==2)throw new Error('match: '+a.slice(0,50));return s.replace(a,()=>b)};
let h=fs.readFileSync(new URL('../game/lagoon-racer-ai.html',import.meta.url),'utf8');const end='let rlRadarOn = false;',code=h.slice(h.indexOf('const RL_DEC_F32'),h.indexOf(end));
h=once(h,end,`const DRV={${seat==='ppo'?`ppo:(()=>{const RL_PAYLOAD=${fs.readFileSync('ppo.json','utf8')};\n${code}return rlDriver})()`:''}};\n${end}`);
h=once(h,'const inp=b.fin?robot(b,dt):','const inp=b.fin||(b.me&&b.seat==="bot")?robot(b,dt):b.me&&b.seat==="ppo"?DRV.ppo(b):');
h=once(h,'{b.rlSlow=0;rescue(b)}','{b.rlSlow=0;b.nres=(b.nres||0)+1;rescue(b)}');
let seed=1;const M=Object.fromEntries(Object.getOwnPropertyNames(Math).map(k=>[k,Math[k]]));const rng=()=>{seed=(seed+0x6d2b79f5)|0;let t=Math.imul(seed^(seed>>>15),1|seed);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296};M.random=rng;
const ctx=new Proxy({}, {get:(_t,p)=>p==='createImageData'?(w,h)=>({data:new Uint8ClampedArray(w*h*4)}):p==='canvas'?{width:100,height:100}:()=>{}});
const el=()=>({width:300,height:200,hidden:false,textContent:'',innerHTML:'',style:{},dataset:{},firstChild:{data:''},classList:{add(){},remove(){},toggle(){},contains(){return false}},setAttribute(){},focus(){},blur(){},getContext:()=>ctx,getBoundingClientRect:()=>({left:0,top:0,width:1280,height:720}),addEventListener(){},replaceChildren(){},querySelector:()=>el(),querySelectorAll:()=>[],closest:()=>null,append(){}});
const els=new Map(),win={devicePixelRatio:1,AudioContext:null,webkitAudioContext:null,addEventListener(){},requestAnimationFrame(){},matchMedia:()=>({matches:false}),ResizeObserver:class{observe(){}},localStorage:{getItem:()=>null,setItem(){}},atob:s=>Buffer.from(s,'base64').toString('binary'),document:{getElementById:id=>{if(!els.has(id))els.set(id,el());return els.get(id)},createElement:()=>el(),querySelectorAll:()=>[],addEventListener(){},body:{classList:{toggle(){},contains(){return false}}},hidden:false,fonts:null},console:{log(){},warn(){}},Math:M,Float32Array,Int16Array,Uint8Array,Uint8ClampedArray,Map,Set,Array,Object,Number,String,Boolean,Error,JSON,setTimeout:()=>{}};
win.window=win;win.globalThis=win;vm.runInContext(h.match(/<script>([\s\S]*?)<\/script>/)[1],vm.createContext(win));const L=win.window.lagoon;L.hold(true);
const S0=[-60,-90,-142,-172,-224,-254];
for(const r of races.map(Number)){
  seed=500000+r*977+(+boat);const j=Array.from({length:6},()=>[(rng()*2-1)*12,(rng()*2-1)*10]);if(r===0)j.forEach(x=>x.fill(0)); // race 0 is the exact start
  L.set.rlMode='versus';L.set.boat=+boat;L.set.pace=2;L.begin();const bs=L.s.boats,me=L.s.me;
  bs.forEach((b,i)=>{const s=S0[i]+j[i][0],o=(i%2?1:-1)*46+j[i][1];L.put(s,o);const {x,y,a}=me;b._p={x,y,a,s}});
  bs.forEach(b=>{const {x,y,a,s}=b._p;Object.assign(b,{x,y,a,vx:0,vy:0,w:0,prog:s})});me.seat=seat;
  if(bs.filter(b=>b.rlRival).length!==5)throw new Error('expected five network rivals');
  while(L.s.state==='count')L.run(1);
  for(let t=0;t<120*115&&bs.some(b=>!b.me&&!b.fin);t++)L.run(1);
  console.log(JSON.stringify({seat,boat:+boat,race:r,fin:bs.map(b=>+b.fin.toFixed(3)),type:bs.map(b=>b.type),laps:bs.map(b=>b.lap),rescues:bs.map(b=>b.nres||0),end:bs.map(b=>[b.x|0,b.y|0])}))}
