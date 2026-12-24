import fs from 'node:fs'; import vm from 'node:vm';
// usage: node eval/browser_races.mjs <hull 0|1|2> <races>
const [,, hull, n] = process.argv; const html=fs.readFileSync(new URL('../game/lagoon-racer-ai.html',import.meta.url),'utf8'); const m=html.match(/<script>([\s\S]*?)<\/script>/);
const fakeCtx=new Proxy({}, {get:(_t,p)=>p==='createImageData'?(w,h)=>({data:new Uint8ClampedArray(w*h*4)}):p==='canvas'?{width:100,height:100}:()=>{}});
const makeEl=()=>({width:300,height:200,hidden:false,textContent:'',innerHTML:'',style:{},dataset:{},firstChild:{data:''},classList:{add(){},remove(){},toggle(){},contains(){return false}},setAttribute(){},focus(){},blur(){},getContext:()=>fakeCtx,getBoundingClientRect:()=>({left:0,top:0,width:1280,height:720}),addEventListener(){},replaceChildren(){},querySelector:()=>makeEl(),querySelectorAll:()=>[],closest:()=>null,append(){}});
const els=new Map(); const win={devicePixelRatio:1,AudioContext:null,webkitAudioContext:null,addEventListener(){},requestAnimationFrame(){},matchMedia:()=>({matches:false}),ResizeObserver:class{observe(){}},localStorage:{getItem:()=>null,setItem(){}},atob:s=>Buffer.from(s,'base64').toString('binary'),document:{getElementById:id=>{if(!els.has(id))els.set(id,makeEl());return els.get(id)},createElement:()=>makeEl(),querySelectorAll:()=>[],addEventListener(){},body:{classList:{toggle(){},contains(){return false}}},hidden:false,fonts:null},console:{log(){},warn(){}},Math,Float32Array,Int16Array,Uint8Array,Uint8ClampedArray,Map,Set,Array,Object,Number,String,Boolean,Error,JSON,setTimeout:()=>{}};
win.window=win;win.globalThis=win;vm.runInContext(m[1],vm.createContext(win));const L=win.window.lagoon;L.hold(true);
const fins=[],best=[],spd=[],rk=[];let freq=[];
for(let r=0;r<+n;r++){L.set.rlMode='watch';L.set.boat=+hull;L.set.pace=2;L.begin();while(L.s.state==='count')L.run(1);const b=L.s.me;let s=0,k=0;const sl=[];
 for(let t=0;t<120*115&&!(b.fin>0);t++){L.run(1);const v=Math.hypot(b.vx,b.vy);s+=v;k++;if(t%6===0)sl.push(-b.vx*Math.sin(b.a)+b.vy*Math.cos(b.a))}
 fins.push(b.fin);best.push(Math.min(...b.laps));spd.push(s/k);rk.push(b.rank);
 if(r===0){const N=sl.length,mean=sl.reduce((a,c)=>a+c)/N;let P=[];for(let f=.3;f<=5;f+=.05){let c=0,d=0;for(let i=0;i<N;i++){const a=2*Math.PI*f*i*.05;c+=(sl[i]-mean)*Math.cos(a);d+=(sl[i]-mean)*Math.sin(a)}P.push([+f.toFixed(2),Math.round((c*c+d*d)/N)])}P.sort((a,b)=>b[1]-a[1]);freq=P.slice(0,6)}}
const mean=a=>a.reduce((x,y)=>x+y)/a.length;
console.log(JSON.stringify({hull:+hull,n:+n,mean:+mean(fins).toFixed(2),min:+Math.min(...fins).toFixed(2),max:+Math.max(...fins).toFixed(2),meanBestLap:+mean(best).toFixed(2),fastestLap:+Math.min(...best).toFixed(2),spd:+mean(spd).toFixed(1),wins:rk.filter(x=>x===1).length,slipFreqs:freq}));
