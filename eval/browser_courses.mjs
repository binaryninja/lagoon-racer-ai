import fs from 'node:fs'; import vm from 'node:vm';
// usage: node eval/browser_courses.mjs <course id> <boat 0|1|2> <races>     the five-course network in the real game code
const [,, course, hull, n] = process.argv; const html=fs.readFileSync(new URL('../game/lagoon-racer-11-courses.html',import.meta.url),'utf8'); const m=html.match(/<script>([\s\S]*?)<\/script>/);
const fakeCtx=new Proxy({}, {get:(_t,p)=>p==='createImageData'?(w,h)=>({data:new Uint8ClampedArray(w*h*4)}):p==='canvas'?{width:100,height:100}:()=>{}});
const makeEl=()=>({width:300,height:200,hidden:false,textContent:'',innerHTML:'',style:{},dataset:{},firstChild:{data:''},classList:{add(){},remove(){},toggle(){},contains(){return false}},setAttribute(){},focus(){},blur(){},getContext:()=>fakeCtx,getBoundingClientRect:()=>({left:0,top:0,width:1280,height:720}),addEventListener(){},replaceChildren(){},querySelector:()=>makeEl(),querySelectorAll:()=>[],closest:()=>null,append(){}});
const els=new Map(); const win={location:{hash:'#'+course,reload(){}},devicePixelRatio:1,AudioContext:null,webkitAudioContext:null,addEventListener(){},requestAnimationFrame(){},matchMedia:()=>({matches:false}),ResizeObserver:class{observe(){}},localStorage:{getItem:()=>null,setItem(){}},atob:s=>Buffer.from(s,'base64').toString('binary'),document:{getElementById:id=>{if(!els.has(id))els.set(id,makeEl());return els.get(id)},createElement:()=>makeEl(),querySelectorAll:()=>[],addEventListener(){},body:{classList:{toggle(){},contains(){return false}}},hidden:false,fonts:null},console:{log(){},warn(){}},Math,Float32Array,Int16Array,Uint8Array,Uint8ClampedArray,Map,Set,Array,Object,Number,String,Boolean,Error,JSON,setTimeout:()=>{}};
win.window=win;win.globalThis=win;vm.runInContext(m[1],vm.createContext(win));const L=win.window.lagoon;L.hold(true);
if(L.ACTIVE_COURSE.id!==course)throw new Error('course '+L.ACTIVE_COURSE.id);
for(let r=0;r<+n;r++){L.set.rlMode='watch';L.set.boat=+hull;L.set.pace=2;L.begin();while(L.s.state==='count')L.run(1);const b=L.s.me;
 for(let t=0;t<120*145&&!(b.fin>0);t++)L.run(1);
 console.log(JSON.stringify({course,hull:+hull,fin:+(+b.fin).toFixed(2),rank:b.rank}))}
