import fs from 'node:fs'; const L=fs.readFileSync(new URL('../game/lagoon-racer.html',import.meta.url),'utf8').split(/\r?\n/);
const i=L.findIndex(l=>l.startsWith('const drive=')); let j=i; while(L[j]!=='};')j++;
const src=L.slice(i,j+1).join('\n'), boats=L.find(l=>l.startsWith('const BOATS='));
const P=JSON.parse(process.argv[2]), hull=+process.argv[3];
const go=new Function('P','hull',`const {cos,sin,abs,sign,hypot,exp,max,min,floor,PI,atan2,tanh}=Math;const clamp=(v,a=0,b=1)=>max(a,min(b,v)),mod=(a,n)=>((a%n)+n)%n,wrapA=a=>atan2(sin(a),cos(a));
const DS=1,LEN=1e9,LAPS=3,tide=1,calm=true,me=null,time=0,arms=[],spray=[],NEAR=[-1],T=[],cell=()=>0,hAt=()=>0,at=()=>({tx:1,ty:0,x:0,y:0}),rescue=()=>{},say=()=>{},bump=()=>{},puff=()=>{},lapDone=()=>{};
${boats}\n${src}
const sg=x=>1/(1+exp(-x)),freq=.4*exp(sg(P[0])*Math.log(8)),amp=sg(P[1]),sh=exp(P[2]),slo=20+120*sg(P[3]),kh=4*sg(P[4]),fmin=.6*sg(P[5])**2,duty=.5*tanh(P[6]);
const b={type:hull,x:0,y:0,a:0,vx:350,vy:0,w:0,prog:0,lap:0,laps:[],fin:0,fuel:.35,slip:0,stuck:0,lost:0,ghost:0,arm:0,th:0};let on=false,path=0,x0=0,f0=0;const dt=1/120,W=12*120,N=60*120;
for(let i=0;i<N;i++){if(i===W){x0=b.x;path=0;f0=b.fuel}const l=-b.vx*sin(b.a)+b.vy*cos(b.a);const st=clamp(amp*tanh(sh*(sin(2*PI*freq*i*dt)+duty))/tanh(sh)-kh*.25*b.a,-1,1);on=abs(l)<slo&&((on&&b.fuel>0)||b.fuel>fmin);drive(b,dt,{st,th:1,bo:on});b.lost=0;path+=hypot(b.vx,b.vy)*dt}
const TT=(N-W)*dt;return {name:BOATS[hull].name,forward:+((b.x-x0)/TT).toFixed(1),path:+(path/TT).toFixed(1),fuelStart:+f0.toFixed(2),fuelEnd:+b.fuel.toFixed(2),freq:+freq.toFixed(2)}`);
console.log(JSON.stringify(go(P,hull)));
