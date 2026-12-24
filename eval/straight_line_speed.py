"""Search for the fastest sustained straight-line speed in deep open water, using the drive() equations from the game
(no beaches, buoys or rivals). A lower bound on what the physics allows, not a ceiling. Prints the parameters found, which
straight_line_speed.mjs replays through the unmodified JavaScript drive().
"""
import torch, math, time, sys
torch.manual_seed(0); dev='cuda'; PI=math.pi; dt=1/120
HULLS={'Skipjack':(392,345,2.75,3.9),'Marlin':(404,305,2.5,3.5),'Barracuda':(424,275,2.38,2.9)}
def run(P,hull,secs=36,warm=12):
    v,ac0,turn,grip=hull; n=P.shape[0]
    freq=0.4*torch.exp(P[:,0].sigmoid()*math.log(8)); amp=P[:,1].sigmoid(); sharp=torch.exp(P[:,2]); 
    slo=20+120*P[:,3].sigmoid(); kh=4*P[:,4].sigmoid(); fmin=0.6*P[:,5].sigmoid()**2; duty=0.5*P[:,6].tanh()
    z=lambda:torch.zeros(n,device=dev)
    a,w,x,y,fuel,path=z(),z(),z(),z(),z()+.35,z(); vx=z()+350; vy=z(); on=torch.zeros(n,dtype=torch.bool,device=dev)
    N=int(secs*120); W=int(warm*120)
    for i in range(N):
        if i==W: x0=x.clone(); path=z(); fu0=fuel.clone()
        c,s=a.cos(),a.sin(); f=vx*c+vy*s; l=-vx*s+vy*c
        ph=torch.sin(2*PI*freq*i*dt)+duty
        st=(amp*torch.tanh(sharp*ph)/torch.tanh(sharp)-kh*torch.atan2(torch.sin(a),torch.cos(a))*0.25).clamp(-1,1)
        want=(l.abs()<slo); on=want&((on&(fuel>0))|(fuel>fmin)); go=on&(fuel>0)
        vm=torch.where(go,v*1.36,v*1.0); ac=torch.where(go,ac0*1.9,ac0*1.0)
        f=f+ac*dt; f=f-ac*f*f.abs()/(vm*vm)*dt
        hard=st.abs()*(f/300).clamp(0,1); g=grip*(1-.24*hard); dl=l*(1-torch.exp(-g*dt)); l=l-dl; f=f+dl.abs()*.36
        bite=(f.abs()/150).clamp(0,1)*(1-.2*(f.abs()/v).clamp(0,1))
        w=w+(st*turn*bite-w)*(1-math.exp(-7.5*dt)); a=a+w*dt
        vx=f*c-l*s; vy=f*s+l*c; x=x+vx*dt; y=y+vy*dt; path=path+torch.hypot(vx,vy)*dt
        fuel=torch.where(go,(fuel-dt/2.1).clamp(min=0),torch.where((l.abs()>48)&(f>120),(fuel+(l.abs()-30)/430*dt).clamp(max=1),fuel))
    T=secs-warm
    # charge any net fuel drawn down over the window as if refilled (keeps it sustainable)
    return (x-x0)/T, path/T, fu0-fuel, freq
for name,h in HULLS.items():
    t=time.time(); mu=torch.zeros(7,device=dev); sd=torch.ones(7,device=dev)*1.6
    for it in range(4):
        P=mu+sd*torch.randn(4096,7,device=dev); r,p,df,fr=run(P,h,secs=24 if it<3 else 60)
        r=torch.where(r.isnan(),-1e9,r)-df.clamp(min=0)*0; k=r.topk(200).indices; mu=P[k].mean(0); sd=P[k].std(0)+.05
    b=r.argmax(); print("PARAMS",name,P[b].tolist()); print(f"{name}: forward speed {r[b]:.1f}  path speed {p[b]:.1f}  freq {fr[b]:.2f} Hz  net fuel used {df[b]:.2f}  max path speed any {p.max():.1f}  ({time.time()-t:.0f}s)",flush=True)
