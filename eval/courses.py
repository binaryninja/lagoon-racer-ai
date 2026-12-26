"""
Every network on the original course and all ten new ones: 200 races per boat, 600 per network and course.

  node courses/build_courses.mjs                 # once, to make the course data
  python eval/courses.py [c6_horseshoe ...]      # all 11 courses by default, about a minute each on an RTX 5090

ppo: PPO on the original course. search: + weight search. final: one specialist per boat. final_nopos: the same with its
position input hidden. labyrinth: trained on c4 only. five_ppo: PPO on c1 to c5. five: + weight search on all five.
Prints races won, races finished, average finishing time and seconds per race below 150 units a second.
"""
import sys, json, time, torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ("env","train"): sys.path.insert(0,str(ROOT/p))
from sim_torch import CourseData, OBS_DIM, PRIV_DIM
from sim_cuda import LagoonCudaSim
from networks import LagoonActorCritic
dev="cuda"; N=200; CAP=145.0
def L(path):
    ck=torch.load(ROOT/path,map_location=dev,weights_only=False)
    def net(sd):
        p=LagoonActorCritic(OBS_DIM,PRIV_DIM,hidden=int(ck.get("hidden",256))).to(dev); p.load_state_dict(sd); return p.eval()
    return {int(b):net(sd) for b,sd in ck["specialists"].items()} if "specialists" in ck else net(ck["model_state_dict"])
FAST=[("search",L("checkpoints_60hz/best.pt")),("final",L("checkpoints_60hz/specialists_best.pt")),("final_nopos",L("checkpoints_60hz/specialists_best.pt")),
      ("labyrinth",L("checkpoints_multi/c4_replacement_best.pt")),("five_ppo",L("checkpoints_multi/general_5course_ppo.pt")),("five",L("checkpoints_multi/general_5course_best.pt"))]
SLOW=[("ppo",L("checkpoints/best_pre_wsp.pt"))]
C=["c0_classic","c1_serpent","c2_trident","c3_speedway","c4_labyrinth","c5_twin_reef","c6_horseshoe","c7_starfish","c8_mangrove","c9_nautilus","c10_hourglass"]
@torch.no_grad()
def run(nets,crs,fs):
    n=3*N; B=n*len(nets); h=torch.arange(3,device=dev).repeat_interleave(N).repeat(len(nets))
    torch.manual_seed(20261226); torch.cuda.manual_seed(20261226)
    s=LagoonCudaSim(crs,num_envs=B,num_boats=6,frame_skip=fs,device=dev)
    s.reset(boat_types=h,paces=torch.full((B,),2,dtype=torch.long,device=dev)); k=s.player_slot
    st=torch.empty(B,device=dev);th=torch.empty(B,device=dev);bo=torch.empty(B,dtype=torch.bool,device=dev); slow=torch.zeros(B,device=dev)
    for i in range(int(CAP*120/fs)):
        o=s.get_obs(slots=[k])[0][:,0,:]
        for j,(nm,p) in enumerate(nets):
            for q,m in ([(slice(j*n+b*N,j*n+(b+1)*N),p[b]) for b in range(3)] if isinstance(p,dict) else [(slice(j*n,(j+1)*n),p)]):
                x=o[q]
                if nm=="final_nopos": x=x.clone(); x[:,22:24]=0
                a,b_,c,*_=m.get_action_and_value(x,deterministic=True); st[q]=a;th[q]=b_;bo[q]=c
        s.step(st,th,bo,control_all=False)
        if i*fs>960: slow+=((torch.hypot(s.vx[:,k],s.vy[:,k])<150)&(s.fin[:,k]==0))*(fs/120)
        if i%200==0 and i*fs>7000 and (s.fin[:,k]>0).all(): break
    f=s.fin[:,k]; w=(f>0)&(s.rank[:,k]==1); out={}
    for j,(nm,_) in enumerate(nets):
        q=slice(j*n,(j+1)*n); ok=f[q]>0
        out[nm]=dict(n=n,won=int(w[q].sum()),fin=int(ok.sum()),t=f[q][ok].mean().item() if ok.any() else None,slow=slow[q].mean().item(),
            boats=[dict(won=int(w[q][b*N:(b+1)*N].sum()),fin=int(ok[b*N:(b+1)*N].sum()),t=(f[q][b*N:(b+1)*N][ok[b*N:(b+1)*N]].mean().item() if ok[b*N:(b+1)*N].any() else None)) for b in range(3)])
    return out
res={}
for c in sys.argv[1:] or C:
    t=time.time(); crs=CourseData(ROOT/("data" if c=="c0_classic" else "courses/"+c),device=dev)
    res[c]={**run(SLOW,crs,6),**run(FAST,crs,2)}
    print(c,f"{time.time()-t:.0f}s",{k:(v["won"],v["fin"],v["t"] and round(v["t"],2),round(v["slow"],1)) for k,v in res[c].items()},flush=True)
    (ROOT/"eval/results").mkdir(exist_ok=True); json.dump(res[c],open(ROOT/f"eval/results/{c}.json","w"),indent=1)
