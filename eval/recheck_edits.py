"""Re-measure the two smallest weight edits on 96 seeds per boat: a one-number change to the boost bias,
and removing the 8 lowest-impact neurons (against 8 random ones)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in ("env", "train", "eval"):
    sys.path.insert(0, str(ROOT / d))

import torch
import benchmark as bm
from networks import LagoonActorCritic
from sim_torch import OBS_DIM, PRIV_DIM, CourseData

dev = torch.device("cuda")
course = CourseData(str(ROOT / "data"), device="cuda")
LOW_FC1, LOW_FC2 = [54, 75, 85, 14], [156, 162, 55, 159]


def load():
    c = torch.load(ROOT / "checkpoints/best_pre_wsp.pt", map_location=dev, weights_only=False)
    p = LagoonActorCritic(OBS_DIM, PRIV_DIM, hidden=c.get("hidden", 256)).to(dev)
    p.load_state_dict(c["model_state_dict"])
    return p


def fierce(p):
    return bm.evaluate_policy(p, course, n_seeds=96, frame_skip=6, verbose=False)["fierce_race_time"]


@torch.no_grad()
def remove(p, fc1, fc2):
    p.actor_fc2.weight[:, fc1] = 0
    p.actor_head.weight[:, fc2] = 0
    return p


print(f"unedited              {fierce(load()):.3f} s")
p = load()
with torch.no_grad():
    p.actor_head.bias[2] -= 0.4
print(f"boost bias -0.4       {fierce(p):.3f} s")
print(f"8 lowest removed      {fierce(remove(load(), LOW_FC1, LOW_FC2)):.3f} s")
g = torch.Generator().manual_seed(1)
for _ in range(5):
    a, b = (torch.randperm(256, generator=g)[:4].tolist() for _ in range(2))
    print(f"8 random removed      {fierce(remove(load(), a, b)):.3f} s")
