"""Count how many actor weights differ between checkpoints, as opposed to how many numbers the search tuned."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
load = lambda p: torch.load(ROOT / p, map_location="cpu", weights_only=False)
actor = lambda sd: {k: v for k, v in sd.items() if k.startswith("actor") and "std" not in k}


def compare(name, a, b):
    a, b = actor(a), actor(b)
    changed = {k: int((a[k] != b[k]).sum()) for k in a}
    total = sum(v.numel() for v in a.values())
    n = sum(changed.values())
    print(f"{name}: {n:,} of {total:,} actor weights differ ({100 * n / total:.1f}%)", {k: v for k, v in changed.items() if v})


pre, wsp = load("checkpoints/best_pre_wsp.pt")["model_state_dict"], load("checkpoints/best_after_wsp.pt")["model_state_dict"]
compare("PPO -> WSP search (256 wide)", pre, wsp)
wide = load("checkpoints_60hz/best.pt")["model_state_dict"]
small = {k: v for k, v in actor(wsp).items()}
w = actor(wide)
for k, v in small.items():
    s = w[k][tuple(slice(0, d) for d in v.shape)]
    print("  widened block", k, "identical" if torch.equal(s, v) else f"max diff {(s - v).abs().max():.3g}")
for h, name in enumerate(("Skipjack", "Marlin", "Barracuda")):
    compare(f"wide network -> {name} specialist", wide, load("checkpoints_60hz/specialists_best.pt")["specialists"][h])
