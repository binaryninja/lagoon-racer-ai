# Lagoon Racer AI

A browser speedboat game, a neural network that races it, and everything used to train that network: PPO first, then direct edits to the network's weights ("weight-space programming").

![The trained boat cutting through a shortcut, with its depth probes drawn on the water](figures/screenshot-radar-cut.webp)

**[Watch it race or race against it](https://www.richards.ai/papers/assets/wsp-boat-racer/lagoon-racer-ai)** · **[Read the write-up](https://www.richards.ai/papers/automation-weight-space-programming-boat-racer)**

Or download this repo and open `game/lagoon-racer-ai.html` in a browser. Nothing to install. Choose **Watch RL AI** or **Race vs RL AI**, and press `V` to see the depth probes.

## Results

Three laps on the hardest setting (Fierce), averaged over 24 races per boat. Every race was a win.

| Stage | Three-boat average | Skipjack | Marlin | Barracuda |
|---|---:|---:|---:|---:|
| Built-in Fierce AI (winning boat) | 100.33 s | | | |
| PPO, 149M steps | 77.75 s | 78.70 | 77.61 | 76.95 |
| + shortcut practice, 234M steps | 76.35 s | 77.47 | 76.54 | 75.04 |
| + weight-space search, 562 tuned values | 75.50 s | 76.74 | 75.32 | 74.43 |
| 60 Hz, wider network, one specialist per boat | **73.71 s** | **74.65** | **73.87** | **72.63** |

We did not measure human players.

### Against rivals of its own speed

The built-in rivals soon fall behind. Against our own networks, the final one sometimes turned into the dried-out second shortcut on lap 3 and never got free. Tuning it further with strong rivals in the mix almost removed that. The same extra tuning against built-in rivals only (the control) made it worse.

| | PPO only | Final | Control | Retuned |
|---|---:|---:|---:|---:|
| Won, one PPO-only rival | – | 98% | 98% | **100%** |
| Won, five PPO-only rivals | 0% | 51% | 39% | **99%** |
| Won, five final rivals | 0.5% | 0.2% | 0.1% | **4%** |
| Won, three boats against three PPO-only | – | 86% | 83% | **100%** |
| Never finished, strong rivals | **0%** | 2.9% | 5.4% | 0.04% |
| Average time, built-in rivals | 76.37 s | 73.79 s | **73.57 s** | 74.17 s |

All networks in these races drove the same boat. The retuned network is `checkpoints_60hz/specialists_traffic.pt` and the control is `checkpoints_60hz/specialists_traffic_control.pt`.

In the game, **Watch RL AI** uses the final network and **Race vs RL AI** gives the retuned one to your five rivals. There the rivals drive a mix of boats, and the retuned network still left one stuck in 26 of 360 races, usually beside the third shortcut on lap 2. So the export also gives network rivals the rescue the game gives its own boats: back to the channel after 2.2 seconds of barely moving. With that, every rival finished from the same 360 starts, and 52 races needed a rescue (187 with the final network as rivals).

## What is here

| Path | Contents |
|---|---|
| `game/` | The original game and the version with the trained networks inside |
| `env/` | Course extraction, the PyTorch and CUDA simulators, the physics comparison |
| `train/` | PPO, shortcut practice, weight-space search, widening, specialists |
| `eval/` | Benchmark, browser races and the re-checks quoted in the write-up |
| `export/` | Puts trained weights into the game and compares both versions |
| `checkpoints/`, `checkpoints_60hz/` | Milestone networks and training histories |
| `WSP_PRIMER.md` | Practical notes on inspecting and editing weights |

## Reproduce the numbers

You need an NVIDIA GPU, Python 3.12, Node 22 and `nvcc`. We used an RTX 5090 with CUDA 12.8. For another card, change `sm_120` to its architecture.

```bash
pip install -r requirements.txt
nvcc -O3 -arch=sm_120 --shared -Xcompiler -fPIC -o env/liblagoon_cuda.so env/lagoon_cuda.cu

python env/verify_parity.py          # simulator against recorded JavaScript races
python eval/benchmark.py --checkpoint checkpoints_60hz/specialists_best.pt
python export/verify_browser_ai.py   # exported game against PyTorch
node eval/browser_races.mjs 2 12     # 12 Barracuda races in the real game code, no GPU needed

python eval/recheck_edits.py         # the two smallest edits, 96 seeds per boat
python eval/count_changed_weights.py # tuned values against weights that changed
python eval/straight_line_speed.py   # how fast the physics allows in open water

python eval/matchups.py              # networks against each other, 61,200 races
# the same in the real game code, no GPU needed; its header shows how to make the .json files
node eval/browser_matchups.mjs ppo,ppo,ppo,ppo,traffic,ppo 2 0 1 2
node eval/versus_mode.mjs bot 2 0 1 2 # Race vs RL AI as shipped, with a stand-in for the player

# the final network against the best PPO-only one; its header shows how to make ppo.json
node figures/record_duel.mjs ppo.json scan 0 144
```

## Train it again

Run these in order. Each script reads and overwrites `checkpoints/best.pt` or `checkpoints_60hz/best.pt`, so work on a copy if you want to keep the originals.

```bash
python train/ppo.py                  # four PPO stages
python train/finetune_cuts.py        # shortcut practice
python train/wsp_cmaes.py            # weight-space search
python train/upgrade_60hz_wide.py    # widen the network, run at 60 Hz
python train/wsp_lora_specialists.py # one specialist per boat
python train/polish_barracuda_r2.py  # start Barracuda from Skipjack's specialist
# optional: tune further with strong rivals; the header of train/wsp_strong_rivals.py has the commands
python export/to_browser.py --checkpoint checkpoints_60hz/specialists_best.pt --rival-checkpoint checkpoints_60hz/specialists_traffic.pt
```

`polish_high_gamma.py`, `train_60hz.py` and `polish_60hz.py` are the experiments that did not beat the kept version. `env/extract_course.mjs` rebuilds `data/` from the game. Rival boost timers are random, so one recorded trace differs each time.

Load only the `.pt` files you trust: PyTorch checkpoints can run code when opened.

## License

MIT
