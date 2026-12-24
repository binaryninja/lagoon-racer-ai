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
python export/to_browser.py --checkpoint checkpoints_60hz/specialists_best.pt
```

`polish_high_gamma.py`, `train_60hz.py` and `polish_60hz.py` are the experiments that did not beat the kept version. `env/extract_course.mjs` rebuilds `data/` from the game. Rival boost timers are random, so one recorded trace differs each time.

Load only the `.pt` files you trust: PyTorch checkpoints can run code when opened.

## License

MIT
