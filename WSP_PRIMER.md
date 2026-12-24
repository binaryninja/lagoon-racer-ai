# Weight-Space Programming (WSP) Primer for AI Agents

> **Purpose:** Practical engineering playbook for inspecting, surgically editing, and optimizing small-to-medium neural network policies directly in weight space — combining mechanistic interpretability, hand-compiled neural circuits, GPU-batched direct weight-space search (Sep-CMA-ES), and hybrid RL polish.
>
> **Empirical Basis:** Inspired by the MIT CSAIL blog post [*"Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights"*](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang, & Khattab, Nov 2026), formal WSP verification work (Gross), and hands-on experiments performed on the `99,843`-parameter Lagoon Racer PPO actor in this repository.
>
> **Corrections (24 Dec 2026):** re-running on 96 seeds per boat changed two small results below, and counting changed weights changed one description. See the notes marked *Re-check*.

---

## 1. Core Paradigm: Treating Weights as Editable Code

Traditional RL/ML treats weights strictly as black-box outputs of gradient descent (`PPO`, `SAC`, `Adam`). **Weight-Space Programming (WSP)** treats trained parameter tensors as inspectable, patchable low-level code:

1. **Read Weights (Mechanistic Audit):** Compute input Jacobians, per-neuron downstream impacts, activation correlations, and causal counterfactual probes to reverse-engineer what circuits already exist — and which couplings are *missing*.
2. **Reclaim Free Registers:** Identify redundant or lowest-impact hidden neurons that can be zeroed with ~0 performance loss, creating clean, isolated compute slots inside the existing architecture (zero extra layers, zero deployment changes).
3. **Compile Circuits Directly into Weight Space:** Translate domain logic (`AND`, `VETO`, band-pass, push-pull signed control) directly into sparse weight rows/columns in the reclaimed registers.
4. **Optimize Directly in the Surgical Subspace (Zero Backprop):** When exact continuous timings are too nonlinear to hand-tune by eye, optimize *only* the reclaimed circuit + top readout weights (`< 1%` of total parameters) via GPU-batched **Sep-CMA-ES / NES** directly against the true undiscounted task metric (no critic, no `γ` discount distortion).
5. **Hybrid Polish (Optional):** Warm-start full-network gradient fine-tuning (e.g. high-`γ` PPO with critic-only warmup updates) from the WSP-edited checkpoint so all remaining weights smoothly coordinate with the newly unlocked circuit.

---

## 2. When WSP Works Best vs. Where It Hits Limits

| Use Case | Pure Zero-Gradient WSP | Hybrid WSP + CMA-ES / Short PPO | Standard RL Alone |
|---|---|---|---|
| **Diagnosing local minima / missing couplings** | Excellent | Excellent | Blind |
| **Hard safety guardrails / bug patching** (e.g., stuck loops, dry-sand vetoes) | Excellent (`<0.1%` weights) | Excellent | Slow & probabilistic |
| **Coarse threshold shifts** (e.g., boost bias, action deadzone) | Fast & effective | Optimal | Noisy |
| **Breaking multi-step exploration barriers** (e.g., bank fuel *then* cut) | Good seed (breaks barrier) | **Best** (unlocks + refines) | Often gets trapped |
| **Tight nonlinear continuous control** (e.g., 540 u/s apex drift carving) | Weak alone (oversteers/loses speed) | **Best** | Strong once explored |

**Key lesson from Lagoon Racer:**
* Zeroing the 8 lowest-impact neurons (`fc1`/`fc2`) cost almost nothing in a nearly full-rank `256`-wide MLP (`eff_rank = 240.9/256`). First measured as `76.39s → 76.35s`. *Re-check, 288 races:* `76.37s → 76.48s`, a loss of about `0.1s`. Removing 8 random neurons cost `0.26s` on average over five draws.
* Editing **1 single scalar** (`actor_head.bias[2] -= 0.4`) shaved `-0.08s` in the first test. *Re-check, 288 races:* `-0.04s`.
* Hand-compiling a **4-neuron Cut-Entry steering circuit** (`< 0.5%` of weights, zero training) immediately caused Marlin to take **all 3/3 Lap-1 cuts** (`[2,0,0] → [3,0,0]`) with `0.00s` grounding — *but* the crude linear steering nudge lost drift-entry speed (`+0.25s`).
* Handing the reclaimed 12-neuron WSP circuits + top-96 head readouts (`562` tuned values; folding them in changed `7.8%` of the stored weights) to **GPU Sep-CMA-ES** beat the 234M-step PPO baseline on **Generation 1 (`30.6s`, zero backprop)** and finished at **`75.50s` Fierce avg (`-0.86s`, Barracuda `74.45s` / `24.42s` lap, Marlin `75.30s` / `24.84s` lap)**, tripling Lap-2 boost-skimming to **`33.3%` across all 3 hulls** (`0.00` rescues, `100%` win rate over 216 races).
* **Crucial A/B insight (WSP/CMA-ES vs. follow-up PPO polish):** Following Option A with 60M steps of high-`γ` (`0.9985`) PPO polish kept `75.65–75.90s` (`70%` Lap-1 cuts) but did *not* beat Option A's `75.50s` — because stochastic PPO (`std ≈ 0.37`) optimizes for safety margins under action noise, whereas deterministic WSP + Sep-CMA-ES optimizes the exact deployed deterministic policy on undiscounted finish time. Always run deterministic WSP/CMA-ES as the **final** polish stage!

---

## 3. Step-by-Step Agent Workflow

### Step 1: Mechanistic Audit (Read Before Writing)
Never guess which weights to edit. Collect ~2,000–5,000 real rollout states `X [N, D_in]` and run four diagnostics:

1. **Per-neuron downstream impact** (to find active circuits *and* free registers):
   * Final hidden layer (`fc2`): `impact_fc2[j] = std(h2[:, j]) * sum_k |Wh[k, j]|`
   * Earlier hidden layer (`fc1`): propagate through exact activation derivative:
     ```python
     # For SiLU(z) = z * sigmoid(z), dSiLU/dz = sig * (1 + z * (1 - sig))
     J_h2 = Wh.unsqueeze(0) * dsilu(z2).unsqueeze(1)          # [M, out_dim, H2]
     J_h1 = torch.matmul(J_h2, W2)                             # [M, out_dim, H1]
     impact_fc1 = (J_h1.abs().mean(dim=0) * h1.std(0)).sum(0)  # [H1]
     ```
2. **Input-to-action Jacobian sensitivity** (scaled by feature std):
   ```python
   X_req = X.clone().requires_grad_(True)
   out = actor(X_req)
   sens_k = torch.autograd.grad(out[:, k].sum(), X_req)[0].abs().mean(0) * X.std(0)
   ```
   *In Lagoon Racer, this immediately revealed `obs[3] (slip_ex)` dominated boost (`0.514`, 3× larger than any other feature) while `obs[4] (fuel)` had almost zero coupling to steering (`0.030`).*
3. **Neuron-feature correlation profiling**: Correlate the top-K `fc2` neurons for each action head against semantic input features to read existing rules in plain English.
4. **Causal counterfactual probes**: Teleport the agent to the failure state with modified observations (e.g., injecting `fuel = 0.60` right before a Lap-2 cut) to separate *state-reachability failures* ("never arrives with fuel") from *policy-circuit failures* ("still refuses to steer into the cut even when given fuel").

### Step 2: Reclaim & Isolate Free Registers
Pick the `R` lowest-impact neurons in `fc1` (`LOW_FC1`) and `fc2` (`LOW_FC2`) that have **zero overlap** with top active readout neurons. Decouple them cleanly from the frozen backbone:

```python
W1_base[LOW_FC1, :] = 0.0;  b1_base[LOW_FC1] = 0.0
W2_base[LOW_FC2, :] = 0.0;  W2_base[:, LOW_FC1] = 0.0;  b2_base[LOW_FC2] = 0.0
Wh_base[:, LOW_FC2] = 0.0
```

**Always run an ablation sanity test first:** evaluate `base` with those `R` registers zeroed. Verify performance delta is negligible (`< 0.1%`). Because `W2_base[:, LOW_FC1] == 0`, anything you write into `LOW_FC1` can ONLY flow into `LOW_FC2` — guaranteeing **zero cross-talk** with the remaining frozen backbone!

### Step 3: Exact Coordinate Algebra Through `RunningMeanStd` + `LayerNorm`
Most RL MLPs preprocess raw inputs through `obs_rms` and `LayerNorm`. When compiling a threshold gate like `x_i > thresh` directly into `W1[row, i]`, account for the coordinate transform:

```python
# obs_n[i] = (raw[i] - rms_mean[i]) * inv_std[i]
# x_ln[i]  ≈ ((obs_n[i] - m_ln) / s_ln) * ln_w[i] + ln_b[i]
# Typical s_ln ≈ 1.15 - 1.35 across standardized features (measure empirically on X!)
def xln_val(i, raw_v, s_ln=1.25):
    return ((raw_v - rms_m[i]) * inv_std[i] / s_ln) * ln_w[i] + ln_b[i]

def xln_slope(i, s_ln=1.25):
    return (inv_std[i] / s_ln) * ln_w[i]
```

#### Useful 2-Layer `SiLU` / `ReLU` Circuit Primitives
* **Threshold detector (`raw[i] > T` with sharpness `k > 0`)**:
  * `w[i] = +k / xln_slope(i)`
  * `b = -w[i] * xln_val(i, T)`
  * Flip sign of `k` for `raw[i] < T`.
* **Multi-condition `AND(A, B, NOT Veto)` across `fc1 → fc2`**:
  * Put positive conditions in `fc1[nA]`, veto condition (`tide < 0.25`) in `fc1[nV]`.
  * Wire `fc2[m]`: `W2[m, nA] = +1.5`, `W2[m, nV] = -3.0`, `b2[m] = -1.0`.
  * Note: `SiLU(z)` has a small negative floor (`min = -0.278` at `z = -1.28`), so keep `b2` slightly negative (`-0.5` to `-1.0`) to suppress leak-through when `fc1` is off.
* **Push-Pull signed control (e.g., steering toward signed `cut_ey`)**:
  * Use a symmetric pair of neurons `(n+, n-)` with opposite signs on `w[cut_ey]` and opposite signs on `Wh[steer, m+]` / `Wh[steer, m-]`, both gated by the same positive condition (`tide > T`, `dist < D`).
* **Zero-perturbation warm-start**: Initialize `Wh[:, LOW_FC2] = 0.0` (while keeping `W1[LOW_FC1]` and `W2[LOW_FC2, LOW_FC1]` pre-wired with the compiled detectors!) so candidate `u = 0` is **exact baseline performance** and optimization activates circuits smoothly from zero.

### Step 4: Fast Batched GPU Weight-Space Optimization (Sep-CMA-ES)
To refine compiled circuits and readout weights directly against **exact episode return / finish time** (no critic, no `γ` bias):

1. **Define a sparse surgical subspace** (`D ≈ 200–800` params, `< 1%` of network):
   * Only include semantically relevant input columns for each reclaimed `fc1` neuron (e.g., fuel/tide/cut features for Circuit 1; buoy/drift features for Circuit 3).
   * Include `actor_head` readout deltas on the top-`K` existing active `fc2` neurons (e.g., `K = 64–96`) so the optimizer can rebalance *existing* features alongside the new circuits.
   * Assign **per-group scale normalization** (`fc1: ~0.35`, `fc2: ~0.25`, `wsp_head: ~0.18`, `existing_head_deltas: ~0.03–0.06`) so CMA-ES operates in isotropic unit coordinates.
2. **Batched `torch.bmm` evaluation** (`P` candidates × `H` test configs in one GPU batch):
   * Compute frozen backbone once via `F.linear` on `[P, H, D]`; compute only the reclaimed `R` neurons + `head` via `torch.bmm`.
   * Always verify **bit-exact materialization parity (`max_err < 1e-5`)** between the batched `bmm` forward pass and folding weights back into the standard model before running search!
3. **Sep-CMA-ES best practices**:
   * Use **antithetic mirrored sampling** (`[+z, -z]`) to cut variance in half.
   * Pin slot `0` = current mean and slot `1` = all-time elite (exact elitism).
   * Include smooth DNF/safety penalties (e.g., remaining track distance if timed out, rescue penalty, grounding penalty) so early mutations never get flat plateaus.
   * **GPU batching tip**: On launch-bound simulators (like PyTorch eager loops), `B = 1536–3072` often runs at the *same* wall-clock latency as `B = 512`, giving 3–6× larger CMA-ES populations for free.
   * **Two-stage evaluation**: Optimize fast in solo/clean envs first, then run final generations in full multi-agent/noisy evaluation envs so nothing overfits to solo dynamics.

### Step 5: Hybrid Full-Network Polish (WSP → High-`γ` PPO)
If you follow WSP/CMA-ES with gradient-based RL polish:
1. **Back up the WSP checkpoint first** and enforce a strict monotonic save gate (`new_score > prev_score`).
2. **Always run 3–5 critic-only warmup updates** (freeze actor gradients while updating critic + `priv_rms`) before touching actor weights — otherwise the stale critic (or a newly raised `γ`, e.g. `0.996 → 0.9985`) will inject noisy advantages and destroy the surgical WSP edits on Update 1!
3. **Keep `log_std` tight (`~0.35`) and learning rate low (`5e-5 → 1e-5`)** so PPO refines the nonlinear coordination around the WSP circuits rather than erasing them.

---

## 4. Common Pitfalls & Guardrails

1. **Forgetting dynamic `LayerNorm` variance:** Because `LayerNorm` divides by per-state `std(obs_n)`, an extreme outlier in one input temporarily shrinks all other features' effective gains. Always check empirical `x_ln` distributions on real trajectories (and keep `obs_rms` clipped to `[-10, 10]`).
2. **Patching only one half of a coupled circuit:** In Lagoon Racer, banking fuel before a Lap-2 cut didn't automatically make the boat take the cut because `fuel → steering` was missing (`sens_st = 0.030`). Always run counterfactual probes to verify *both* prerequisite and action circuits exist.
3. **Editing raw weights without parity tests:** Always assert `materialize_policy(u)` matches `forward_batched(u)` to `< 1e-5`, and verify exported JS/production weights match PyTorch to `< 1e-4` (including stateful environment features like moving buoys!).
4. **Over-editing high-rank layers blindly:** Randomly perturbing dense `W1`/`W2` weights destroys coordinated representations. Restrict direct edits to **isolated reclaimed registers** + **final readout layer (`Wh`, `bh`)**.

---

## 5. Scaling WSP Beyond Single-Layer Edits (Foldable PCA-LoRA + Net2WiderNet + Cross-Transfer)

When a small single-policy WSP pass (`~500` params) saturates, three zero-inference-cost extensions dramatically multiply WSP's headroom:

1. **Function-Preserving Widening (`Net2WiderNet`) for Zero-Damage Registers:** Embed a converged `H₀ × 2` policy into `H₁ × 2` (`256 → 512`) with `W_head[:, H₀:] = 0` and `W2[:H₀, H₀:] = 0` (`0.00e+00` output drift). Auditing downstream impact now finds `H₁ - H₀` completely free `0.0`-impact neurons for WSP circuits with no change to the pretrained backbone.
2. **Foldable Rank-`r` PCA-LoRA on Active Hidden Weights:** Instead of perturbing dense `W2` randomly (which destroys representations) or wasting LoRA rows on zero-readout neurons, compute the top-`r` right singular vectors `B2_pca [r, H]` strictly over active `h1` activations, optimize `A2 [n_active, r]` via Sep-CMA-ES, and fold `W2 ← W2 + A2 @ B2_pca` back into the standard weight matrix with `~1e-7` parity and zero extra runtime cost.
3. **Cross-Transfer & Per-Condition Specialists + Common Random Numbers (CRN):** Evolving separate folded specialists per task regime (e.g., per boat hull) using CRN in noisy multi-agent evaluations cuts fitness variance sharply. Even better, if one specialist discovers a hard discrete basin (e.g., Skipjack unlocking all 5 sandbar cuts `L1:[0,1,2] + L2:[1,2]`), **cross-transferring** that folded checkpoint as the Round-2 seed for another hull (Barracuda) immediately transfers the discrete circuit while specializing continuous control (`74.38s → 72.52s`, `23.38s` lap, `489.0 u/s` avg speed, `0.00s` grounding, `0` rescues).
4. **Fused Simulator Kernels Unlock High-Population WSP:** Moving physics + observations to a single fused CUDA kernel (`lagoon_cuda.cu`, `sm_120`, `27.9M–72.7M` sps) cuts each `P = 512` full-race CMA-ES generation from ~30s to **`1.3–2.1s`**, making `150,000+` exact undiscounted rollout evaluations take under 9 minutes.

---

## 6. Reference Implementation in This Repository

* [lagoon_cuda.cu](env/lagoon_cuda.cu) & [sim_cuda.py](env/sim_cuda.py) — Fused Blackwell `sm_120` CUDA physics + observation kernel (`27.9M–72.7M` sps).
* [upgrade_60hz_wide.py](train/upgrade_60hz_wide.py) — Exact `Net2WiderNet` (`256×2 → 512×2`, `0.00e+00` drift) + 60 Hz PPO upgrade.
* [wsp_cmaes.py](train/wsp_cmaes.py) — Baseline `WSPSubspace`, sparse 3-circuit compiler, `torch.bmm` evaluator, and `SepCMAES` optimizer.
* [wsp_lora_specialists.py](train/wsp_lora_specialists.py) & [polish_barracuda_r2.py](train/polish_barracuda_r2.py) — Rank-4 Foldable PCA-LoRA + 20-neuron WSP per-hull specialists with CRN, 16-seed validation, 32-seed A/B gating, and cross-hull circuit transfer.
* [polish_high_gamma.py](train/polish_high_gamma.py) — Hybrid high-`γ` PPO polish with critic-only warmup.
* [networks.py](train/networks.py) — Standard `LagoonActorCritic` (`128 → H → H → 3`) with per-dimension `RunningMeanStd`.
* [benchmark.py](eval/benchmark.py) — Deterministic 216-race (3 hulls × 3 paces × 24 seeds) CUDA evaluation harness supporting single or multi-specialist checkpoints.
* [to_browser.py](export/to_browser.py) & [verify_browser_ai.py](export/verify_browser_ai.py) — Lossless Float32 Base64 exporter (supporting 60 Hz + 3-hull specialist auto-dispatch) and end-to-end JS ↔ PyTorch parity verifier.
