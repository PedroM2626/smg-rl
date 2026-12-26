# Learner optimization, barrier-free asynchronous collection, and sample-efficiency controls

This December 26, 2026 revision optimizes three orthogonal layers of the model-free
distributional pipeline (`altBTR` / `IQN` / `Rainbow`) while preserving all existing
signed checkpoints, replay schemas, canonical-start evaluation gates, and synchronous
defaults:

1. **Vectorized replay and CUDA learner execution** (`src/smg_rl/dqn_replay.py`,
   `src/smg_rl/distributional.py`, `src/smg_rl/dqn.py`).
2. **Barrier-free asynchronous off-policy worker collection**
   (`src/smg_rl/async_collector.py`, `src/smg_rl/dqn_training.py`).
3. **Sample-efficiency controls** for emulator-bottlenecked training: DrQ-style
   random spatial shift augmentation, configurable updates-per-step (UTD / replay
   ratio), and periodic shrink-and-perturb resets (`config/center-altbtr-optimized-20261226.yaml`).

These are engineering and algorithmic-infrastructure additions verified with
portable unit tests and isolated CUDA micro-benchmarks. They do **not** constitute
trained mission completions, new full-start stars, or a multi-seed learning claim.

## 1. Vectorized prioritized replay and CUDA learner optimization

### Replay buffer (`PrioritizedFrames`)

In [src/smg_rl/dqn_replay.py](../src/smg_rl/dqn_replay.py):

- **Vectorized SumTree traversal:** `sample()` replaces the per-sample Python loop
  over `self.tree` with a level-synchronous NumPy traversal of depth
  $\log_2(\text{base})$. Because each level evaluates the exact negation of
  `value < self.tree[2 * node]`, sampled indices and importance weights match the
  previous implementation bit-for-bit for the same RNG stream.
- **Batched frame-stack assembly:** `_observations_batch()` resolves all
  `(batch_size, stack)` frame-ring indices in a single loop of length `stack` (4)
  and performs one contiguous fancy-index gather `self.frames[slots]`, replacing
  $2 \times \text{batch\_size}$ Python calls to `observation()` and `np.stack()`.
  Stale-generation checks remain active on every slot.

### Distributional learner (`DistributionalAgent` & `DistributionalQ`)

In [src/smg_rl/dqn.py](../src/smg_rl/dqn.py) and
[src/smg_rl/distributional.py](../src/smg_rl/distributional.py):

- **TF32 & cuDNN autotuning (CUDA):** enables `torch.backends.cudnn.benchmark`,
  `torch.backends.cuda.matmul.allow_tf32`, and `torch.backends.cudnn.allow_tf32`
  when `device.type == 'cuda'`.
- **Fused optimizer & vectorized target updates:** enables `fused=True` for
  `Adam`/`AdamW` on CUDA and replaces the Python parameter loop in soft target
  updates with a single `torch._foreach_lerp_` call.
- **Batched Munchausen target forward:** concatenates `(images, successor)` into a
  single forward pass of `self.target` instead of launching two separate encoder
  passes per update.
- **Reduced host-device synchronization:** packs scalar logging tensors
  (`loss`, `gradient_norm`, `mean_priority`, `effective_sample_size`,
  `munchausen_bonus`) into a single small `.cpu().tolist()` transfer per update,
  uses pinned memory with `non_blocking=True` for H2D transfers, caches batch row
  indices, and draws one combined normal vector per `NoisyLinear.reset_noise()`.
- **Optional runtime AMP (`training.amp`):** implemented as a runtime execution
  flag (default `false`) so resuming existing signed checkpoints is unaffected.

## 2. Barrier-free asynchronous worker collection

Synchronous vector collection (`MeasuredSubprocVecEnv`) forces all workers to wait
for the slowest sibling on every tick, including savestate resets and frame-time
spikes. Because IQN/Rainbow/altBTR are off-policy, cross-worker synchronization is
unnecessary.

[src/smg_rl/async_collector.py](../src/smg_rl/async_collector.py) introduces
`AsyncSubprocCollector`, built on the existing `lean_worker` subprocess protocol
(zero Torch/SB3 imports in workers, `OPENBLAS_NUM_THREADS=1`, bounded timeouts, and
process-tree termination on `close()`):

- `step_worker_async(index, action)` dispatches an action to one worker without
  blocking siblings.
- `wait_ready()` uses `multiprocessing.connection.wait` over in-flight pipes and
  returns immediately as soon as one or more workers reply, batching any workers
  that finished simultaneously.
- In [src/smg_rl/dqn_training.py](../src/smg_rl/dqn_training.py), setting
  `parallel.async_collection: true` (default `false`) re-dispatches ready workers
  immediately after recording transitions and runs due `q_update` calls while all
  emulators are in flight. Real-decision and replay counters reconcile identically
  to the synchronous path.

## 3. Sample-efficiency controls

Because Dolphin collection on the development laptop saturates near 38–46 real
decisions/s across 6–12 workers ([training.md](training.md#collection-throughput-and-route-frontier-starts)),
reducing the number of real decisions required per learning milestone is as
impactful as raw collection throughput:

- **DrQ random spatial shift (`dqn.random_shift_pad`, default `0`):**
  `random_shift(images, pad)` in [src/smg_rl/distributional.py](../src/smg_rl/distributional.py)
  applies replicate border padding and exact integer per-sample $(dy, dx)$ shifts
  using two coalesced `torch.gather` operations directly on `uint8` GPU tensors
  (independent shifts on `images` and `successor`, matching DrQ/BBF practice).
- **Configurable updates-per-step (`dqn.updates_per_step`, default `1`):**
  multiplies the number of gradient updates performed whenever `train_every` real
  decisions accrue, enabling higher replay ratios (UTD) inside the emulator wall
  window without altering `train_every` semantics.
- **Periodic shrink-and-perturb resets:** already implemented in
  `DistributionalAgent.reset_network` (`dqn.reset: {interval, shrink}`), paired
  with higher UTD in the opt-in template
  [config/center-altbtr-optimized-20261226.yaml](../config/center-altbtr-optimized-20261226.yaml).

## 4. Isolated micro-benchmark evidence (December 26, 2026)

Measured on the development laptop (NVIDIA GeForce RTX 4070 Laptop GPU, Torch
2.14.1+cu126, `capacity=250000`, `batch_size=32`, 84×84×4 uint8 frames, IMPALA 32
channels, IQN 8 quantiles, Munchausen enabled, 200 timed iterations after 20 warmup
iterations, synthetic replay frames — **not** Dolphin gameplay):

| Condition | `replay.sample` | `replay.priorities` | `agent.update` | `agent.act` (B=4) |
| --- | ---: | ---: | ---: | ---: |
| Baseline (pre-v5, FP32) | 2.877 ms | 0.394 ms | 63.313 ms | 10.066 ms |
| Optimized FP32 + TF32 (`amp: false`) | **0.234 ms** (12.3×) | 0.318 ms | **24.314 ms** (2.60×) | **3.230 ms** (3.12×) |
| Optimized BF16 AMP (`amp: true`) | 0.234 ms | 0.318 ms | 52.392 ms | 17.790 ms |
| Isolated `random_shift(pad=4)` on `(32, 4, 84, 84)` | — | — | 0.498 ms/call (~1.0 ms/update) | — |

### Negative finding and hardware caveat

- **BF16 AMP was slower than FP32+TF32** on this small batch-32 IMPALA + `NoisyLinear`
  network (`52.39 ms` vs. `24.31 ms` per update, and `17.79 ms` vs. `3.23 ms` per
  `act()`). Under Windows WDDM, autocast type-casting overhead outweighs BF16
  compute savings at 32 channels. Accordingly, `training.amp` defaults to `false`
  and is explicitly disabled in
  [config/center-altbtr-optimized-20261226.yaml](../config/center-altbtr-optimized-20261226.yaml).
- **Laptop GPU boost variance:** repeated short GPU runs on the laptop exhibited
  power-state clock fluctuations (e.g., an isolated `FP32+TF32+DrQ` run measured
  `46.27 ms` end-to-end while `random_shift` itself measured `0.498 ms`). Live
  end-to-end throughput must always be evaluated under sustained Dolphin workloads.

## 5. Paired live 3-minute Dolphin validation (December 26, 2026)

Two back-to-back bounded 3-minute live blocks (`--steps 60000 --max-seconds 180`)
were run under the same machine power/thermal state on The Center of the Universe
(`amp: false`, `random_shift_pad: 4`, `updates_per_step: 2`, fresh random-init
policy with frequent early-training resets):

| Condition | Run ID | Real decisions | Overall rate (incl. boot) | Active rate (excl. boot) | `policy_inference` mean | `emulator_collection` mean (p95) | `q_update` mean (count) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 workers, sync (`async_collection: false`) | `dqn-20261226-155128-885015` | 2,092 | 11.47 dec/s | 13.31 dec/s | 14.51 ms (B=4) | 282.36 ms (686.2 ms) | 105.68 ms (18) |
| **6 workers, async (`async_collection: true`)** | `dqn-20261226-154143-249367` | **2,476** | **13.32 dec/s (+16.1%)** | **17.37 dec/s (+30.5%)** | 18.86 ms (B≈1.17) | 39.50 ms (162.6 ms) | 92.99 ms (210) |

- **Correctness and accounting:** both blocks completed cleanly on
  `wall_clock_budget` with exact `real_decisions == replay_emitted`, verified
  visual encoder gradients (`gradient_l2 = 0.0114` and `0.0165`), clean
  checkpoints (`268 ms` and `432 ms`), 0 stars (untrained 3-minute smoke blocks),
  and 0 remaining Dolphin processes.
- **Host power-state caveat:** both December 26 runs executed roughly 2.3× slower
  per emulator step than the December 2 Center run (`282 ms` vs. `122 ms` for
  4-worker sync `emulator_collection`, and `14.51 ms` vs. `4.64 ms` for batch-4
  `policy_inference`), reflecting different host power/thermal/shader-cache
  conditions. Direct comparison against December 2 wall rates is therefore invalid;
  only the paired December 26 comparison is controlled.
- **Why async won in the paired early-training test:** early episodes are short
  (~35–60 decisions, 35–68 resets in 3 minutes). Under synchronous collection,
  every savestate reset stalled all 3 sibling workers (`emulator_collection` p95
  reached `686.2 ms`), whereas `AsyncSubprocCollector` kept siblings stepping
  (`p95 = 162.6 ms`), delivering **+30.5% higher active throughput** (`17.37` vs.
  `13.31 dec/s`) despite smaller inference batches (`B ≈ 1.17`).
- **Configuration choice:** [config/center-altbtr-optimized-20261226.yaml](../config/center-altbtr-optimized-20261226.yaml)
  therefore enables `workers: 6` and `async_collection: true` alongside FP32+TF32,
  vectorized replay, DrQ random shift, `updates_per_step: 2`, and periodic resets.

## 6. Verification

- Portable unit tests covering replay equivalence, `random_shift`, Munchausen
  updates, barrier-free async collection (confirming a fast worker completes
  multiple steps while a 250 ms sibling finishes one), async `train_dqn` with
  `updates_per_step=2` and checkpoint round-trips, documentation link integrity,
  and lean workers all passed (`tests/test_dqn_replay.py`,
  `tests/test_distributional.py`, `tests/test_dqn_training.py`,
  `tests/test_vector.py`, `tests/test_performance_optimizations.py`,
  `tests/test_documentation.py`, `tests/test_lean_worker.py`).
- `ruff check` passed with zero warnings across all modified and added modules.
