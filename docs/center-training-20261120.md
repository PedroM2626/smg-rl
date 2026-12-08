# Center of the Universe: novelty arm continued, blocks 26 to 148 (November 17 to December 2, 2026)

Continuation of the novelty arm described in [Center training results](center-training-20261114.md): the alternative BTR
learner (IQN, IMPALA encoder, 32 channels, 8 quantiles, noisy layers, Munchausen, gamma 0.99, learning rate 1e-4, weight
decay 0.01) on the Galaxy 1 Center of the Universe setup ([the setup](center-of-universe.md)), config
[`center-altbtr-novelty-20261113.yaml`](../config/center-altbtr-novelty-20261113.yaml), one seed, canonical slot 3 start,
no demonstration, no anchor, no curriculum. Each block is a two-hour wall-clock budget with four workers, resumed from the
previous block's checkpoint. **No attempt reached the end-location gate.** Training stopped after block 148 on December 2
(30,209,784 real decisions) and the owner [closed the stage](#owner-decision-and-final-record-december-5-2026) on
December 5. Block numbers are those of the chain script's log; interrupted runs that were repeated have no number.

"Route" is the `opening_advance` field of `attempts.jsonl` (fraction of the route confirmed). The numbers are over the
stochastic collection attempts of each block, not frozen greedy evaluations. Position-novelty visit counts are per worker
and restart with each block.

## Per-block results, blocks 26 to 62

| Block | New real decisions | Total real decisions | Attempts | Median route | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| 26 | 247,080 | 5,884,600 | 428 | 47.34% | wall 47 to 48% for blocks 26 to 31 |
| 27 | 244,216 | 6,128,816 | 399 | 47.77% | |
| 28 | 244,520 | 6,373,336 | 390 | 47.48% | |
| 29 | 246,620 | 6,619,956 | 388 | 47.22% | |
| 30 | 241,668 | 6,861,624 | 419 | 47.91% | |
| 31 | 241,212 | 7,102,836 | 398 | 47.93% | |
| 32 | 242,192 | 7,345,028 | 449 | 48.88% | |
| 33 | 250,596 | 7,595,624 | 593 | 27.53% | temporary regression, recovered inside the block |
| 34 | 243,920 | 7,839,544 | 396 | 56.32% | step to about 57% |
| 35 | 225,248 | 8,064,792 | 331 | 57.73% | |
| 36 | 209,712 | 8,274,504 | 288 | 60.83% | wall at 60.8% |
| 37 | 208,232 | 8,482,736 | 283 | 60.83% | |
| 38 | 139,008 | 8,621,744 | 192 | 60.80% | stopped early by the memory guard (clean checkpoint) |
| 39 | 249,272 | 8,871,016 | 355 | 60.72% | best 61.94% |
| 40 | 19,628 | 8,890,644 | 31 | 47.22% | stopped by the owner for a video evaluation |
| 41 | 200,556 | 9,091,200 | 359 | 47.76% | regression for about 240 attempts, then recovery |
| 42 | 186,988 | 9,278,188 | 294 | 60.26% | |
| 43 | 240,388 | 9,518,576 | 350 | 60.36% | one attempt at 68.1% |
| 44 | 238,412 | 9,756,988 | 336 | 60.78% | 47 attempts above 65% |
| 45 | 240,068 | 9,997,056 | 337 | 67.42% | step: second half of the block at about 70% |
| 46 | 239,776 | 10,236,832 | 309 | 70.67% | |
| 47 | 241,340 | 10,478,172 | 325 | 71.19% | wall at about 71% |
| 48 | 237,808 | 10,715,980 | 302 | 71.49% | |
| 49 | 241,632 | 10,957,612 | 391 | 71.16% | best 75.20%, regression in the middle |
| 50 | 240,904 | 11,198,516 | 320 | 72.33% | best 78.51% |
| 51 | 242,004 | 11,440,520 | 327 | 59.10% | about 57.7% for 165 attempts, then 75% |
| 52 | 242,804 | 11,683,324 | 286 | 79.07% | |
| 53 | 244,936 | 11,928,260 | 412 | 79.07% | best 87.12%, regression at the end |
| 54 | 244,520 | 12,172,780 | 382 | 36.56% | regression for 300 attempts, then 83% |
| 55 | 244,744 | 12,417,524 | 264 | 83.19% | best 89.75% |
| 56 | 246,176 | 12,663,700 | 288 | 84.34% | |
| 57 | 244,852 | 12,908,552 | 298 | 85.47% | best 90.76% |
| 58 | 244,680 | 13,153,232 | 310 | 86.91% | |
| 59 | 246,000 | 13,399,232 | 256 | 90.28% | best 95.63% |
| 60 | 245,596 | 13,644,828 | 300 | 90.92% | |
| 61 | 246,040 | 13,890,868 | 290 | 91.63% | best 95.57% |
| 62 | 248,188 | 14,139,056 | 376 | 37.33% | regression for about 200 attempts, 92% before and after; best 95.57% |

## What blocks 26 to 62 show

- The median route advanced through plateaus (about 47.5%, 60.8%, 71%, 79%, 84%, 91%). Each plateau had a stretch of
  several blocks where almost every attempt died at the same place, then a minority of attempts passed it, then the
  median followed.
- Seven blocks (33, 41, 49, 51, 53/54, 62, and block 40's first ten minutes) contain a temporary regression of 100 to 300
  attempts where the median fell to 4 to 35% and recovered without intervention, usually inside the same block. The cause
  is not established. A frozen stochastic evaluation of the block 39 checkpoint, recorded while block 40 was in a
  regression, reached the same 47.2% as the training attempts of that time (two attempts, deaths after 586 and 620
  decisions), so at least some of the effect lives in the checkpoint's weights and not only in the collector.
- The best attempt of block 59 reached 95.63% of the route; blocks 60 to 62 did not exceed it. The gate additionally needs
  the agent to be grounded and alive inside the 300-unit sphere, so the last part of the route may be a short wall.

## Per-block results, blocks 63 to 148

| Block | New real decisions | Total real decisions | Attempts | Median route | p90 | Best | Stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 63 | 239,668 | 14,378,724 | 254 | 92.93% | 93.81% | 95.72% |  |
| 64 | 208,720 | 14,587,444 | 220 | 93.08% | 94.30% | 96.54% |  |
| 65 | 215,260 | 14,802,704 | 221 | 93.24% | 94.93% | 97.14% |  |
| 66 | 216,324 | 15,019,028 | 240 | 93.36% | 94.93% | 96.45% |  |
| 67 | 214,064 | 15,233,092 | 257 | 93.09% | 94.93% | 97.14% |  |
| 68 | 223,724 | 15,456,816 | 224 | 94.93% | 95.17% | 96.61% |  |
| 69 | 231,232 | 15,688,048 | 241 | 94.93% | 95.05% | 97.28% |  |
| 70 | 95,744 | 15,783,792 | 97 | 94.97% | 96.45% | 97.55% | memory guard |
| 71 | 1,280 | 15,785,072 | 0 | - | - | - | memory guard |
| 72 | 199,308 | 15,984,380 | 239 | 96.45% | 96.54% | 98.10% |  |
| 73 | 209,008 | 16,193,388 | 354 | 37.20% | 96.52% | 97.17% |  |
| 74 | 213,852 | 16,407,240 | 441 | 37.20% | 45.90% | 97.20% |  |
| 75 | 211,568 | 16,618,808 | 386 | 37.11% | 96.45% | 97.79% |  |
| 76 | 214,980 | 16,833,788 | 462 | 37.19% | 37.40% | 96.47% |  |
| 77 | 212,528 | 17,046,316 | 434 | 37.60% | 38.52% | 97.34% |  |
| 78 | 167,204 | 17,213,520 | 170 | 96.45% | 96.57% | 97.77% |  |
| 79 | 173,732 | 17,387,252 | 263 | 39.33% | 96.57% | 97.65% |  |
| 80 | 169,724 | 17,556,976 | 324 | 39.27% | 96.45% | 97.32% |  |
| 81 | 160,268 | 17,717,244 | 179 | 96.45% | 96.50% | 97.62% |  |
| 82 | 160,036 | 17,877,280 | 211 | 44.66% | 96.58% | 99.20% |  |
| 83 | 159,988 | 18,037,268 | 233 | 39.27% | 96.52% | 98.75% |  |
| 84 | 160,016 | 18,197,284 | 198 | 96.45% | 96.66% | 98.33% |  |
| 85 | 157,956 | 18,355,240 | 300 | 43.77% | 44.90% | 97.68% |  |
| 86 | 89,088 | 18,444,328 | 168 | 43.91% | 44.98% | 46.07% | memory guard |
| 87 | 195,832 | 18,640,160 | 358 | 45.14% | 45.99% | 97.67% |  |
| 88 | 197,884 | 18,838,044 | 356 | 47.22% | 47.50% | 47.99% |  |
| 89 | 190,820 | 19,028,864 | 350 | 47.68% | 47.70% | 48.07% |  |
| 90 | 192,120 | 19,220,984 | 323 | 47.70% | 47.84% | 48.13% |  |
| 91 | 174,704 | 19,395,688 | 291 | 48.04% | 49.17% | 49.36% |  |
| 92 | 176,152 | 19,571,840 | 283 | 49.17% | 49.25% | 49.36% |  |
| 93 | 176,084 | 19,747,924 | 278 | 49.17% | 49.25% | 55.98% |  |
| 94 | 191,868 | 19,939,792 | 289 | 56.40% | 57.38% | 57.76% |  |
| 95 | 221,992 | 20,161,784 | 333 | 59.28% | 60.11% | 60.43% |  |
| 96 | 62,464 | 20,224,248 | 90 | 60.43% | 60.43% | 60.43% | memory guard |
| 97 | 47,872 | 20,272,120 | 68 | 60.43% | 60.43% | 60.43% | memory guard |
| 98 | 223,020 | 20,495,140 | 313 | 60.43% | 60.47% | 60.72% |  |
| 99 | 219,528 | 20,714,668 | 331 | 60.56% | 62.02% | 68.88% |  |
| 100 | 101,888 | 20,816,556 | 145 | 61.85% | 69.67% | 70.80% | memory guard |
| 101 | 212,984 | 21,029,540 | 269 | 70.78% | 71.66% | 72.50% |  |
| 102 | 218,844 | 21,248,384 | 296 | 61.60% | 72.55% | 74.76% |  |
| 103 | 213,180 | 21,461,564 | 276 | 72.46% | 72.94% | 77.94% |  |
| 104 | 213,608 | 21,675,172 | 272 | 75.05% | 77.79% | 80.07% |  |
| 105 | 174,196 | 21,849,368 | 218 | 78.11% | 79.88% | 81.26% |  |
| 106 | 175,320 | 22,024,688 | 202 | 79.85% | 80.80% | 83.86% |  |
| 107 | 175,228 | 22,199,916 | 185 | 80.32% | 81.35% | 84.21% |  |
| 108 | 24,576 | 22,224,492 | 24 | 80.32% | 82.98% | 83.14% | memory guard |
| 109 | 30,464 | 22,254,956 | 31 | 80.36% | 83.10% | 85.75% | memory guard |
| 110 | 256 | 22,255,212 | 0 | - | - | - | memory guard |
| 111 | 4 | 22,255,216 | 0 | - | - | - | stop request |
| 112 | 203,268 | 22,458,484 | 229 | 82.60% | 83.20% | 85.05% |  |
| 113 | 214,940 | 22,673,424 | 234 | 83.04% | 84.21% | 89.64% |  |
| 114 | 215,596 | 22,889,020 | 236 | 83.21% | 85.32% | 89.59% |  |
| 115 | 214,104 | 23,103,124 | 243 | 84.27% | 86.90% | 90.70% |  |
| 116 | 234,416 | 23,337,540 | 390 | 57.73% | 83.07% | 89.62% |  |
| 117 | 252,144 | 23,589,684 | 372 | 82.84% | 85.93% | 89.66% |  |
| 118 | 251,612 | 23,841,296 | 277 | 85.99% | 89.59% | 93.28% |  |
| 119 | 225,724 | 24,067,020 | 232 | 89.39% | 89.67% | 90.91% |  |
| 120 | 216,084 | 24,283,104 | 227 | 89.59% | 89.66% | 90.70% |  |
| 121 | 217,172 | 24,500,276 | 228 | 89.59% | 89.92% | 91.74% |  |
| 122 | 216,720 | 24,716,996 | 251 | 87.93% | 90.90% | 93.06% |  |
| 123 | 214,920 | 24,931,916 | 223 | 91.61% | 92.91% | 94.23% |  |
| 124 | 210,268 | 25,142,184 | 206 | 92.64% | 93.28% | 95.22% |  |
| 125 | 218,508 | 25,360,692 | 226 | 93.02% | 94.95% | 96.67% |  |
| 126 | 216,300 | 25,576,992 | 239 | 93.19% | 95.00% | 96.70% |  |
| 127 | 217,428 | 25,794,420 | 297 | 58.12% | 94.81% | 97.14% |  |
| 128 | 214,324 | 26,008,744 | 234 | 94.93% | 96.25% | 97.28% |  |
| 129 | 219,896 | 26,228,640 | 214 | 95.01% | 96.45% | 97.14% |  |
| 130 | 220,220 | 26,448,860 | 219 | 96.45% | 96.58% | 97.54% |  |
| 131 | 206,548 | 26,655,408 | 201 | 96.45% | 96.45% | 97.20% |  |
| 132 | 216,548 | 26,871,956 | 223 | 96.45% | 96.45% | 96.85% |  |
| 133 | 243,672 | 27,115,628 | 256 | 96.45% | 96.47% | 97.65% |  |
| 134 | 238,520 | 27,354,148 | 247 | 96.45% | 96.49% | 98.23% |  |
| 135 | 217,276 | 27,571,424 | 235 | 96.45% | 96.45% | 97.61% |  |
| 136 | 193,152 | 27,764,576 | 238 | 95.08% | 96.58% | 97.34% |  |
| 137 | 216,348 | 27,980,924 | 219 | 96.45% | 96.62% | 98.83% |  |
| 138 | 247,728 | 28,228,652 | 243 | 96.45% | 96.48% | 98.36% |  |
| 139 | 247,528 | 28,476,180 | 239 | 96.45% | 96.50% | 97.55% |  |
| 140 | 221,756 | 28,697,936 | 219 | 96.45% | 96.48% | 98.75% |  |
| 141 | 256,408 | 28,954,344 | 373 | 96.45% | 96.45% | 97.42% |  |
| 142 | 254,328 | 29,208,672 | 317 | 75.50% | 96.45% | 97.53% |  |
| 143 | 255,200 | 29,463,872 | 425 | 61.92% | 79.92% | 96.57% |  |
| 144 | 252,992 | 29,716,864 | 291 | 81.68% | 96.49% | 97.38% |  |
| 145 | 245,636 | 29,962,500 | 324 | 77.27% | 92.03% | 94.54% |  |
| 146 | 137,728 | 30,100,228 | 159 | 85.84% | 92.41% | 94.17% | memory guard |
| 147 | 256 | 30,100,484 | 0 | - | - | - | memory guard |
| 148 | 109,300 | 30,209,784 | 132 | 89.59% | 94.04% | 95.14% | stop request |

Block 71 stopped on the memory guard before any attempt ended. In blocks 63 to 148 no attempt recorded the gate.

## What blocks 63 to 148 show

- **First 96.45% median (block 72).** The median rose from about 93% to 96.45%.
- **Unstable level (blocks 73 to 84).** Block medians alternated between about 37% and 96.45%. The best attempt of the
  run, 99.20%, happened in block 82, whose median was 44.66%.
- **Long setback and rebuild (blocks 85 to 129).** The median fell to about 44% and did not return inside the block, as
  earlier regressions had. It climbed again through plateaus near 47%, 49%, 60%, 72%, 80%, 83%, 90% and 93%.
- **Plateau (blocks 130 to 141).** Medians of 96.45% except block 136 (95.08%).
- **Final regression (blocks 142 to 148).** Medians of 75.50%, 61.92%, 81.68%, 77.27%, 85.84% and 89.59% (block 147
  stopped before any attempt ended). The run ended inside this regression.

The cause of the setback and of the final regression is not established.

## Operations notes

- A native access violation inside zlib's `compress()` crashed three checkpoint saves (blocks 28, 32 and 33 of the
  chain). Replay checkpoints are now stored without deflate (`np.savez`), which `np.load` reads in both layouts.
- The chain script stops below 25 GB of free disk and now removes the `replay.npz` of old blocks (keeping the two newest)
  below 50 GB. Weights (`agent.pt`) and manifests of every block are kept, so old checkpoints can still be evaluated but
  no longer resumed.
- A 20-block cap in the chain script stopped training for about 5.4 hours after block 62 before it was noticed; the cap
  was raised and training resumed at block 63.
- The block cap was later 60 per chain start. Repeated memory-guard stops led to
  a 20 minute pause between early stops; the stops of blocks 146 and 147 coincided with other experiments using RAM.
- Interrupted runs without a final checkpoint were repeated from the previous block: the three zlib crashes, one silent
  chain death during block 75 and the first run of block 140, which was ended by the owner.
- Nothing here counts imagined or synthetic data as a mission completion; the real-decision counter only grows with
  emulator decisions.

## Follow-up on December 5, 2026

The local block logs contain 53,020 attempts in 153 run folders, including 1,274
from five interrupted runs that have no final summary. No row recorded
`goal_reached` or a RAM star. The last checkpoint contains 30,209,784 real
decisions and the block ended with `owner_stop`.

The highest logged route-prefix progress was 99.20% (block 82, worker 02,
episode 9). The agent timed out after 1,378 decisions. Its closest alive,
grounded sample was 774.6 world units from the marker, whose radius is 300.
Route-prefix progress measures the ordered waypoints covered and is independent
of whether the agent entered the marker.

The retained end-of-block-82 policy was evaluated in Dolphin from slot 3 with
frozen weights and at most 3,000 decisions per seed. The selected checkpoint came
after the highest-progress training attempt. All four evaluation attempts ended
in deaths, with zero gate arrivals and zero stars.

| Evaluation | Seed | Decisions | Route prefix |
| --- | ---: | ---: | ---: |
| Greedy | 20261205 | 448 | 37.11% |
| NoisyNet and sampled quantiles, epsilon 0 | 20261205 | 449 | 36.37% |
| NoisyNet and sampled quantiles, epsilon 0 | 20261206 | 448 | 37.11% |
| NoisyNet and sampled quantiles, epsilon 0 | 20261207 | 447 | 37.11% |

The local manifests for these runs are in `eval-dqn-video-20261205-100901-548228`
and `eval-dqn-video-20261205-101048-040858` under
`runs/model-free/center-novelty-20261113/altBTR/`. The agent SHA-256 is
`9e6c9e23601597448b5f23dbae95c206a3163ffa4870e92b1c0a9512fd8bb7d8`.
The frozen evaluator now records gate arrivals as `goal_reached`, with separate
flags for canonical and assisted starts. The RAM-star fields keep their original
meaning. No optimizer updates or training decisions were added during this review.

## Recorded replay of the 99.20% attempt (December 5, 2026)

The full action trace of the 99.20% attempt survived in the worker episode log, so
`scripts/replay_center_attempt.py` re-applies its 1,378 recorded actions from the
canonical slot 3 start through the same motor profile and native backend. The replay
reproduced the attempt exactly: 0.0 maximum position deviation over all decisions, the
same health, scene frame and route prefix (99.1982%), and the same idle timeout. It ends
alive and grounded at 1 HP, 1,057.2 units from the 300-unit marker. Every row matches the
source except wall-clock time and the position-novelty reward, which differs because a
new worker starts with fresh visit counts.

- Run: `runs/model-free/center-novelty-20261113/altBTR/replay-center-attempt-20261205-212544-049774`
- Video: `policy.mp4`, 1,174x660, 8,269 frames, 4 min 36 s, silent 1x game time
- Deliverable copy: `.local/deliverables/center-of-universe-99.20-block82-replay.mp4`
  (SHA-256 `823f87a0e315b323c47bb55eec959945b32896a75508231b2e9bf80a5ad10ea5`)

The best frozen checkpoint evaluation retained in this run reached 96.45% of the route
prefix (block 139, three seeds, 100% geometric projection, all deaths), so the 99.20%
trajectory is reproducible from the recorded action trace but not by reloading the
mid-block-82 weights, which were not retained. A replay is not a new policy rollout and
does not count as a mission completion.

## Best attempt after the 99.20% run (December 5, 2026)

The next-highest logged attempt was 98.83% (attempt 48825, block
`dqn-20261127-033541-765696`, worker 02, episode 5, 1,165 decisions). Its recorded
actions replay exactly from the canonical start (0.0 maximum position deviation and the
same death). The closest alive, grounded sample was 1,176.0 units from the marker (radius
300); the agent then walked off the edge and died, ending the episode without a gate
arrival. The replay reward differs only in the position-novelty columns, for the same
fresh-visit-count reason as above.

- Run: `runs/model-free/center-novelty-20261113/altBTR/replay-center-attempt-20261205-215025-167294`
- Video: `policy.mp4`, 1,174x660, 6,991 frames, 3 min 53 s, silent 1x game time
- Deliverable copy: `.local/deliverables/center-of-universe-98.83-best-after-99.20-replay.mp4`
  (SHA-256 `ea1dd9abe72f8e1ecf1202afcfc470859a3c04144fcf58b741e50aa85f0b6522`)

The subsequent logged attempts stay below it: 98.75% twice, then 98.36% and 98.33%.

## Best attempt without a death (December 5, 2026)

The highest non-death attempt other than the 99.20% run was 95.74% (attempt 47177,
block `dqn-20261126-113120-390431`, worker 02, episode 53, 1,461 decisions). Its recorded
actions replay exactly from the canonical start (0.0 maximum position deviation and the
same timeout). The agent ends alive and grounded at 1 HP on the same idle timeout,
1,438.1 units from the marker; its closest alive, grounded sample was 1,242.4 units.
There is no gate arrival and no star.

- Run: `runs/model-free/center-novelty-20261113/altBTR/replay-center-attempt-20261205-220943-058159`
- Video: `policy.mp4`, 1,174x660, 8,767 frames, 4 min 52 s, silent 1x game time
- Deliverable copy: `.local/deliverables/center-of-universe-95.74-survivor-replay.mp4`
  (SHA-256 `8d8da49ce33020e5e85cbfa25e01e00ffe2d0bfe0e69fcdcf072f84cb14ae2ec`)

The 161 non-death full-start attempts rank as 99.20%, then this 95.74%, then two at
89.59%, then 83.26%. The 98.83% attempt gets closer to the marker (1,176.0 units) but
dies by walking off the edge, as documented above.

## The 89.59% replay (December 5, 2026)

For comparison, the next surviving attempts are two at 89.59% in block
`dqn-20261125-152512-166548` (workers 01 and 03, episode 34). The worker 01 trace
replays exactly from the canonical start (0.0 maximum position deviation and the same
timeout). It ends alive and grounded at 1 HP, 6,963.9 units from the marker; its closest
alive, grounded sample was 6,559.2 units. This is well before the final section.

- Run: `runs/model-free/center-novelty-20261113/altBTR/replay-center-attempt-20261205-222515-783483`
- Video: `policy.mp4`, 1,174x660, 9,079 frames, 5 min 03 s, silent 1x game time
- Deliverable copy: `.local/deliverables/center-of-universe-89.59-survivor-replay.mp4`
  (SHA-256 `215a7732ed9574ef489fbd4c71328f5d7694012354eb121175370f5c0266b031a`)

## Training timeline to 95%, 96% and 99% (December 6, 2026)

The numbers below come from each block's `attempts.jsonl` and `status.json` and from the
`time` column of the worker episode CSVs. A step is one real decision (12 emulated
frames); the optimizer updates once every four decisions. "Active" time is the sum of the
block `elapsed_seconds` values (two-hour blocks, so it excludes idle gaps between
blocks); "calendar" time runs from the chain start on November 13, 2026 at 12:25 local
(UTC-3). All times are local (UTC-3).

| Milestone | Local date and time | Real decisions | Optimizer updates | Active time | Calendar days |
| --- | --- | ---: | ---: | ---: | ---: |
| First >= 95% (95.6297%, attempt 29920, death) | Nov 20, 12:09 | 13,358,700 | 3,339,103 | 115.9 h (4.8 d) | 7.0 |
| First >= 96% (96.5415%, attempt 31189, death) | Nov 21, 01:58 | 14,382,992 | 3,595,171 | 124.3 h (5.2 d) | 7.6 |
| Exact plateau value 96.4498% (attempt 31473, death) | Nov 21, 04:33 | 14,654,808 | 3,663,124 | 126.9 h (5.3 d) | 7.7 |
| First block median at 96.45% (`dqn-20261121-205543-575779`) | Nov 21, 20:55 | 15,785,072 at block start | - | 137.2 h (5.7 d) | 8.4 |
| First >= 98% (98.0983%, attempt 32852, death) | Nov 21, 22:18 | 15,921,560 | 3,979,805 | 138.6 h (5.8 d) | 8.4 |
| First >= 99% (99.1982%, attempt 35972, alive timeout) | Nov 23, 01:33 | 17,746,504 | 4,436,031 | 157.8 h (6.6 d) | 9.6 |
| Sustained 96.45% median (`dqn-20261126-133208-268923`) | Nov 26, 13:32 | 26,228,640 at block start | - | 241.4 h (10.1 d) | 13.0 |

The first 95% attempt was a tail event: its block had a median of 90.28% and a maximum
of 95.63%. The first 96% attempt already passed the value that later became the median
barrier, and the exact 96.4498% appeared two and a half hours later. The median first
reached 96.45% on November 21 at 20:55 (block 72); it was unstable through block 84, was lost
and rebuilt in blocks 85 to 129, and from November 26 at 13:32 six consecutive blocks (130 to
135) held the 96.45% median. The chain ended after 148 blocks and 53,020 full-start attempts with
30,209,784 real decisions, 277.05 active hours (about 11.5 days) and 19.1 calendar days.

### Reference machine

| Component | Value |
| --- | --- |
| Laptop | Acer Predator PHN16-72 |
| CPU | Intel Core i9-14900HX, 24 cores and 32 threads, 2.2 GHz base |
| RAM | 32 GB (34,049,417,216 bytes) |
| GPU | NVIDIA GeForce RTX 4070 Laptop, 8 GB VRAM, driver 556.29 |
| OS | Windows 11 Home Single Language, build 26300 |
| Disk | 1,023,008,567,296 bytes on C: (about 953 GiB), 40.5 GiB free on December 6, 2026 |
| Python | 3.11.9 |
| PyTorch | 2.14.1+cu126, CUDA 12.6 |
| Emulator | patched Dolphin 2609a native build, four native workers |

The run averaged about 109,000 decisions per active hour (about 30 per second); the
99.20% block reported 22.2 decisions per second in its own `status.json`.

## Owner decision and final record (December 5, 2026)

The owner reviewed the 96.45% late-training plateau and accepted it as evidence that
the agent already traverses the stage route, so no further training is planned on this
stage. The chain stays stopped at 30,209,784 real decisions (block 148, `owner_stop`).
The decision does not change the success gate: no attempt reached the 300-unit end
marker or a RAM star, and the plateau remains a route-prefix result rather than a
completion.

The reference recording is the 6x accelerated GIF in the README
(`docs/assets/smg1/center-of-universe-99.20-route-6x.gif`), generated from
`runs/model-free/center-novelty-20261113/altBTR/replay-center-attempt-20261205-212544-049774`.
The full-speed copy is `.local/deliverables/center-of-universe-99.20-block82-replay.mp4`.
Replays reproduce recorded policy actions; they are not new rollouts and add no training
decisions.

## Retained checkpoint release (December 5, 2026)

The best retained checkpoint (block 139, `dqn-20261127-074334-195914`, 28,476,180 real
decisions; 96.45% frozen greedy with seeds 11, 23 and 47, all deaths) is published with
the exact 99.20% action trace and its full-speed replay video in the
[`center-agent-v1` release](https://github.com/PedroM2626/smg-rl/releases/tag/center-agent-v1).
The release contains `agent.pt` and `manifest.json` for frozen evaluation but not the
3.4 GB replay buffer, so training cannot be resumed from it. The exact 99.20% weights
were not retained; the release includes the trace and documents that limit instead of
presenting a re-created policy as the original run.

The release notes and the asset name `center-agent-96.45-block143.zip` call this
checkpoint block 143. That counts run folders; in the numbering of this page it is
block 139 (block 143 here is part of the final regression).
