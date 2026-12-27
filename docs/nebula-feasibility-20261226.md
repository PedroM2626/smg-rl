# Feasibility study: native Super Mario Galaxy 1 backend via Nebula (Petari)

Date: December 26, 2026.

This study evaluates whether **Nebula v2.0.0** ([keepvaibin/nebula](https://github.com/keepvaibin/nebula),
built on the 100% [SMGCommunity/Petari](https://github.com/SMGCommunity/Petari)
C++ decompilation of *Super Mario Galaxy*, `RMGE01`) can serve as a native
digital twin / high-throughput backend for SMG1 stages in `smg-rl`
(`SweetSweetGalaxy`, `KoopaBattleVs3Galaxy` / The Center of the Universe, and
`ToyTimeGalaxy`).

> **Scope and evidence boundary:** This document records a source-level
> architectural and local-toolchain audit of `.local/nebula-study` (shallow clone
> of `keepvaibin/nebula` `main`, v2.0.0), plus live fixed-step single-process
> benchmarks on Nebula 2.0.0 Portable (`.local/nebula-portable/`, ignored by
> Git), including direct 3D-stage warps into `BeltConveyerExGalaxy` (Sweet Sweet
> Galaxy) and `KoopaBattleVs3Galaxy` (The Center of the Universe). Section 6
> adds headless (no GPU) and multi-process measurements. Section 7 replays one
> recorded Dolphin run open loop in Nebula. Section 8 measures 84x84 pictures
> every 12th frame, inside the Nebula process. Section 9 compares Nebula's
> pictures with Dolphin's. Section 10 connects Nebula to Python and lets a frozen
> agent play, section 11 adds fast restarts, section 12 is the first training, section 13
continues it for two hours, and section 14 studies where that agent stops.

## 1. Key architectural findings

Inspection of Nebula v2.0.0 reveals that almost every primitive required for a
deterministic RL environment already exists upstream:

| RL requirement | Upstream Nebula v2.0.0 primitive | Verified source location |
| --- | --- | --- |
| Native 60 Hz SMG1 physics without emulation | `smg_game.dll` (Petari C++ compiled to x86-64 AVX2, plain C ABI `nebula_game_attach` / `nebula_game_run`) | `native/include/nebula_game_api.h` |
| Unthrottled deterministic stepping | `NEBULA_EXT_FIXED_STEPS` (disables wall/audio clocks; frame-for-frame deterministic across runs) | `native/include/nebula_host_extension.h` |
| Zero Windows audio / ETW overhead | `NEBULA_EXT_NO_SOUND_DEVICE` | `native/include/nebula_host_extension.h` |
| Headless execution (zero GPU rendering) | `nebula_native_host` mode in `host_main.cpp` (drops render records on arrival) | `native/host/host_main.cpp` |
| Hidden windowed execution (for pixels) | `--hidden`, `--renderer vulkan\|d3d11\|d3d12`, `--extension <dll>` | `native/host/host_main.cpp` |
| Direct control injection | `NebulaExtensionControls` (Wii Remote + Nunchuk buttons, stick X/Y, shake) | `native/include/nebula_host_extension.h` |
| Direct stage warp & skip opening tour | `MR::requestChangeStageInGameMoving(stage, scenario)` and `benchmark_arrival(stage, scenario)` | `tools/test_driver/luma_test/luma_test.c`, `native/include/nebula_game_api.h` |
| Exact C++ telemetry (no volatile RAM pointers) | `MR::getPlayerPos()`, `MR::getPlayerGravity()`, `LiveActor.mVelocity`, `MarioActor.mHealth`, `MR::isDead()`, `GameDataFunction::hasPowerStar()`, `MR::setFixedRandomSeed()` | `tools/test_driver/luma_test/luma_test.c` |
| Disc import (`RMGE01`) | `crates/nebula-import` using `nod = "=1.4.4"` (`game.pak` output; no copyrighted assets in repo) | `crates/nebula-import/Cargo.toml` |

## 2. Local toolchain audit (development laptop)

Checked on December 26, 2026:

- **Present locally:** `git 2.55.0`, portable MSVC + Windows 10 SDK
  (`.local/msvc/setup_x64.bat`), `cmake.exe` + `ninja.exe`
  (`.local/build-python/bin/`), `cargo 1.99.0`.
- **Gaps identified:**
  1. Installed Rust toolchain targets `x86_64-pc-windows-gnu` without
     `dlltool.exe` on `PATH`; compiling `nebula-import` from source failed on
     `getrandom`/`windows-sys` (`dlltool.exe: program not found`). Adding the
     MSVC Rust target (`rustup target add x86_64-pc-windows-msvc`) resolves this.
  2. Building `smg_game.dll` from source (`native/build.ps1`) requires **LLVM 21+**
     (`clang++.exe` and `libclang.dll`), which is not currently installed.
- **Zero-LLVM shortcut:** the official `Nebula v2.0.0` GitHub release ships
  `Nebula-Setup.exe` (308.8 MB), which supports a **Portable** install into
  `.local/nebula-portable/`, providing prebuilt `Nebula.exe`, `NebulaVk.exe`,
  `NebulaD11.exe`, `smg_game.dll`, and disc-to-`game.pak` import.

## 3. Two concrete integration paths

### Path A — Extension + Luma mod on prebuilt Nebula 2.0.0 (lowest effort)
1. Install Nebula 2.0.0 Portable into ignored `.local/nebula-portable/` and
   import `data/Super Mario Galaxy (USA) (En,Fr,Es).nkit.iso` into `game.pak`.
2. Compile a small `--extension` DLL with `.local/msvc/setup_x64.bat` using
   `NEBULA_EXT_FIXED_STEPS | NEBULA_EXT_NO_SOUND_DEVICE`, bridging controls and
   telemetry over shared memory (same pattern as `SMGRLBridge`) with a companion
   Luma mod (modeled on `tools/test_driver/luma_test/luma_test.c`) for stage
   warp and exact `MarioActor` telemetry.
3. **Limitation:** still renders every frame unless patched; best for validating
   physics equivalence and stage resets quickly.

### Path B — Custom headless / skip-11-frames host loading `smg_game.dll` (maximum throughput)
1. Build a minimal C++ host with existing MSVC + CMake + Ninja that loads
   `smg_game.dll` via `nebula_game_attach` / `nebula_game_run`.
2. **State-based RL (pure physics):** drop all `submit_frame` lists (zero GPU)
   for unthrottled CPU-only native SMG1 physics.
3. **Visual RL (84×84 pixels):** drop 11 of every 12 `submit_frame` lists and
   render only the 12th frame directly into an 84×84 grayscale target in shared
   memory.

## 4. Licensing and scientific validation requirements

- **License boundary:** Nebula is licensed under **GPL-3.0-only**. Any Nebula
  binary, host, or extension linked to Nebula headers must remain in a separate
  local process under `.local/` communicating over shared memory, keeping
  `smg-rl` MIT-licensed and never committing game assets or GPL binaries.
- **Physics equivalence gate (mandatory before trusting results):** replay a
  recorded Dolphin action sequence (e.g., the Sweet Sweet human recording or the
  99.20% Center action trace) inside Nebula and verify coordinate and event
  agreement.
- **Visual transfer gate (if Dolphin remains the final evaluation target):**
  measure pixel differences between Nebula's renderer and Dolphin Vulkan; any
  policy trained in Nebula must be evaluated frozen in Dolphin before claiming a
  Dolphin completion.
- **Galaxy 2 note:** Nebula covers SMG1 (`RMGE01`) only. SMG2 (`SB4E01`) has a
  separate Rust/Vulkan static recompilation project
  ([tangerineturtle1/Faceship](https://github.com/tangerineturtle1/Faceship)),
  not yet audited here.

## 5. First local execution and fixed-step smoke benchmark (December 26, 2026)

1. **ROM import note (`.nkit.iso`):** `Nebula-Setup.exe` (`nebula-import`,
   `nod 1.4.4`) failed directly on the NKit-scrubbed `.nkit.iso`
   (`Reading partition FST ... failed to fill whole buffer`). Extracting the
   DATA partition via `DolphinTool.exe extract -g -q` into a temporary folder
   and passing that folder to `Nebula-Setup.exe --portable --no-denoiser --unattended`
   succeeded with exit code `0`, producing `.local/nebula-portable/content/game.pak`
   and prebuilt `NebulaVk.exe` / `smg_game.dll` / `smg_game_plain.dll`.
2. **Custom `--extension` DLL:** a minimal C++20 extension
   (`.local/nebula-rl-bench/rl_bench_ext.cpp`) was compiled with the local
   portable MSVC toolchain (`.local/msvc/setup_x64.bat`) with
   `NEBULA_EXT_FIXED_STEPS | NEBULA_EXT_NO_SOUND_DEVICE` and launched via
   `NebulaVk.exe --console-log 1 --hidden 1 --pak ... --saves ... --data ... --extension rl_bench_ext.dll`.
3. **Measured single-process throughput (warmed Vulkan cache, full 12/12 frame
   rendering at `2560×1440`, no Python pixel readback):**
   - **Boot/title smoke (1,200 frames after 120 warmup):** `3.385 s` →
     **`354.53 FPS`** (`5.91×` real-time, `29.54` eq. 12-frame dec/s).
   - **3D stage benchmarks** via a freestanding zero-import LumaCore mod
     (`.local/nebula-rl-bench/rl_stage_mod.c`) calling
     `MR::requestChangeStageInGameMoving` after save slot 1 creation/load,
     measuring 1,200 active gameplay frames (after 120 warmup frames) with live
     forward-stick + jump input and direct `MR::getPlayerPos()` /
     `MarioActor.mHealth` telemetry:

| Stage (Scenario 1, Mario) | Internal name | Wall (1,200 f) | Native 3D FPS | Speedup vs 60 Hz | Eq. 12-frame dec/s (1 worker) | Max displacement | HP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sweet Sweet Galaxy | `BeltConveyerExGalaxy` | 4.471 s | **268.37 FPS** | 4.47× | **22.36 dec/s** | 9,420.0 units | 3→3 |
| The Center of the Universe | `KoopaBattleVs3Galaxy` | 6.706 s | **178.94 FPS** | 2.98× | **14.91 dec/s** | 8,995.5 units | 3→3 |

   *Note:* even while rendering **all 12 of 12 frames at 2560×1440**, a single
   Nebula process already matches or exceeds isolated 1-worker Dolphin Center
   throughput (`14.2 dec/s` on Dec 14; `~3.3 dec/s` per worker in today's
   4-worker sync Dolphin check). The major remaining speedup lies in skipping
   the 11 intermediate rendered frames (or building the headless host
   `nebula_native_host` with zero GPU rendering).

## 6. Headless host: zero-GPU physics throughput (December 26, 2026)

### Build and required patches

`nebula_native_host` was built alone with the local MSVC + CMake + Ninja (no
LLVM), from the exact release commit `56155652`, and loads the prebuilt
`smg_game.dll`. Contrary to section 1, the upstream headless mode **does not
work as shipped** for this purpose. Three local changes were needed:

1. The game aborts at boot (`TypedDraw.cpp:577`, "the host made no index list")
   because every resource id is `0`; the stubs now return distinct non-zero ids.
2. The headless host always reports a controller at rest; extension controls are
   now forwarded to the game.
3. The headless host never loads mods; the telemetry/warp mod is now loaded from
   an environment variable.

The patched GPL-3.0 host, probe and scripts stay in the ignored
`.local/nebula-headless/` and are not part of this MIT repository.

### Determinism and render parity

Player position (exact float bits), HP, dead flag and frame number were compared
on every reported gameplay frame, with the same scripted input:

| Comparison | Sweet Sweet | Center |
| --- | --- | --- |
| Headless repeated run | identical, 20,120 frames | identical, 8,120 frames |
| Headless vs hidden Vulkan host | identical, 1,320 frames | identical, 1,320 frames |
| 16 concurrent headless processes | all identical | all identical |

Dropping rendering therefore did not change the observed physics. This shows
Nebula agrees with **itself**; section 7 covers agreement with Dolphin.

### Throughput

Gameplay frames divided by wall time, including respawn/reload time; decisions
are 12 frames. Single-process rows:

| Stage | Vulkan, all frames rendered | Headless | Gain |
| --- | ---: | ---: | ---: |
| Sweet Sweet | 275 FPS / 23.0 dec/s | 3,351 FPS / 279 dec/s | 12.2x |
| Center | 247 FPS / 20.6 dec/s | 1,304 FPS / 109 dec/s | 5.3x |

Concurrent headless processes, one game thread each (aggregate is total gameplay
frames over the slowest worker's wall time):

| Processes | Sweet Sweet dec/s | Center dec/s | Peak total working set (sampled) |
| ---: | ---: | ---: | ---: |
| 1 | 274 | 109 | 0.15 GiB |
| 4 | 684 | 290 | 0.41 GiB |
| 8 | 827 | 326 | 0.82 GiB |
| 16 | 995 | 373 | 1.59 GiB |

Scaling flattens after about four processes. Internal worker threads (default 29
vs 1 or 4) made little difference to one process.

### Limits of these numbers

- An unrelated CPU/GPU training job was running on the laptop throughout, so
  these are single measurements under contention, not an idle-machine ceiling.
- The scripted policy (forward plus periodic A) dies often. The section 5 rows
  also contain respawns: `dead_frames: 0` and `HP 3->3` there do not mean Mario
  survived, since the probe does not report during the death sequence.
- **There are no pixels.** The current agents are visual, so these rates apply
  only to state-based training or to skipped frames. Section 8 measures the
  rate with pictures.
- No Python bridge, policy inference or learner is included.

### Next milestones

1. Compare the section 13 training with and without the two changes proposed in
   section 14, in equal short blocks.
2. Reduce the learner's cost per update, which now limits the rate.

## 7. Open-loop comparison with Dolphin

The Sweet Sweet human recording (`human-20261028-104704-776198`, attempt 3) was
replayed in headless Nebula. It has 1,734 two-frame inputs (3,468 frames), and an
October 28 replay already reproduced it in Dolphin. Positions are compared
at every sample. Nothing corrects Mario during the replay, so any
difference carries forward.

**Result: the movement matches closely, but the full run does not.** Nebula
follows Dolphin for 750 of 1,735 samples (1,498 frames, about 25 s, 21,629 of
45,694 units travelled). Mario then misses a platform edge and falls. **The star
is not reached in Nebula.** This is not strict trajectory equivalence.

| Samples | Largest position error | Largest height error | What happens |
| --- | ---: | ---: | --- |
| 0-91 | 0.10 units | 0.000 | Standing, then a straight walk |
| 92-349 | 2.95 units | 0.0001 | Jumps, crouches, long jumps, moving platforms |
| 350-749 | 27.8 units | 21.0 | One turn adds about 25 units; includes a spin |
| 750 onward | not comparable | not comparable | Missed platform edge |

Height stays within 0.01 units up to sample 734, through every jump and the first
spin. The error is mostly horizontal: a heading difference of about 0.0004 rad
from the first steps, then a turn at samples 350-354 that Nebula carries slightly
further. The cause of both is **not known**. Small changes to the stick bias or to
the diagonal stick value did not remove them.

### Three values were fitted to this recording

- Button and stick latency: 1 frame. Neighbouring values (0 and 2) are about
  100 times worse on the walk.
- Spin latency: 2 frames. It gives a height difference of 0.00 after the spin;
  1 and 3 frames do not.
- Platform phase: 3,835 frames after respawn.

They were chosen on the same trace that is scored, after searching well over a
hundred phases, so the 750 samples are a best case and not a held-out result.
One recording on one stage was tested; Center was not.

### Findings that matter for training

- **Platform phase dominates.** The first belt is six pieces with different
  holes, repeating every 1,200 frames; the logged ranges of later belts imply
  about 1,000. The wrong piece makes the same inputs fall within a few seconds.
  A Nebula start must reproduce or randomize this phase.
- **A new save cannot spin.** The game grants the spin through a story event, so
  the probe mod now calls `MR::setPlayerSwingPermission(true)`. The section 6 runs
  did not use spin.
- **Different off-screen rules are not the cause here.** Nebula keeps objects
  running in a wider view than the console. Restoring the original 16:9 test left
  the match length unchanged at the phases tried (not at 3,835), but it did change
  the trace after Mario had fallen,
  so it may matter on other stages.

### Verdict on the equivalence gate

Strict open-loop equivalence: **failed**. The agreement still supports Nebula as a
candidate for state-based pretraining, where a policy sees and corrects its own
position; that transfer is **untested**. Dolphin remains the reference, and any
Nebula-trained policy needs a frozen Dolphin evaluation before a completion is
claimed.

## 8. Visual rate: one 84x84 picture every 12 frames

**Result: on Center, Nebula with pictures collects about 4 to 5.7 times as many
decisions per second as Dolphin on the same laptop.** Python, policy inference and the
learner are not included in the Nebula numbers.

### How it works

The stock `NebulaVk.exe` 2.0.0 runs hidden. A local extension intercepts the
game's `submit_frame` call, so the renderer draws one game frame in 12 and
discards the other lists. The scene is drawn at 256x144, read back from the GPU
through a named pipe, and reduced to 84x84 grey inside the extension. The loop is
closed: the game stays stopped at the decision frame until its own picture has
arrived, about 4 ms with one process.

One setting matters: with an unlimited frame rate, Nebula turns on frame
interpolation and delays the real picture by about 17 ms. `max_fps=60` turns
that off; game steps are not limited by it. A fixed wait of up to 2 ms before
each present remains in the renderer.

### Checks

| Check (2,400 play frames, each stage) | Sweet Sweet | Center |
| --- | --- | --- |
| Pictures received / requested | 198 / 198 | 199 / 199 |
| Positions vs headless and vs drawing every frame | identical | identical |
| Pictures, repeated run | 198 of 198 pixel-identical | 199 of 199 pixel-identical |
| Pictures vs drawing every frame, exact matches | 115 of 198 | 105 of 199 |
| Largest mean difference in one picture (0-255) | 0.11 | 0.06 |

Skipping frames therefore changes a few pixels in some pictures (up to 60 levels
in one pixel). The cause was not investigated. No picture was missing in any
scaling run below.

### Throughput

Decisions per second: all play frames divided by the slowest process's wall time,
divided by 12. Respawn time is included and startup is not. Where two runs were
made, both are shown.

| Processes | Sweet Sweet | Center | Dolphin, Center (December 14) |
| ---: | ---: | ---: | ---: |
| 1 | 88 | 57 | 14.2 |
| 2 | 133 | - | 22.5 |
| 4 | 293 / 245 | 178 / 157 | 31.3 |
| 6 | 346 | 207 | 38.0 |
| 8 | 235 / 377 | 215 / 226 | 41.7 |
| 12 | 253 | - | 45.9 |

Six to eight processes is the useful range on this machine. Eight added at most
2.6 GiB of GPU memory. GPU use was already near 100% at times with one process.

### Limits of these numbers

- **The comparison with Dolphin is not like for like.** The Dolphin row
  ([training.md](training.md#collection-throughput-and-route-frontier-starts))
  comes from the project's own collector with random actions, on another day. The
  Nebula runs use a scripted policy and stop at the 84x84 array, before Python.
- An unrelated GPU training job was running, and some runs had one slow process
  (the 235 and 253 rows), so the values vary by tens of percent.
- The learner shares the same GPU and will lower the rate. That is not measured.
- Section 9 compares these pictures with Dolphin's. The visual transfer gate in
  section 4 is still open.

## 9. Picture comparison with Dolphin

**Result: the two renderers draw almost the same picture. The large differences
come from the state of the scene, not from the renderer.** Existing agents still
change many of their choices, about as many as when Dolphin's own picture is
shifted by 2 frames.

The section 7 recording was replayed in rendered Nebula, with positions
bit-identical to the headless replay. Each picture was cropped and reduced like the
agent's input and compared with the 84x84 picture Dolphin had recorded. Only
samples before Mario's fall are used.

### Pictures

Nebula matches best when its picture is taken 2 frames earlier than Dolphin's at
the same Mario position, so Dolphin's pictures are about 2 frames older.

| Samples | Mean difference (0-255) | Correlation | What differs |
| --- | ---: | ---: | --- |
| 1-100 | 26-28 | 0.67-0.71 | Mario sat down during the 64 s wait for the platform phase; camera and forks differ |
| 126-325 | 7-8 | 0.91-0.97 | Matching scene |
| 376-575 | 25-33 | 0.37-0.54 | The second area's platforms are at another point of their cycle |
| 601-675 | 5-7 | 0.91-0.96 | Matching scene |
| 701-749 | 18-22 | 0.24-0.48 | Not examined |

In the matching belt section (samples 110-339):

- Half of the pixels differ by at most 1 grey level.
- The view matches to within 0.2% in scale and about 1 pixel in 640.
- What remains is the moving clouds, the star-shaped pointer that only Dolphin
  shows above Mario, and the score counter.
- For scale, Dolphin's own pictures 2 frames apart differ by 13.1 on average here;
  Nebula and Dolphin differ by 8.2.

One start offset cannot align every moving object. The first belts match while the
second area's platforms do not.

### Agent reaction

Three frozen Sweet Sweet checkpoints saw the same moments from both sources (251
four-picture stacks from the matching samples). The table shows how often the
greedy action equals the one chosen from Dolphin's pictures.

| Picture source | Final checkpoint (Nov 7) | Nov 5 | Nov 3 |
| --- | ---: | ---: | ---: |
| Dolphin, shifted 2 frames later | 65% | 53% | 49% |
| Nebula, 480-line scene, aligned | 64% | 56% | 51% |
| Nebula, 144-line scene, aligned | 58% | 52% | 41% |
| Nebula, 480-line scene, not aligned | 57% | 47% | 41% |

- **The agents are fragile to any small change**, including one in Dolphin alone.
- Pasting Dolphin's clouds into Nebula's belt pictures raised agreement by 7 to 13
  points. The pointer and the score counter had no consistent effect.
- In the cave (71 stacks), Nebula agreed less than the shifted Dolphin picture for
  all three checkpoints (59% / 48% / 68% against 68% / 68% / 75%).

### Resolution

The section 8 rates used a 144-line scene. A 480-line scene in a 640x360 window is
closer to Dolphin and costs 7% to 9%: 78, 244 and 302 decisions/s with 1, 4 and 6
processes, against 86, 263 and 329 in the same session. Use the 480-line setting.

### What this does not show

- These are reactions to a human's route (section 10 lets an agent play), which the
  agents did not follow, so agreement is not a success rate.
- One recording in one stage; neighbouring samples are strongly related.
- For transfer, vary the start phase and pointer in training and
  measure success in Dolphin. Do not expect current checkpoints to work unchanged.

## 10. Python bridge and first agent play

**Result: the bridge works, but the final Sweet Sweet agent does not finish the
stage in Nebula. It also fails in Dolphin as soon as the start is delayed by 2
frames,** so this test says more about the agent than about Nebula.

### Bridge

Shared memory and two events connect Python to one Nebula process. Python sends the
held controls for each of the 12 frames; Nebula runs them, stops, and returns the
picture, Mario's position and health. Actions go through the project's own
`advance_action`. The bridge code is local and ignored by Git, like the rest of the
Nebula host work.

| Check | Result |
| --- | --- |
| Human recording through the bridge vs the scripted replay | 5,323 frames, positions identical |
| Dolphin agent's own button sequence, replayed blindly | within 2.2 units for 40 decisions, then separates |
| Star signal | connected; no run here reached the star (tested in section 11) |

Two input differences were found and corrected:

- **Held spin.** Dolphin keeps shaking while the spin button is held; Nebula counts
  one shake per press. After damage Mario ignored the only shake and fell. The bridge
  now repeats the shake every 2 frames. The human replay is unaffected.
- **Waiting pose.** Mario sits down during the wait for the platform phase. A jump
  240 frames before the start makes him stand again at the same position.

### The frozen agent

The final checkpoint (`dqn-20261107-112836-050758`, greedy, no training) started
after the same extra delay in both programs. The route is the share of its successful
Dolphin path reached in order. A run ends on the star, death, or 120 decisions
without progress.

| Extra delay (frames) | Dolphin | Nebula, picture 2 frames old | Nebula, newest picture |
| ---: | ---: | ---: | ---: |
| 0 | **star**, 99.6% | 14.0% | 2.7% |
| 2 | 46.4% | 11.5% | 3.3% |
| 12 | 6.3% | 5.8% | 3.3% |
| 30 | 3.8% | 5.8% | 6.3% |
| 60 | 20.2% | 3.3% | 3.8% |
| 120 | 4.3% | 3.3% | 5.8% |
| 300 | 3.3% | 2.7% | 3.3% |
| 600 | 2.3% | 2.7% | 2.7% |

- With no delay and the 2-frame-old picture, the agent chose the same first 28
  actions as in Dolphin.
- From 12 frames of delay on, both programs give mostly early failures.
- The agent learned one exact sequence, not how to play the stage. This agrees with
  earlier results: it succeeded in only 3 of 6 runs with rare random actions.
- Repeating all 16 Nebula runs gave 15 identical results; one ended at another
  position after the same number of decisions. The cause was not examined. Dolphin's
  zero-delay run was repeated once and reached the star both times.

### Rate through Python

With the 480-line picture reaching Python and actions that keep Mario alive:

| Processes | Decisions/s |
| ---: | ---: |
| 1 | 84 |
| 4 | 257 |
| 6 | 340 |

One 8-second window each, no policy or learner, with an unrelated training job on the
GPU. Dolphin's collector gives 14, 31 and 38 with the same counts (section 8).
Starting a process takes about 4 to 11 seconds, and each episode here needed a new
process. Section 11 removes that restart.

### What this does not show

- One agent, one stage and one run per delay. The routes are not success rates.
- It does not show whether a policy trained in Nebula works in Dolphin.

## 11. Fast restarts and star signal

**Result: an episode now restarts in about 0.15 s without closing Nebula, always
at the same start, and the star signal works.** Nothing was trained.

Nebula has no savestates. The bridge instead makes Mario lose a life and gives the
life back, so the game reloads the stage itself. Two details matter:

- The start used in training is the one after a lost life. A plain stage load puts
  Mario about 550 units earlier.
- Stages move the restart point forward at checkpoints. The bridge puts the original
  one back, otherwise a restart after a checkpoint begins in mid-stage.

| Check (Sweet Sweet) | Result |
| --- | --- |
| Restarts at the expected start position | 40 of 40, in 3 processes, 35 after a real death |
| Same delay and actions, in another order and in another process | 12 of 12 with identical positions |
| Pictures in those repeats | 544 of 616 identical |
| Restart while playing | about 0.15 s |
| Restart after the star | about 0.6 s (one full stage load first) |
| Star signal | seen in 2 of 2 tests |

- The largest picture differences were in the corner counters, mainly the lives
  counter. The agent's crop includes part of it.
- For the star test Mario was **moved next to the star**. It checks the signal
  only and is not a mission completion.
- A fall is reported 90 frames after Mario's last play frame, so the last decisions
  of a lost episode can cover the fall.

### Rate with deaths and restarts

Random actions, a random start delay of 12 to 311 frames, and every death and restart
included (one 9-second window each, an unrelated training job on the GPU):

| Processes | Decisions/s |
| ---: | ---: |
| 1 | 77 |
| 4 | 235 |
| 6 | 302 |

This has no policy and no learner. Dolphin's collector gives 14, 31 and 38 (section 8).

A start delay changes the first platforms' phase. Whether that is enough variety to
stop an agent from memorizing one sequence is not known until one is trained.

## 12. First training in Nebula (30 minutes)

**Result: the agent made progress from varied starts, and part of it carried over to
Dolphin. It did not reach the star.** Its route in Dolphin is short, but longer than
that of an agent trained for one hour in Dolphin itself.

### Setup

The project's `train_dqn` ran unchanged with Nebula workers in place of Dolphin's
(local code, ignored by Git). The run is
`runs/model-free/nebula-sweet-20261226/block1/dqn-20261226-181805-364073`.

- Learner and reward of `config/benchmark6h-altbtr-novelty-20261118.yaml`, from
  scratch, no demonstration, 6 asynchronous workers, one seed.
- Variation: start delay of 0 to 600 frames; buttons late by 1 or 2 frames in 30% of
  the decisions; picture 1 to 3 frames old; small brightness and pixel noise.
- Two changes of rule: no novelty bonus below height -300, and Mario counts as dead
  below -2000 (the lowest route point is -58).

It used 117,316 decisions, 28,815 updates and 4,247 episodes, all ended by a death,
in 1,808 seconds. No worker failed. These are decisions played in Nebula, so they are
**not** added to the Dolphin decision totals.

### Learning curve

Route reached, in percent, for the episodes of each block of decisions. The reference
is the one-hour Dolphin run `altBTR-pf` (112,740 decisions).

| Decisions | Nebula median | Nebula best | Dolphin median | Dolphin best |
| --- | ---: | ---: | ---: | ---: |
| 0-20,000 | 2.9 | 7.9 | 2.9 | 5.5 |
| 20,000-40,000 | 2.9 | 6.8 | 2.9 | 4.9 |
| 40,000-60,000 | 2.9 | 16.0 | 2.9 | 3.4 |
| 60,000-80,000 | 3.5 | 23.0 | 4.9 | 6.7 |
| 80,000-100,000 | 5.3 | 28.8 | 5.0 | 5.0 |
| 100,000-end | 7.7 | 22.4 | 5.0 | 5.0 |

### Frozen test

Greedy, no noise, the same 16 start delays from 0 to 600 frames (plus 24 idle frames).
No run reached the star.

| Agent | Played in | Route median | Mean | Best |
| --- | --- | ---: | ---: | ---: |
| After 75 s of training | Nebula | 0.0% | 0.0% | 0.0% |
| **Trained in Nebula, 30 min** | Nebula | 10.1% | 10.0% | 15.2% |
| Same, at Dolphin's platform phase | Nebula | 9.8% | 9.5% | 14.9% |
| **Trained in Nebula, 30 min** | **Dolphin** | **5.3%** | **6.7%** | **12.5%** |
| Trained in Dolphin, 1 hour | Dolphin | 2.9% | 3.6% | 6.7% |

- In Dolphin, the Nebula agent went further than the Dolphin agent from 15 of 16
  starts.
- It loses about half of its median route when moved to Dolphin. The platform phase
  does not explain this: at Dolphin's phase it still reaches 9.8% in Nebula. The
  remaining differences in picture, input or physics were not separated.

### Rate

65 decisions/s over the whole run, against 31 in the Dolphin reference: about twice as
fast, not eight times. **The learner is now the limit**: one update takes 45 ms, and
there is one update per 4 decisions. An unrelated training job shared the GPU.

### What this does not show

- One seed per agent. The two agents also differ in novelty bonus, start delays,
  noise and number of workers, so the gain is not due to Nebula alone.
- The Dolphin agent never trained with start delays, which this test uses.
- All routes are below 30%, so nothing is known about the later areas, where
  Nebula's platforms were out of phase with Dolphin's (section 9).

## 13. Two more hours of training in Nebula

**Result: the same agent went from 5.3% to 41.5% of the route in Dolphin (median of 16
starts). It still has no star.** The best training attempt reached 61.9%. With 16
more starts the Dolphin gain holds, but the gap to Nebula did not shrink as the table
below suggests (section 14).

### Runs

Same learner, rewards and variation as section 12, resumed with its replay and new
random delays and noise. The two hours were split by a failure (below).

| Block | Decisions at end | Updates at end | Seconds | End |
| --- | ---: | ---: | ---: | --- |
| 1 (section 12) | 117,316 | 28,815 | 1,808 | time budget |
| 2 | 469,800 | 116,936 | 4,267 | **worker failure**, agent saved |
| 3 | 658,650 | 164,148 | 2,947 | time budget |

The decisions were played in Nebula and are not added to the Dolphin totals.

### Learning curve in training (with noise and random delays)

| Decisions | Median route | 90th percentile | Best |
| --- | ---: | ---: | ---: |
| 150,000-200,000 | 10.9 | 15.2 | 49.3 |
| 250,000-300,000 | 14.9 | 24.1 | 53.9 |
| 350,000-400,000 | 22.4 | 44.4 | 55.1 |
| 500,000-550,000 | 28.4 | 48.2 | 54.7 |
| 550,000-600,000 | 35.1 | 50.4 | 61.9 |
| 600,000-650,000 | 47.8 | 53.2 | 58.4 |

### Frozen test

Greedy, no noise, the same 16 start delays as section 12. No run reached the star.

| Agent after | Nebula median | Nebula best | Dolphin median | Dolphin mean | Dolphin best |
| --- | ---: | ---: | ---: | ---: | ---: |
| Block 1 | 10.1% | 15.2% | 5.3% | 6.7% | 12.5% |
| Block 2 | 27.4% | 53.8% | 25.3% | 28.1% | 50.5% |
| Block 3 | 48.1% | 53.8% | **41.5%** | **35.2%** | **53.2%** |

- Dolphin stays less regular: 2 of the 16 starts ended below 10% after block 3 (4 of
  16 after block 2), against none in Nebula.
- Many runs end between 48% and 54% of the route in both programs. The cause was not
  studied.
- These 16 starts were reused after every block. They were not used to choose
  anything, but new starts are needed for a final measure.

### The failure and its fixes

Block 2 stopped after 71 minutes. Two faults in the local bridge met:

1. The first 1-Up Mushroom that a process picks up, near 54% of the route, stops play
   until A is pressed. The bridge took the pause for a death, and the next restart did
   not answer. It now presses A, and play goes on after 42 frames.
2. The recovery opened a new Nebula before the old one had closed. It now waits for the
   old process and tries again if needed. A restart also counts only when Mario stands
   at the start.

Killed and frozen processes both recovered in tests, and 15 of 16 frozen runs were
identical with the old and new bridge (the same repeatability as before). In blocks 1
and 2, 1 of 8,118 episodes had this false death and none began at a wrong place. Block
3 had neither in 1,268 episodes.

### What this does not show

- One seed, and no Dolphin run of the same length and settings to compare with.
- Nothing past 62% of the route has been played, so later differences between the two
  programs are still unknown.

## 14. What stops the agent at 48-54%, and the gap to Dolphin

### The barrier

**Result: the hall after 46% of the route is hard, and the training gives the agent
little chance to learn it.** Its moving chocolate floor has holes, and the way turns.
The picture is clear there and shows the holes. Two training problems were measured;
that they cause the barrier is likely but not proven.

The chance of passing each part, by decisions of training (attempts that reached it):

| Decisions | 20% to 30% | 30% to 46% | 46% to 50% | 50% to 54% |
| --- | ---: | ---: | ---: | ---: |
| 300,000-400,000 | 34% (456) | 29% (157) | 58% (45) | 4% (26) |
| 400,000-500,000 | 45% (568) | 54% (255) | 29% (137) | 15% (40) |
| 500,000-600,000 | 66% (570) | 63% (378) | 25% (240) | 14% (59) |
| 600,000-658,650 | 80% (332) | 73% (267) | 27% (196) | 8% (52) |

Earlier parts keep improving. The hall does not, after hundreds of attempts.

1. **The agent stopped trying five of its eight actions.** Left, right, back, crouch
   and "none" were 16% of the actions in the first 50,000 decisions, 0.1% in the next
   50,000 and none after that. In the hall it uses only jump (73%), spin (20%) and
   forward (8%). An older agent that reached the star in Dolphin turns and makes long
   jumps (crouch, then jump) there. The run has no random actions (`epsilon` 0). The
   one-hour Dolphin run with the same algorithm narrowed in a similar way.
2. **Real progress in the hall is often not paid.** Credit needs a position within 500
   units of the human line and at most 1,500 units ahead of the last credit. The human
   line curves inside the hall; the agent cuts across or follows the outer wall. Of 488
   attempts that entered, 159 were past 56% while still above the floor's edge, and
   only 2 were credited with it. These figures come from replaying the rule with 4,000
   and 1,000 units on the recorded positions; the present rule, replayed the same way,
   matched all 1,268 logs. Many of these attempts were in the air and then fell.

Most attempts still end in a real fall: 118 of the 488 never touched the floor, and
208 touched it in only 1 to 3 decisions.

Other players took over at 46% in Nebula, from 24 starts of which 16 got that far:

| Player in the hall | Median position reached | Best | Past 56% |
| --- | ---: | ---: | ---: |
| Same agent | 48.0% | 57.7% | 1 |
| Older agent with a star in Dolphin | 47.9% | 53.0% | 0 |
| Same agent, 25% random actions | 48.6% | 52.8% | 0 |
| Same agent, 50% random actions | 48.3% | 53.1% | 0 |

So other actions alone do not open the way at once; the hall needs a learned sequence.

Proposed test, using the existing collection-only `exploration.epsilon` option: a small
share of random actions, plus a separate route file with the wider limits, against the
unchanged settings for the same time. The signed route file stays as it is.

### The gap between Nebula and Dolphin

**Result: the gap did not shrink measurably. The large first gap was mostly the luck
of 16 starts.** Each agent played 16 new starts in both programs, 32 in total.

| Agent after | Nebula median | Dolphin median | Nebula mean | Dolphin mean | Dolphin / Nebula, means (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Block 1 | 10.0% | 6.8% | 8.6% | 7.4% | 0.86 (0.7-1.1) |
| Block 2 | 26.2% | 25.4% | 30.3% | 28.3% | 0.93 (0.7-1.2) |
| Block 3 | 48.1% | 41.5% | 38.8% | 33.5% | 0.87 (0.7-1.1) |

- For block 1 the first 16 starts gave 10.1% against 5.3%; the new ones gave 6.5%
  against 9.6%, the opposite order.
- For block 3 the new starts were harder in both: 30.8% in Nebula, 37.1% in Dolphin.
- Dolphin is 7% to 14% lower in all three blocks, but every interval includes no gap.
  Falls before 10% of the route are more common there (4 of 32 against 0 and 1 of 32
  after blocks 2 and 3).

The transfer was good from the start, probably because of the varied training. On the
251 paired moments of section 9, these agents choose the same action from Nebula's and
Dolphin's pictures in 96%, 92% and 92% of the cases (blocks 1, 2, 3), against 51% to
64% for the older agents. They also use fewer different actions, which makes agreement
easier, so the variation was not isolated as the cause.
