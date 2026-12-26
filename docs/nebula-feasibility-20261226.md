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
> Galaxy) and `KoopaBattleVs3Galaxy` (The Center of the Universe). No Python
> pixel readback, multi-worker scaling, or Dolphin physics equivalence replay
> has been run yet.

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
4. **Next milestones:**
   - Replay a recorded Dolphin action trace (e.g., Sweet Sweet human recording
     or Center 99.20% trace) inside Nebula to quantify physics equivalence.
   - Build the headless / skip-11-frames host loading `smg_game.dll` and an
     84×84 shared-memory RL bridge to measure multi-worker throughput.
