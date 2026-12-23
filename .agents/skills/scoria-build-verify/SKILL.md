---
name: scoria-build-verify
description: Build, compile GLSL shaders, run Vulkan validation/parity tests, and enforce Scoria safe-mode, memory-ceiling, and lossless constraints on Windows PowerShell 5.1 + MSVC 2022. Use before compiling, testing, benchmarking, or committing Scoria changes.
---

# Scoria Build & Verify

## Hard Guardrails
- Target **Full-256** `Qwen4-35B-A3B-Uncensored-AD-IQ4_XS` only (zero `REAP-160`, zero `mmap`).
- Default mode stays **100% lossless (`KL=0.0`, `--asd-regret 0.0`)**. Experimental or logit-altering flags must default OFF.
- Memory ceiling: **`<= 10.0 GB` decimal** total engine.
- Never modify `README.md`. Never run `git push` unless explicitly requested.
- Do **not** retry DeltaNet WY `C=16` (benchmarked `+262 ms` slower, reverted in `shaders/deltanet_prefill.glsl`).
- Stop and report if the same command fails twice in a row.

## Toolchain Paths (Verified)
- MSVC 2022: `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`
- CMake: `C:\Program Files\CMake\bin\cmake.exe`
- Vulkan SDK: `C:\VulkanSDK\1.4.363.0` (`glslc.exe` at `C:\VulkanSDK\1.4.363.0\Bin\glslc.exe`)
- Generator: Ninja (configured in `build/` with `/W4`, `/O2`, `/arch:AVX2`, `/std:c11`, `/utf-8`)

## Build & GLSL Compile (PowerShell 5.1)
PowerShell 5.1 has no `&&`. Wrap `vcvars64.bat` + build in single-quoted `cmd /c '...'`:

```powershell
cmd /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake --build build --config Release'
```

- Clean reconfigure (only if `CMakeLists.txt` changed or `build/build.ninja` missing):
  ```powershell
  cmd /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build'
  ```
- Single-shader quick check (mirrors `CMakeLists.txt`):
  ```powershell
  & "C:\VulkanSDK\1.4.363.0\Bin\glslc.exe" --target-env=vulkan1.3 -O -fshader-stage=compute -I shaders shaders\<name>.glsl -o build\spv\<name>.spv
  ```
  `deltanet_ckpt_m8.spv` compiles `shaders/deltanet_ckpt.glsl` with `-DDN_MAX_M=8`.
- **Gate:** `/W4` **0 warnings, 0 errors**; `glslc` **0 errors**.

## Verification Tests
1. **Vulkan Self-Test & Validation (mandatory):**
   ```powershell
   .\build\test_vk_vs_cpu.exe --self-test --validate
   ```
   Require `ALL PASSED` and `vk_val=0/0` (0 errors, 0 warnings).
2. **DFlash2 GPU Parity (when touching draft/Vulkan kernels):**
   ```powershell
   .\build\test_dflash2_gpu.exe "$env:TEMP\dflash2_golden_ref.bin" "C:\models\qwen4-35b-a3b\dflash2_q8.scdf2" "C:\models\qwen4-35b-a3b\dflash2_q4k.scdf2" "build/spv"
   ```
   Require `DF-2 GPU TEST PASSED (0 failures)` and `vk_val=0/0`.
3. **Default Byte-Identical Parity:** Confirm omitted/default flags match baseline output verbatim.

## Safe-Mode Runtime Rules (Benchmarks & Long Serves)
- Check power plan is **Balanced** (`381b4222-f694-41f0-9685-ff5bb260df2e`):
  ```powershell
  powercfg /getactivescheme
  ```
- Mandatory flags on long runs/benchmarks (RAM bit-flip mitigation):
  `--prefix-cache-slots 1 --max-cache-mib 6800` and `cooldown=2s` between items.
- Do not rely on `start_scoria_server.bat` or `run_core300.py` defaults for safe mode; override `--max-cache-mib 6800` and `--cooldown-s 2.0` explicitly.

## Local Commit Convention
- Stage only files modified for the current track (`git add <paths>`). Never commit dirty unrelated files (e.g. `README.md`, logs, untracked dumps).
- Use exact track marker prefix for auto-detection:
  `chore(track0):`, `feat(track1):`, `feat(track2):`, `feat(track3):`, `feat(track3b):`, `feat(track4):`, `perf(track5):`.
