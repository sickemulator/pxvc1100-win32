# pxvc1100-win32 LLM Inference on the 2008 Leadtek WinFast PxVC1100 (Toshiba SpursEngine SE1000)

> **Hardware Video Codec Documentation:** See the [SE1000 Hardware H.264 / MPEG-2 Codec Takeover Protocol](docs/codec_takeover_protocol.html) for verified MeP firmware opcodes (`0x38`& `0x4F`), XDR `I420` framebuffer layout, and 1+3 SPE streaming pipeline notes.

> **Related Cell SPE Video Work:** For open-source Cell Broadband Engine SPE H.264, MPEG-2, and AV1 decoding (plus GCC 16 SPU toolchain restoration) on PS3/Cell Linux by Ren- Rebe, see [xrbln/spe-offload](https://github.com/rxrbln/spe-offload).

Native C++20 / Cell SPE SIMD LLM inference engine, GGUF runner, and Ollama/OpenAI-compatible HTTP server running on the **2008 Leadtek WinFast PxVC1100** PCIe x1 coprocessor (**Toshiba SpursEngine SE1000**, 4x Cell Broadband Engine SPEs @ 1.5 GHz + 128 MB XDR DRAM @ 12.8 GB/s) on modern 64-bit Windows 10/11.

---

## Verified Benchmark Results (4 Cell SPEs @ 1.5 GHz + 94 MiB XDR Budget)

> **Execution Partitioning Note:** *"N/N layers on SPE"* refers to **projection weight matrices** (`Q`/`K`/`V`/`O` and `gate`/`up`/`down` `MUL_MAT` ops, plus fused SwiGLU and `RMSNorm` inside `fused5`). **KV cache storage, multi-head attention (`Q*K^T` softmax and `V` accumulation), RoPE, and any unoffloaded `output.weight` (`wcls`) projections always execute on the host CPU.**

### 1. `llama.cpp` / LM Studio GGML Backend (`ggml-spursengine.dll`, Host KV Cache `-nkvo`)

All rows below use the `GGML_BACKEND_API_VERSION 3` plugin in LM Studio / `llama-server.exe` with KV cache kept in system RAM (`-nkvo`, Flash Attention off) and `MUL_MAT` / fused SwiGLU ops offloaded to `SpursEngine0`:

| Model | Backend & Flags | XDR DRAM Used | Weight / Op Placement | Prefill (`45 tok`) | Single-Stream Decode (`128 tok`) |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **SmolLM2-135M-Instruct** (`Q4_K_M`) | **Host CPU Baseline** (`-ngl 0`) | `0 MB` | 30/30 layers + KV on Host CPU | 57.53 tok/s | **324.24 tok/s** |
| **SmolLM2-135M-Instruct** (`Q4_K_M`) | **SpursEngine0** (`-ngl 99 -nkvo`) | **68.34 MB** | 30/30 projection weights + SwiGLU on SPE, KV + Attn on Host | **218.93 tok/s** (**3.81x**) | 21.97 tok/s (per-op PCIe) |
| **SmolLM2-135M-Instruct** (`Q5_K_M`) | **Host CPU Baseline** (`-ngl 0`) | `0 MB` | 30/30 layers + KV on Host CPU | 51.05 tok/s | **292.38 tok/s** |
| **SmolLM2-135M-Instruct** (`Q5_K_M`) | **SpursEngine0** (`-ngl 99 -nkvo`) | **70.59 MB** | 30/30 projection weights + SwiGLU on SPE, KV + Attn on Host | **225.94 tok/s** (**4.43x**) | 21.48 tok/s (per-op PCIe) |
| **SmolLM2-360M-Instruct** (`Q4_K_M`) | **Host CPU Baseline** (`-ngl 0`) | `0 MB` | 32/32 layers + KV on Host CPU | 52.67 tok/s | **125.20 tok/s** |
| **SmolLM2-360M-Instruct** (`Q4_K_M`) | **SpursEngine0** (`-ngl 10 -nkvo`) | **~85.00 MB** | Top 10 projection weights + SwiGLU on SPE, 22 + KV on Host | **154.51 tok/s** (**2.93x**) | 52.67 tok/s (native K-quant) |

### 2. Standalone Native Runner & Server (`pxvc_gguf.exe` / `pxvc_llama.exe` / `pxvc_server.exe`)

Single-stream autoregressive execution directly over `pxvc_transport.hpp` (`IOCTL_SPURS_*`) with KV cache in host RAM:

| Model | Format & Path | XDR DRAM Used | Offload & Fusion Strategy | Generation Speed |
| :--- | :--- | :---: | :--- | :---: |
| **TinyStories-15M** (`stories15M.bin`) | `Q4_0` (`--fused5 --host-wcls`) | **4.78 MB** | 6/6 layers `fused5` on SPE, `wcls` on Host OpenMP | **88.83 tok/s** (`63 tok in 709.2 ms`) |
| **TinyStories-110M** (`stories110M.bin`) | `Q4_0` (`--fused5 --host-wcls`) | **53.25 MB** | 12/12 layers `fused5` on SPE, `wcls` on Host OpenMP | **22.88 tok/s** (`63 tok in 2753.0 ms`) |
| **SmolLM2-135M-Instruct** (`Q4_K_M.gguf`) | GGUF `Q4_K` / `Q6_K` (`--q4`, `fused5` SIMD) | **68.34 MB** | 30/30 layers `fused5` SIMD on SPE, `wcls` on Host | **14.71 tok/s** (`60 tok in 4079.4 ms`) |
| **SmolLM2-135M-Instruct** (`Q5_K_M.gguf`) | GGUF `Q5_K` / `Q6_K` (`--q4`, `fused5` SIMD) | **70.59 MB** | 30/30 layers `fused5` SIMD on SPE, `wcls` on Host | **14.69 tok/s** (`60 tok in 4084.9 ms`) |
| **Nejtron-1-50M-Instruct** (`nejtron50M.gguf`) | GGUF `Q8_0` (`--q8`, per-op) | **61.00 MB** | 14/14 layers + `wcls` on SPE | **11.58 tok/s** (`95 tok in 8205.8 ms`) |
| **SmolLM2-135M-Instruct** (`Q8_0.gguf`, `-ot`) | GGUF `Q8_0` (`--q8`, `-ot "ffn_.*=CPU"`) | **33.75 MB** | 120 `attn_*` on SPE, 90 `ffn_*` + `wcls` on Host | **8.39 tok/s** (`95 tok in 11326.2 ms`) |
| **SmolLM2-135M-Instruct** (`Q8_0.gguf`, 70MB Cap) | GGUF `Q8_0` (`--q8`, partial layers) | **69.75 MB** | 16/30 layers on SPE, 14/30 + `wcls` on Host | **8.28 tok/s** (`95 tok in 11470.1 ms`) |
| **SmolLM2-135M-Instruct** (`Q8_0.gguf`, 96MB Cap) | GGUF `Q8_0` (`--q8`, partial layers) | **95.91 MB** | 22/30 layers on SPE, 8/30 + `wcls` on Host | **6.45 tok/s** (`95 tok in 14725.4 ms`) |
| **SmolLM2-135M-Instruct** (`Q4_K_M.gguf`, baseline) | GGUF `Q4_K` / `Q6_K` (`--q4`, per-op) | **67.50 MB** | 30/30 layers on SPE (pre-SIMD `Q4_K`/`Q6_K`), `wcls` on Host | **5.60 tok/s** (`95 tok in 16957.0 ms`) |
| **SmolLM-135M** (`SmolLM-135M-Q4_0.gguf`) | GGUF `Q4_0` (`--q4`, per-op) | **67.50 MB** | 30/30 layers on SPE (pre-`fused5`), `wcls` on Host OpenMP | **4.81 tok/s** (`63 tok in 13102.9 ms`) |

---

### What's New in v0.2.71 (Published Release)
* **Zero-BSS `F5_RAWFFN` Expansion up to `hidden_dim = 4864` (`spu/llama_matmul_q4.c`, `src/ggml_spursengine.cpp`, `ggml-spursengine.cpp`):**
  * Added `load_x_vec` (aliasing idle `wbuf[1][0]` for `2048 < n <= 4864` with chunked `<= 16,384`-byte MFC DMA) and placed `F5_RAWFFN` intermediate activations at `scratch_ea + 0` (`24,576` B window), keeping SPU Local Store `_end = 0x32390` (`205,712` B) well below the `256 KiB` ceiling with zero extra BSS.
  * Enabled wide-column prefill (`tBase` chunked DMA) and single-dispatch `F5_RAWFFN` (`gate + up + SwiGLU + down`) on **`SmolLM2-360M-Instruct`** (`inter = 2560`, `fused5 = 2365`, `tok0_lp_delta = 0.0018`, `10.14 tok/s`) and **`Qwen2.5-Coder-0.5B-Instruct`** (`inter = 4864`, `fused5 = 1841`, `6.02 tok/s`), gated behind the `PXVC_SPURS_NO_FFN_4864=1` kill switch.
* **Exact `Q6_K` Vector Kernel (`spu/q6k_vec.h`):**
  * Replaced the `Q6_K` dot-product kernel with explicit per-lane `spu_make_f4` unpacking and signed `int8_t` sub-block scaling (`< 1e-7` relative error in Gate 2 `test_q4k_vec`, improving `SmolLM2-360M Q4_K_M` `tok0_lp_delta` from `0.0236` to `0.018`).
* **All 4 Release Gates Passing (`RELEASE-READY: YES`):**
  * Gate 1 (host unit/guard tests), Gate 2 (`test_q4k_vec` across all 7 quant formats), Gate 3 (`test_quant_golden` + `test_f5_parity` across `576x1536`, `960x2560`, `896x4864`, and `2048x2048`), and Gate 4 (all 8 multi-model A/B benchmarks).
### What's New in v0.2.70 (Published Release)

- **Cross-Op Batch Coalescing & 1D Broadcast Bias `ADD` (`include/pxvc_qkv_batch.hpp`, `ggml-spursengine.cpp`):** Added a completion-bitmap lookahead matcher (`PXVC_SPURS_NO_QKV_BATCH=1` opt-out) that coalesces `MUL_MAT` projections sharing `src1` across intervening `VIEW`/`RESHAPE`, `ADD`, `ROPE`, `MUL`, `PERMUTE`, `TRANSPOSE`, and `CONT` nodes, plus 1D row-broadcast `GGML_OP_ADD` support (lifting `Qwen2.5-Coder-0.5B` `-ngl 8` decode from `11.83` to `12.14 tok/s` across 3 launches with bit-identical top-1 logprobs).
- **Gate 1 & Gate 4 Regression Coverage (`tests/test_qkv_batch.cpp`, `tests/gate4_multimodel_ab.ps1`):** Added 7 card-free graph-order and dependency-guard unit tests plus `batch >= 500` Gate 4 verification across all 8 multi-model cases.

### What's New in v0.2.69

- **Hardened Release Pipeline & Single-Source `VERSION` (`scripts/build_release.ps1`):** Single-sourced release versioning (`VERSION = 0.2.69`) with SemVer validation and canonical path-containment guards, pre-package host gate checks (`run_all.ps1 -SkipHardware`), SPU Local Store call-graph budget checks on both `llama_matmul_q4.elf` and `llama_matmul_q8.elf`, portable `-march=x86-64-v2` release binaries, staged `-fsyntax-only` header verification, and automatic pre-package rebuild of `ggml-spursengine.dll` + `ggml_llamacpp.dll` (`install_lmstudio.ps1`) with SHA-256 provenance logging.
- **Backend & Standalone Timeout / Dimension Guards (`src/ggml_spursengine.cpp`, `src/pxvc_server.cpp`, `src/pxvc_gguf.cpp`):** Added 3-second SPU status poll timeouts with a session-wide `wedged` latch across all 5 dispatch paths, `ffn_fused` fault latching (`fused5_latched_off`), `SPURS_STAGING_CHUNK_BYTES` stride guards, `cols <= 2048` / `dim <= 2048` host-fallback placement guards (preventing wedging on `SmolLM2-360M` `2560`-col and `Qwen2.5-0.5B` `4864`-col FFN projections), and full-range `pack_q4_0_from_f32` quantization in standalone runners.

### What's New in v0.2.68

- **Double-Buffered DPI-Aware Telemetry HUD & Seqlock (`pxvc_tray.exe`, `include/pxvc_telemetry.hpp`):** Extended `pxvc::SpursTelemetry` (`Local\PxvcSpursTelemetryV1`) to 96 bytes with an atomic `seq` seqlock (`InterlockedIncrement64`), `fused5Hits`, and `layer5Hits`; upgraded `pxvc_tray.exe` with flicker-free double-buffered GDI rendering, DPI scaling, embedded `pxvc_tray.ico` status badge (`Alive`/`Busy`/`Standby`/`Offline`), off-UI-thread card probing (`WM_PROBE_DONE`), `WM_SETCURSOR`/`IDC_ARROW` handling, and automated GDI leak testing (`tests/test_tray_smoke.ps1`).
- **8-Case Multi-Model Gate 4 & 5-Launch MAD Latency Baseline (`tests/gate4_multimodel_ab.ps1`):** Expanded Gate 4 parity and `[prof]` counter verification across `SmolLM2-135M`, `SmolLM2-360M` (`-ngl 10` hybrid split + native `Q8_0` `qtype = 6` verification), and `Qwen2.5-Coder-0.5B` (`-ngl 8` hybrid split with non-zero QKV biases + `4864`-col FFN), gated against a 5-launch MAD latency baseline (`tests/baselines/gate4_latency.csv`).

### What's New in v0.2.67

- **Full-Layer `F5_LAYER` Fusion (`ggml_backend_spurs_layer_fused`):** Folded `wo` + residual1 + `RMSNorm` + `gate` + `up` + `SwiGLU` + `down` + residual2 into a single `cmd = 5` (`F5_LAYER = 1u`) PCIe dispatch per layer with unshared-consumer validation (`spurs_nodes_unshared`), 4-SPE barrier fault latching (`fused5_latched_off`), and single-layer hardware verification (`tests/test_layer_fused.cpp`, `rel_l2 = 1.39e-05`), boosting `SmolLM-135M-Q4_0` decode to **5.34 tok/s** (`+21.4%`) and `SmolLM2-135M-Instruct-Q4_K_M` (`210/210` XDR tensors) to **5.01 tok/s** (`+38.4%` vs. un-fused `3.62 tok/s`).
- **Multi-Token Prefill & K-Quant Tile Addressing Fix (`cmd == 6` / `step == 1`):** Fixed dense per-tile activation/output addressing (`(t0 & ~3u) * xStrideBytes + (t0 & 3u) * cols * 4u`) across `mul_mat` and `mul_mat_batch` so multi-token prefill works identically for both 4-token tiled `Q4_0` (`cmd == 6`) and single-token-step K-quants (`Q4_K`, `Q6_K`, `Q5_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`), verified by `tests/test_quant_golden.cpp` (`Q4_K` 4-token prefill `token[3]` `max_err = 0.00e+00`).
- **Asymmetric `Q4_0` Quantizer & Guarded Host Elementwise Ops (`PXVC_SPURS_EXTRA_OPS`):** Switched `pxvc::pack_q4_0_from_f32()` to GGML's signed `d = mx / -8.0f` scale with portable `__builtin_bswap32`, added `RESHAPE`/`VIEW`-skipping `K+V` batch coalescing, and verified host-accessible `ADD` / `RMS_NORM` / `MUL` / `ROPE` parity against `ggml-cpu.dll` (`tests/test_extra_ops.cpp`, `max_err = 1.19e-07`).

### What's New in v0.2.66 (Published Release)

- **Single-Dispatch `cmd = 5` (`F5_RAWFFN`) & Native SPU `Q8_0` (`qtype = 6`):** Wired `ggml_backend_spurs_ffn_fused()` directly to the Cell SPE `cmd = 5` (`F5_LAYER | F5_SKIPWO | F5_RAWFFN`) kernel using `ctx->xdrJob + 16384u` as the 32 KiB XDR scratch/barrier window (`100%` FFN fusion hit rate across all 30 layers), and added native Cell SPE `Q8_0` (`dot_q8_row`, `qtype = 6`) support without double quantization.
- **Big-Endian `Q4_0` Requantization & `PXVC_SPURS_REQUANT=0` Opt-Out:** Added `pxvc::pack_q4_0_from_f32()` with big-endian scale byte-swapping (`_byteswap_ulong`), card-free unit verification (`tests/test_requant_q4.cpp`), full-width `TensorKey{bufId, offset}` format map keys, and `PXVC_SPURS_REQUANT=0` opt-out for accuracy-safe CPU retention of `Q5_0` tensors.
- **Worker-Safe Diagnostics & Speculative Feasibility Baseline (`docs/LMSTUDIO_TESTING_NOTES.md`):** Added Win32 `CreateFileA` diagnostic & profiler logging (`PXVC_SPURS_DIAG_LOG` / `PXVC_SPURS_PROF_EVERY`), host-backed compute scratch separation, and solo `Vulkan0` (`44.10 tok/s`, `22.67 ms/tok`) vs. `SpursEngine0` (`4.22 tok/s`, `236.76 ms/tok`) feasibility analysis.

### What's New in v0.2.65 (Published Release)

* **GGML Backend Loader & K-Quant Stride Fixes (`ggml-spursengine.dll`):** Supported zero-size loader probe buffers in `spurs_buft_alloc_buffer()`, enforced 128-byte aligned K-quant row strides and chunked `offset != 0` XDR uploads, and added zero-copy `VIEW`/`RESHAPE` plus standalone `GGML_OP_GLU` fallback (`docs/LMSTUDIO_TESTING_NOTES.md`).
* **`F5_RAWFFN` / `F5_SKIPWO` SPU Kernel Mode (`spu/llama_matmul_q4.c`, `spu/f5_plan.h`):** Added standalone 3-projection FFN mode (`cmd = 5` with `F5_RAWFFN`) and separate `w3_ea` addressing, verified via `tests/test_f5_skipwo.cpp` (`worst = 0 PASS`).
* **Portability & Parser Security Hardening:** Replaced all hardcoded project/toolchain/firmware paths with `pxvc::resolve_asset()` / `pxvc::resolve_firmware()` and environment overrides (`SPURS_ELF_PATH`, `SPURS_FW_PATH`, `LLAMA_CPP_ROOT`, `MSYS2_ROOT`, `WSL_DISTRO`), switched CLI tools to `SetupDi` interface discovery, added strict GGUF & legacy tokenizer bounds checks, and looped Winsock `send()` in `pxvc_server.cpp`.

### What's New in v0.2.51 (Published Release)
- **Unified Quantization Layout (`include/pxvc_quant_layout.hpp`):** Single `kSpursQuantFormats` descriptor table shared across `ggml-spursengine.dll`, `pxvc_server.exe`, and `pxvc_gguf.exe` with 128-byte aligned row strides and explicit `[quant]` path logging.
- **Native `Q5_K` & K-Quant `fused5` (`cmd = 5`):** Added native Cell SPE `Q5_K` (176 B / 256 weights) microcode, enabled native K-quant/IQ4 matrices inside `cmd = 5` cross-layer fusion with uniform layer qtype verification and native `wclsOff` registration, and fixed `Q4_0` nibble repacking and `IQ4_XS` 16-byte SPU vector alignment.
- **Hardware, Transport & HTTP Security Hardening:** Checked all PCIe DMA `dev.xfer` calls, added 32-bit XDR offset/allocation overflow guards, skipped `free_xdr` on wedged SPEs, rejected non-approved `Origin` headers on state-changing `POST` requests with HTTP `403`, added opt-in `--log-prompts` redaction, and verified all 6 native formats via `tests/test_quant_golden.cpp`.
### What's New in v0.2.6 (Published Release)
- **4-Wide SPU SIMD K-Quant Vectorization (`spu/llama_matmul_q4.c`):** Vectorized `dot_q4k_row`, `dot_q6k_row`, and `dot_q5k_row` using `spu_shuffle`, `spu_convtf`, and `spu_madd` with algebraic `d*sc*sum(q*x) - dm*m*sum(x)` reduction, cutting `ffn_down` (`w2`) time by **4.2x** (`2.84 ms` -> `0.67 ms/call`) and boosting standalone `SmolLM2-135M-Instruct-Q4_K_M` generation from `6.88 tok/s` to **14.71 tok/s**.
- **Calibrated Host + SPU Decode Profiler (`include/pxvc_prof.hpp`):** Added `steady_clock` host timers (`[f5prof]`) and 16.66 MHz SPU hardware decrementer per-phase cycle stamps (`cmd = 7` calibration) with automated bottleneck gating (`tests/test_prof.cpp`).

## Dual-GPU Speculative Decoding (`Vulkan0` + `SpursEngine0`)

When `ggml-vulkan.dll` and `ggml-spursengine.dll` are linked together in `ggml_llamacpp.dll`, `llama-server.exe` exposes both your discrete GPU (`Vulkan0`) and the Toshiba SpursEngine SE1000 (`SpursEngine0`) simultaneously. Offloading the entire draft model (30/30 layers of `SmolLM2-135M-Instruct`, 67.50 MB) into the PxVC1100's 94 MB XDR DRAM leaves 100% of the primary GPU's VRAM and compute shaders free for the target model.

### Verified Benchmark (`SmolLM2-1.7B-Instruct-Q4_K_M` Target + `SmolLM2-135M-Instruct` Draft)

| Configuration | Target Device | Draft Device | Generation Speed | Latency / Token | Draft Acceptance | Speedup |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **RX 480 Alone (Baseline)** | `Vulkan0` (Radeon RX 480) | None (`--spec-type none`) | **44.97 tok/s** | 22.24 ms | -- | 1.00x |
| **RX 480 + PxVC1100 (`v0.1.0` `Q4_K_M`)** | `Vulkan0` (Radeon RX 480) | `SpursEngine0` (4x Cell SPEs) | **31.69 tok/s** (32.26 tok/s peak) | 188.08 ms | **48.96%** (mean len 3.94) | **0.12x (draft-bound)** |
| **RX 480 + PxVC1100 (`v0.2.0` `Q4_0` Fused)** | `Vulkan0` (Radeon RX 480) | `SpursEngine0` (4x Cell SPEs) | **1.54 tok/s (n_max=6)** | **648.16 ms** | **50.80%** (mean len 4.00) | **0.03x (draft-bound)** |

### Draft Model Selection & 94 MB XDR DRAM Budget Rule

| Target Model (`Vulkan0`) | Draft Model (`SpursEngine0`) | Draft XDR Residency | Draft Acceptance | Baseline (`Vulkan0` Only) | Dual-GPU (`Vulkan0` + `SpursEngine0`) | Net Result |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SmolLM2-1.7B-Instruct (`Q4_K_M`)** | **SmolLM2-135M-Instruct (`Q4_0`)** | **100%** (30/30 layers, 67.50 MB) | **50.80%** (mean len 4.00) | 44.97 tok/s | **1.54 tok/s (n_max=6)** | **0.03x (draft-bound)** |
| **SmolLM2-1.7B-Instruct (`Q4_K_M`)** | **SmolLM2-360M-Instruct (`Q4_K_M`, `-ngld 10`)** | **Partial** (10/32 layers, ~85.00 MB) | **62.26% (mean len 3.36)** | 44.97 tok/s | **15.71 tok/s** | **0.35x (draft-bound)** |
| **Qwen2.5-Coder-7B-Instruct (`Q4_K_M`)** | **Qwen2.5-Coder-0.5B-Instruct (`Q4_K_M`)** | **Partial** (~16/24 layers, 142 MB > 94 MB) | **66.67%** (mean len 5.00) | 22.57 tok/s | 2.39 tok/s (-ngld 8) | [DO NOT USE] Spills > 94 MB XDR cap |

### `Q4_0` vs. `Q4_K_M` & Speculation-Length Sweep (`SmolLM2-1.7B` Target + `SmolLM2-135M` Draft)

| Draft Quant | `--spec-draft-n-max` | Generation Speed | Latency / Token | Draft Accepted / Gen | Acceptance Rate | Mean Accepted Len | Speedup vs. RX 480 (`44.97 tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q4_0`** (`v0.2.0` Fused SwiGLU + `RMS_NORM`) | **6** | **1.54 tok/s (n_max=6)** | **648.16 ms** | `96 / 189` | **50.80%** | 4.00 | **0.03x (draft-bound)** |
| **`Q4_0`** (`v0.1.0` baseline) | **6** | **33.74 tok/s** | **29.64 ms** | `94 / 193` | **48.70%** | 3.85 | **1.73x (+73.5%)** |
| **`Q4_0`** (`v0.2.0` Fused SwiGLU) | **2** | **32.49 tok/s** | **30.78 ms** | `74 / 105` | **70.48%** | 2.40 | **1.67x (+67.0%)** |
| **`Q4_K_M`** | **2** | **32.31 tok/s** | **30.95 ms** | `75 / 103` | **72.82%** | 2.44 | **1.66x (+66.1%)** |
| **`Q4_K_M`** | **6** | **31.93 tok/s** | **31.32 ms** | `94 / 192` | **48.96%** | 3.94 | **1.64x (+64.2%)** |
| **`Q4_K_M`** | **4** | **31.46 tok/s** | **31.79 ms** | `89 / 150` | **59.33%** | 3.34 | **1.62x (+61.7%)** |
| **`Q4_K_M`** | **8** | **19.55 tok/s** | **51.15 ms** | `97 / 239` | **40.59%** | 4.23 | **1.01x (+0.5%)** |

> **Tuning Note (`--spec-draft-n-max`):** Keep `--spec-draft-n-max` between `2` and `6` on AMD Polaris GPUs (`RX 480`). At `n_max = 8` (`N = 9` verification tokens), `ggml-vulkan` crosses its `M = 8` small-batch shader threshold into a heavier tiled GEMM path, adding ~90 ms per verification step.

### Dual-GPU CLI / Server Invocation

```powershell
llama-server.exe -m SmolLM2-1.7B-Instruct-Q4_K_M.gguf -md smollm2-135m-instruct-q4_0.gguf `
  --spec-type draft-simple --device Vulkan0 --device-draft SpursEngine0 `
  -ngl 99 -ngld 99 -nkvo --spec-draft-n-max 6 --no-spec-draft-backend-sampling
```
---

## Binaries & Build Commands

Compile with MSYS2 UCRT64 `g++` (`-O2 -march=native -fopenmp -std=c++20`) and the Cell SPU cross-compiler (`spu-gcc`):

```powershell
# 1. Cell SPU Q4_0 / Q8_0 / FP32 kernels (WSL Debian /opt/cell/toolchain)
wsl -d Debian bash -lc '/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 "$(wslpath -u "$PWD")/spu/llama_matmul_q4.c" -o "$(wslpath -u "$PWD")/spu/llama_matmul_q4.elf"'

# 2. Llama2 .bin CLI runner (supports --fused5 --host-wcls --q8)
g++ -O2 -march=native -fopenmp -std=c++20 -Iinclude src/pxvc_llama.cpp -o pxvc_llama.exe -lsetupapi

# 3. Universal GGUF v3 CLI runner (supports F32, F16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q6_K + hybrid layer split)
g++ -O2 -march=native -fopenmp -std=c++20 -Iinclude src/pxvc_gguf.cpp -o pxvc_gguf.exe -lsetupapi

# 4. Unified Ollama (/api/*) & OpenAI (/v1/*) HTTP server (default port 11434)
g++ -O2 -march=native -fopenmp -std=c++20 -Iinclude src/pxvc_server.cpp -o pxvc_server.exe -lsetupapi -lws2_32

# 5. Contiguous XDR DRAM capacity probe
g++ -O2 -std=c++20 -Iinclude src/pxvc_xdr_probe.cpp -o pxvc_xdr_probe.exe -lsetupapi

# 6. ggml-spursengine backend C/C++ API + memory budget & ubatch GEMM test (94 MB XDR budget, 1 MB transient staging)
g++ -O2 -march=native -std=c++20 -Iinclude src/ggml_spursengine.cpp src/test_ggml_spurs.cpp -o test_ggml_spurs.exe -lsetupapi
```

---

## Quick Start

```powershell
# TinyStories-15M at 88.83 tok/s
.\pxvc_llama.exe --fused5 --host-wcls -m .\models\stories15M.bin -i "Once upon a time" -n 64 -t 0.0

# TinyStories-110M at 22.88 tok/s
.\pxvc_llama.exe --fused5 --host-wcls -m .\models\stories110M.bin -i "Once upon a time" -n 64 -t 0.0

# SmolLM2-135M-Instruct (Q4_K_M GGUF, fused5 SIMD) at 14.71 tok/s
.\pxvc_gguf.exe --q4 -m .\models\SmolLM2-135M-Instruct-Q4_K_M.gguf -i "Once upon a time, in a quiet forest, a wise old owl" -n 96

# Serve over Ollama & OpenAI-compatible HTTP API on http://127.0.0.1:11434
.\pxvc_server.exe --q4 -m .\models\SmolLM2-135M-Instruct-Q4_K_M.gguf
```

---

## LM Studio Integration (`SpursEngine llama.cpp`)

The `llama.cpp-backend/ggml-spursengine/` plugin builds as a drop-in dynamic `GGML_BACKEND_API_VERSION 3` backend (`ggml-spursengine.dll` + custom `ggml_llamacpp.dll` registry bridge) for **LM Studio (`0.4.32+`)** on Windows x64:

```powershell
# Compile ggml-spursengine.dll + ggml_llamacpp.dll and register the SpursEngine runtime in LM Studio
powershell -ExecutionPolicy Bypass -File .\llama.cpp-backend\ggml-spursengine\install_lmstudio.ps1
```

* **Recommended LM Studio Settings:** Select **SpursEngine llama.cpp (Windows)** in **Developer -> Runtimes**, load `Q4_K_M` / `Q6_K` / `Q4_0` GGUF models, keep **Offload KV Cache to GPU Memory** and **Flash Attention** **OFF**, and cap **GPU Offload** so offloaded layers fit within the **94 MB XDR DRAM** budget (e.g., `10` layers for `SmolLM2-360M-Instruct-Q4_K_M`).
* **CLI `llama-server.exe` Flags (`2.90.0`):** Pass `-fit off -ngl 99 -nkvo -fa off` (and `$env:GGML_VK_DISABLE = "1"` when isolating `SpursEngine0` from `Vulkan0`) so `common_fit_params` does not skip the `94 MiB` XDR budget. See [docs/LMSTUDIO_TESTING_NOTES.md](docs/LMSTUDIO_TESTING_NOTES.md) for verified diagnostics and pitfalls.
* Full architectural walkthrough: [docs/lmstudio_takeover_protocol.html](docs/lmstudio_takeover_protocol.html).

## Acknowledgments & References
This project builds on open-source reverse engineering, compilers, and LLM runtimes across the Cell/B.E. and `ggml` ecosystems:
* **`spursengine-linux`:** Linux kernel driver and user-space reverse-engineering of the Toshiba SpursEngine SE1000 (`sp3` IOCTLs, MeP firmware loading/boot sequence, and XDR DRAM mapping), which served as the protocol blueprint for `include/pxvc_transport.hpp`.
* **IBM Cell Broadband Engine SDK (`spu-gcc` / `spu_intrinsics.h` / `spu_mfcio.h`):** SPU C/C++ cross-compiler toolchain, 128-bit SIMD intrinsics (`spu_madd`, `spu_shuffle`, `spu_convtf`), and MFC DMA channel primitives (`mfc_get`, `mfc_put`) used in `spu/llama_matmul_q4.c`.
* **`llama.cpp` & `ggml` (`ggml-org/llama.cpp`):** GGUF file container specification, `Q4_0` / `Q4_K` / `Q6_K` block quantization formats, and the `GGML_BACKEND_API_VERSION 3` plugin interface (`llama.cpp-backend/ggml-spursengine/`).
* **`llama2.c` (`karpathy/llama2.c`):** Clean reference Llama-2 forward-pass architecture and `.bin` checkpoint layout used for the standalone `pxvc_llama.exe` engine.
* **Upstream Models:**
  * `roneneldan/TinyStories` (`TinyStories-15M` and `TinyStories-110M`)
  * `HuggingFaceTB/SmolLM-135M` and `HuggingFaceTB/SmolLM2-135M-Instruct` / `SmolLM2-360M-Instruct`

## Verified Resilience & Fallback Behavior

| Test Case | Trigger / Condition | Expected Behavior | Verified Result |
| :--- | :--- | :--- | :---: |
| **XDR Allocation Overflow (`> 94 MB`)** | `SmolLM2-360M-Instruct` (`~235 MB`) with `--device SpursEngine0 -ngl 99` | `ggml_backend_spurs_alloc_buffer` rejects overflow cleanly; remaining layers spill to CPU | **Pass** (`ExitCode = 0`, `2 + 2 = 4`) |
| **Accelerator Unavailable** | `SPURS_ELF_PATH` set to missing firmware with `-ngl 99` | `spurs_reg_dev_count()` returns `0` with zero crash; `llama-server.exe` runs on CPU | **Pass** (`2 + 2 is 4.`) |
| **Hybrid SPU + CPU Fallback** | `SmolLM2-360M-Instruct` with `--device SpursEngine0 -ngl 10` | Top 10 layers run on `SpursEngine0`; remaining 22 layers + KV execute on host CPU | **Pass** (`ExitCode = 0`, `2 + 2 = 4`) |

## Release v0.2.71 Package & Prerequisites

> **Model Weights Not Included:** GGUF model files are **not** bundled in the release archive. Download a compatible model (such as `SmolLM2-135M-Instruct-Q4_0.gguf` or `SmolLM2-360M-Instruct-Q4_K_M.gguf`) from Hugging Face and pass it explicitly via `-m`.

### Hardware & Software Prerequisites (Not Bundled)
- **Hardware & Driver:** 64-bit Windows 10/11 PC with a **Leadtek WinFast PxVC1100** (Toshiba SpursEngine SE1000) PCIe card and working SpursEngine kernel driver.
- **Standalone Server (`pxvc_server.exe`):** Self-contained static x64 binary; resolves `spu\llama_matmul_q4.elf` automatically relative to the executable (or via `--elf <path>` / `SPURS_ELF_PATH`) and binds strictly to loopback (`http://127.0.0.1:11434`, configurable with `-p <port>`).
- **LM Studio Runtime (`install_release.ps1`):** Requires **LM Studio 0.4.32+** with the matching **Vulkan llama.cpp (Windows) v2.90.0** runtime already installed as the base template. Run via `powershell -ExecutionPolicy Bypass -File .\install_release.ps1`.
- **Building from Source (`install_lmstudio.ps1`):** Requires MSYS2 UCRT64 `g++` (on `PATH` or via `MSYS2_ROOT`), a matching `llama.cpp` source checkout (`-LlamaCppRoot` or `LLAMA_CPP_ROOT`), and the IBM Cell `spu-gcc` toolchain (under WSL, configurable via `WSL_DISTRO` / `SPU_TOOLCHAIN_BIN`) if recompiling `.elf` kernels. SP3 firmware defaults to `SPURS_FW_PATH`, executable-relative `firmware\spurs_engine.img`, or `%SystemDrive%\SpursEngine\libexec\leadtek\spurs_engine.img`.
