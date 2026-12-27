# pxvc1100-win32 LLM Inference on the 2008 Leadtek WinFast PxVC1100 (Toshiba SpursEngine SE1000)

> **Hardware Video Codec Documentation:** See the [SE1000 Hardware H.264 / MPEG-2 Codec Takeover Protocol](docs/codec_takeover_protocol.html) for verified MeP firmware opcodes (`0x38``0x4F`), XDR `I420` framebuffer layout, and 1+3 SPE streaming pipeline notes.

Native C++20 / Cell SPE SIMD LLM inference engine, GGUF runner, and Ollama/OpenAI-compatible HTTP server running on the **2008 Leadtek WinFast PxVC1100** PCIe x1 coprocessor (**Toshiba SpursEngine SE1000**, 4ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¯ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¿ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â½ Cell Broadband Engine SPEs @ 1.5 GHz + 128 MB XDR DRAM @ 12.8 GB/s) on modern 64-bit Windows 10/11.

---

## Verified Benchmark Results (4 Cell SPEs @ 1.5 GHz)

| Model | Format & Precision | XDR DRAM Used | Placement | Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **SmolLM2-135M-Instruct** (0.2.0-wip OpenMP + Fused SwiGLU) | GGUF Q4_0 (-ngl 99 -nkvo) | **67.50 MB** | 30/30 layers + SwiGLU on SPE, KV on Host | **348.61 tok/s** (1,469.52 tok/s prefill) |
| **SmolLM2-135M-Instruct** (0.2.0-wip OpenMP + Fused SwiGLU) | GGUF Q4_K_M (-ngl 99 -nkvo) | **67.50 MB** | 30/30 layers + SwiGLU on SPE, KV on Host | **303.17 tok/s** (1,068.39 tok/s prefill) |

| **SmolLM2-360M-Instruct** (`v0.2.0` OpenMP + Fused SwiGLU) | GGUF `Q4_K_M` (`-ngl 10 -nkvo`) | **~85.00 MB** | Top 10 layers + SwiGLU on SPE, 22 + KV on Host | **119.48 tok/s** (`507.68 tok/s` prefill) |
| **TinyStories-15M** (`stories15M.bin`) | `Q4_0` (`--fused5 --host-wcls`) | **4.78 MB** | 6/6 layers on SPE, `wcls` on Host OpenMP | **88.83 tok/s** (`63 tok in 709.2 ms`) |
| **TinyStories-110M** (`stories110M.bin`) | `Q4_0` (`--fused5 --host-wcls`) | **53.25 MB** | 12/12 layers on SPE, `wcls` on Host OpenMP | **22.88 tok/s** (`63 tok in 2753.0 ms`) |
| **Nejtron-1-50M-Instruct** (`nejtron50M.gguf`) | GGUF `Q8_0` (`--q8`) | **61.00 MB** | 14/14 layers + `wcls` on SPE | **11.58 tok/s** (`95 tok in 8205.8 ms`) |
| **SmolLM2-360M-Instruct** (`v0.2.0` OpenMP + Fused SwiGLU) | GGUF `Q4_K_M` (`-ngl 10 -nkvo`) | **~85.00 MB** | Top 10 layers + SwiGLU on SPE, 22 + KV on Host | **119.48 tok/s** (`507.68 tok/s` prefill) |
| **SmolLM2-135M-Instruct** (`Q8_0.gguf`, `-ot "ffn_.*=CPU"`) | GGUF `Q8_0` (`--q8`) | **33.75 MB** | 120 `attn_*` on SPE, 90 `ffn_*` + `wcls` on Host | **8.39 tok/s** (`95 tok in 11326.2 ms`) |
| **SmolLM2-135M-Instruct** (`Q8_0.gguf`, 96MB Cap) | GGUF `Q8_0` (`--q8`) | **95.91 MB** | 22/30 layers on SPE, 8/30 + `wcls` on Host | **6.45 tok/s** (`95 tok in 14725.4 ms`) |
| **SmolLM2-135M-Instruct** (`Q8_0.gguf`, 70MB Cap) | GGUF `Q8_0` (`--q8`) | **69.75 MB** | 16/30 layers on SPE, 14/30 + `wcls` on Host | **8.28 tok/s** (`95 tok in 11470.1 ms`) |
| **SmolLM2-135M-Instruct** (`Q4_K_M.gguf`) | GGUF `Q4_K` / `Q6_K` (`--q4`) | **67.50 MB** | 30/30 layers on SPE, `wcls` on Host OpenMP | **5.60 tok/s** (`95 tok in 16957.0 ms`) |
| **SmolLM-135M** (`SmolLM-135M-Q4_0.gguf`) | GGUF `Q4_0` (`--q4`) | **67.50 MB** | 30/30 layers on SPE, `wcls` on Host OpenMP | **4.81 tok/s** (`63 tok in 13102.9 ms`) |

---

## Key Hardware & Architecture Findings

* **Exact Usable XDR DRAM Ceiling (`98.50 MB`):** Probed via `pxvc_xdr_probe.exe` (`dev.alloc_xdr` stepping up to failure). The Toshiba MeP SP3 runtime (`spurs_engine.img`) reserves `29.50 MB` of the 128 MB XDR pool, leaving **98.50 MB (`103,284,736` bytes)** of contiguous XDR DRAM (`ea = 0x10000000`) for weights and buffers (`96 MB` safe weight cap configured in `pxvc_gguf.cpp` and `pxvc_server.cpp`).
* **Coalesced `[w1[r], w3[r]]` Row-Pair DMA & Fused 4-Step FFN (`cmd = 4`):** Executes `Wo` projection, residual add, `RMSNorm`, single-DMA coalesced `[w1[r], w3[r]]` `W1/W3 + SwiGLU`, and `W2` down-projection in a single 4-SPE dispatch (`1.00ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¯ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¿ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â½1.01` status polls/call on `stories15M`).
* **Native `Q4_K` & `Q6_K` K-Quant Unpacking + Hybrid SPE/Host Layer Splitting (`include/pxvc_kquants.hpp`):** Automatically unpacks `GGML_TYPE_Q4_K` (`144 B / 256 weights`) and `GGML_TYPE_Q6_K` (`210 B / 256 weights`) tensors on load, keeps up to `96 MB` of transformer layers resident in XDR DRAM (`spuLayers`), and offloads large vocabulary classifiers (`vocab > 16,384`) or overflow layers (`0.5BÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¯ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¿ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â½1B` models) to host OpenMP SIMD.
* **PCIe Slot & Power Management Stability:**
  * Installing the PxVC1100 in a **CPU-direct PCIe x1 slot** (rather than behind a chipset PCH PCIe switch) eliminates PCIe 1.1 clock-gating dropouts.
  * Disable **ErP Ready**, **Energy Star Ready**, and **CEC Ready** in BIOS, set Windows **PCI Express -> Link State Power Management** to **Off**, and set `IdleInWorkingState = 0` (`DWORD`) under the device's `Device Parameters\WDF` registry key.
  * Never run `pnputil /restart-device` on `VEN_102F&DEV_01BA` (the 2008 bridge reports `PCI S0 wakeup supported = false`); use a warm Windows restart (`Restart-Computer`) if a reset is ever required.

---

## Binaries & Build Commands

Compile with MSYS2 UCRT64 `g++` (`-O2 -march=native -fopenmp -std=c++20`) and the Cell SPU cross-compiler (`spu-gcc`):

```powershell
# 1. Cell SPU Q4_0 / Q8_0 / FP32 kernels (WSL Debian /opt/cell/toolchain)
wsl -d Debian /opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 /mnt/c/SpursEngine/Projects/pxvc1100-win32/spu/llama_matmul_q4.c -o /mnt/c/SpursEngine/Projects/pxvc1100-win32/spu/llama_matmul_q4.elf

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
.\pxvc_llama.exe --fused5 --host-wcls -m .\(\models\stories15M.\)bin -i "Once upon a time" -n 64 -t 0.0

# TinyStories-110M at 22.88 tok/s
.\pxvc_llama.exe --fused5 --host-wcls -m .\(\models\stories110M.\)bin -i "Once upon a time" -n 64 -t 0.0

# SmolLM2-135M-Instruct (Q4_K_M GGUF) at 4.83 tok/s
.\pxvc_gguf.exe --q4 -m .\(\models\SmolLM2-135M-\)Instruct-Q4_K_M.gguf -i "Once upon a time, in a quiet forest, a wise old owl" -n 96

# Serve over Ollama & OpenAI-compatible HTTP API on http://127.0.0.1:11434
.\pxvc_server.exe --q4 -m .\(\models\SmolLM2-135M-\)Instruct-Q4_K_M.gguf
```

---

## LM Studio Integration (`SpursEngine llama.cpp`)

The `llama.cpp-backend/ggml-spursengine/` plugin builds as a drop-in dynamic `GGML_BACKEND_API_VERSION 3` backend (`ggml-spursengine.dll` + custom `ggml_llamacpp.dll` registry bridge) for **LM Studio (`0.4.32+`)** on Windows x64:

```powershell
# Compile ggml-spursengine.dll + ggml_llamacpp.dll and register the SpursEngine runtime in LM Studio
powershell -ExecutionPolicy Bypass -File .\llama.cpp-backend\ggml-spursengine\install_lmstudio.ps1
```

* **Recommended LM Studio Settings:** Select **SpursEngine llama.cpp (Windows)** in **Developer -> Runtimes**, load `Q4_K_M` / `Q6_K` / `Q4_0` GGUF models, keep **Offload KV Cache to GPU Memory** and **Flash Attention** **OFF**, and cap **GPU Offload** so offloaded layers fit within the **94 MB XDR DRAM** budget (e.g., `10` layers for `SmolLM2-360M-Instruct-Q4_K_M`).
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

## Dual-GPU Speculative Decoding (Vulkan0 + SpursEngine0)

When `ggml-vulkan.dll` and `ggml-spursengine.dll` are linked together in `ggml_llamacpp.dll`, `llama-server.exe` exposes both your discrete GPU (`Vulkan0`) and the Toshiba SpursEngine SE1000 (`SpursEngine0`) simultaneously. Offloading the entire draft model (30/30 layers of `SmolLM2-135M-Instruct-Q4_K_M`, 67.50 MB) into the PxVC1100's 94 MB XDR DRAM leaves 100% of the primary GPU's VRAM and compute shaders free for the target model.

### Verified Benchmark (SmolLM2-1.7B-Instruct-Q4_K_M Target + SmolLM2-135M-Instruct-Q4_K_M Draft)

| Configuration | Target Device | Draft Device | Generation Speed | Latency / Token | Draft Acceptance | Speedup |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **RX 480 Alone (Baseline)** | `Vulkan0` (Radeon RX 480) | None (`--spec-type none`) | **19.45 tok/s** | 51.41 ms | ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â | 1.00ÃƒÆ’Ã¢â‚¬â€ |
| **RX 480 + PxVC1100 (Dual-GPU)** | `Vulkan0` (Radeon RX 480) | `SpursEngine0` (4ÃƒÆ’Ã¢â‚¬â€ Cell SPEs) | **31.69 tok/s** (32.26 tok/s peak) | 31.56 ms | **48.96%** (mean len 3.94) | **1.63ÃƒÆ’Ã¢â‚¬â€ (+62.9%)** |

### CLI / Server Invocation

```powershell
llama-server.exe -m SmolLM2-1.7B-Instruct-Q4_K_M.gguf -md smollm2-135m-instruct-q4_k_m.gguf `
  --spec-type draft-simple --device Vulkan0 --device-draft SpursEngine0 `
  -ngl 99 -ngld 99 -nkvo --spec-draft-n-max 6 --no-spec-draft-backend-sampling
```

## Roadmap (To Be Done)

### 0.5.0 Ã¢â‚¬â€ Universal GGUF Quantization Compatibility
- [ ] **Add Q2_K & Q3_K_M host-side transcode support** in ggml_backend_spurs_set_tensor_kquant so smaller draft quantizations fit 100% inside the PxVC1100's 94 MB XDR DRAM.
- [ ] **Universal GGUF Quant Compatibility** via ggml_get_type_traits(type)->to_float row-dequantization fallback at model load time, automatically repacking any GGUF quantization (Q2_K, Q3_K_*, Q5_*, Q8_0, IQ2_*, IQ3_*, IQ4_*) into the Cell SPE's native 4-bit block layout (llama_matmul_q4.elf) with zero SPU firmware changes.

### Draft Model Selection & 94 MB XDR DRAM Budget Rule

Speculative decoding yields a net speedup only when the draft coprocessor generates $ candidate tokens faster than the primary GPU verifies them ({\text{draft}} \ll T_{\text{target}}$). Testing two draft architectures on SpursEngine0 alongside the Radeon RX 480 (Vulkan0) illustrates how XDR DRAM residency and vocabulary size govern net throughput:

| Target Model (Vulkan0) | Draft Model (SpursEngine0) | Draft XDR Residency | Draft Acceptance | Baseline (Vulkan0 Only) | Dual-GPU (Vulkan0 + SpursEngine0) | Net Result |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SmolLM2-1.7B-Instruct (Q4_K_M)** | **SmolLM2-135M-Instruct (Q4_K_M)** | **100%** (30/30 layers, 67.5 MB) | **48.96%** (mean len 3.94) | 19.45 tok/s | **31.69 tok/s** | **1.63Ã— (+62.9%)** |
| **Qwen2.5-Coder-7B-Instruct (Q4_K_M)** | **Qwen2.5-Coder-0.5B-Instruct (Q4_K_M)** | **Partial** (~16/24 layers, 142 MB > 94 MB) | **66.67%** (mean len 5.00) | 21.16 tok/s | 13.40 tok/s | CPU-bound (output.weight) |

**Why SmolLM2-135M accelerates the RX 480 by +62.9% while Qwen2.5-Coder-0.5B slows it down:**
1. **100% XDR DRAM Residency (â‰¤ 94 MB Weight Budget):** SmolLM2-135M-Q4_K_M fits all 30 transformer layers (67.50 MB) inside the PxVC1100's 94 MB XDR DRAM, drafting at ~249 tok/s (~4 ms/token). Qwen2.5-Coder-0.5B-Q4_K_M requires ~142 MB for its 24 transformer layers, spilling the remaining layers back to the host CPU over PCIe.
2. **151,936-Token Vocabulary (output.weight LM Head):** Qwen2.5 uses a 151,936-token vocabulary (3Ã— larger than SmolLM2's 49,152 tokens). Because spurs_dev_supports_op currently caps matrix row counts at ows <= 16,384, the 151,936 Ã— 896 LM head projection runs on the host CPU for every single draft token (~48 ms/token total draft cost), outweighing the 66.67% acceptance savings on the RX 480.
3. **Rule of Thumb:** Pair SpursEngine0 with **100Mâ€“250M parameter draft models (â‰¤ 94 MB Q4 footprint and â‰¤ 65k vocabulary)** for maximum dual-GPU speedup, while lifting the ows <= 16,384 SPU DMA tiling limit is targeted for 0.2.0.

### Q4_0 vs. Q4_K_M & Speculation-Length Sweep (SmolLM2-1.7B Target + SmolLM2-135M Draft)

Because ggml-spursengine transcodes both Q4_0 and Q4_K_M tensors into the Cell SPE's native 4-bit block layout (67.50 MB in XDR DRAM) at load time, **Q4_0 matches Q4_K_M acceptance within ~0.3–2.3% while loading faster and reaching 33.74 tok/s (+73.5% over the RX 480 alone)**:

| Draft Quant | --spec-draft-n-max | Generation Speed | Latency / Token | Draft Accepted / Gen | Acceptance Rate | Mean Accepted Len | Speedup vs. RX 480 (19.45 tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q4_0** (0.2.0 Fused SwiGLU + RMS_NORM) | **6** | **34.29 tok/s** | **29.16 ms** | 96 / 189 | **50.80%** | 4.00 | **1.76× (+76.3%)** |
| **Q4_K_M** | **2** | **32.31 tok/s** | **30.95 ms** | 75 / 103 | **72.82%** | 2.44 | **1.66× (+66.1%)** |
| **Q4_K_M** | **6** | **31.93 tok/s** | **31.32 ms** | 94 / 192 | **48.96%** | 3.94 | **1.64× (+64.2%)** |
| **Q4_K_M** | **4** | **31.46 tok/s** | **31.79 ms** | 89 / 150 | **59.33%** | 3.34 | **1.62× (+61.7%)** |
| **Q4_0** | **2** | **31.05 tok/s** | **32.20 ms** | 74 / 105 | **70.48%** | 2.40 | **1.60× (+59.6%)** |
| **Q4_K_M** | **8** | **19.55 tok/s** | **51.15 ms** | 97 / 239 | **40.59%** | 4.23 | **1.01× (+0.5%)** |

#### Identified Performance Bottlenecks (0.2.0 Targets)
1. **Keep --spec-draft-n-max between 2 and 6 (Avoid >= 8 on Vulkan Polaris):** At 
_max = 8 (N = 9 verification tokens), ggml-vulkan crosses its M = 8 small-batch shader threshold into a heavier tiled GEMM path on RX 480, adding ~90 ms per verification step.
2. **Synchronous Host <-> SPU Round-Trips (120 waits/token):** Even with Q/K/V and Gate/Up matrix coalescing (ggml_backend_spurs_mul_mat_batch), each of the 30 layers performs 4 synchronous PCIe DMA + mailbox round-trips because RMS_NORM, ROPE, SOFTMAX, and SILU run on the host CPU between MUL_MAT calls. Fusing RMS_NORM + SiLU + RoPE inside the Cell SPE microcode is the #1 0.2.0 throughput lever.
3. **Host-Side LM Head (ows <= 16,384 SPU Cap):** Lifting the 16,384-row SPU DMA descriptor limit via chunked row tiling will offload output.weight (49k–152k vocabulary rows) from the host CPU onto the 4 Cell SPEs.