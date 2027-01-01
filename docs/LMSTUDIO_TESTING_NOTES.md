## 11. Testing `llama-server` and LM Studio on Windows: pitfalls

Tested against LM Studio runtime `llama.cpp-win-x86_64-spursengine-gpu-avx2-2.90.0` (`SmolLM2-135M-Instruct-Q4_K_M.gguf`). Ten mistakes cost time when testing the `SpursEngine0` backend from PowerShell. Each has a cause and a pattern that avoids it.

1. **Stale processes hold the device or the DLL.**
   * **Symptom:** `install_lmstudio.ps1` cannot overwrite `ggml-spursengine.dll`, or a new `llama-server.exe` exits at once or meets an old server on port `18080`.
   * **Cause:** `pxvc_server`, `pxvc_tray`, or a child worker spawned by `llama-server.exe` still holds the PxVC1100 handle or the DLL.
   * **Fix:** Stop gracefully first, then by name: `Stop-Process -Name pxvc_server,llama-server,pxvc_tray -Force -ErrorAction SilentlyContinue`. Note that a force-kill skips `ggml_backend_spurs_free()`, so SPE threads and XDR allocations are not torn down cleanly and shutdown profile output is lost (see 4).

2. **The server may pick `Vulkan0` (or CPU) instead of `SpursEngine0`.**
   * **Symptom:** `-ngl 99` runs at 190 to 670 tok/s with no `[ggml-spurs]` graph dispatches.
   * **Cause:** With `Vulkan0` and `SpursEngine0` both present, `Vulkan0` wins unless excluded; in runtime `2.90.0`, `--device SpursEngine0` still fell back to CPU/Vulkan (`189–251 tok/s`).
   * **Fix:** Set `$env:GGML_VK_DISABLE = "1"` (or isolate `ggml-vulkan.dll` in the test runtime directory) alongside `-fit off -ngl 99` (see 8), clear `Env:\GGML_VK_DISABLE` afterward, and confirm the startup log shows `[ggml-spurs] Initialized 4-SPE backend`, a ~1.0 s weight-upload load time, and decode in the `SpursEngine0` band (`~21–25 tok/s` target against the `14.71 tok/s` standalone / `21.97 tok/s` baseline reference points on SmolLM2-135M).

3. **Poll `/health`, do not sleep a fixed time.**
   * **Symptom:** A request right after `Start-Sleep -Seconds 3` returns `HTTP 503: Loading model`.
   * **Cause:** Uploading quantized weights (`68 MiB` for SmolLM2-135M `Q4_K_M`, up to the `94 MiB` budget) over PCIe takes ~3–4 seconds.
   * **Fix:** Use a bounded loop on `/health` until `status` is `"ok"`, leaving early if `$srv.HasExited`:
     ```powershell
     \$base = "http" + "://127.0.0.1" + ":18080"
     for (w = 0; w -lt 40 -and -not srv.HasExited; w++) {
         Start-Sleep -Milliseconds 500
         try { if ((Invoke-RestMethod "\$base/health").status -eq "ok") { break } } catch {}
     }
     ```

4. **Redirected output is buffered, and force-killing loses the counters.**
   * **Symptom:** `-RedirectStandardOutput` files are empty after `Stop-Process -Force`.
   * **Cause:** The C runtime fully buffers redirected `stdout` until exit, and a force-kill never flushes it. `[ggml-spurs prof]` is printed only inside `ggml_backend_spurs_free()`, so a killed server never shows it (`setvbuf(stdout, ...)` inside `ggml-spursengine.dll` only affects the DLL's own CRT instance).
   * **Fix:** Run with `-NoNewWindow` so unbuffered `stderr` prints to the console, or write diagnostics via `fopen`/`fflush`/`fclose` using forward-slash paths. Better: add an environment variable (for example `PXVC_SPURS_PROF_EVERY=N`) that prints counters periodically or after each request.

5. **`.NET` file APIs ignore `Set-Location`.**
   * **Symptom:** `[IO.File]::WriteAllText("_test.cpp", ...)` writes to the user's home folder, and `g++` reports that the file does not exist.
   * **Cause:** `.NET` resolves relative paths against `[Environment]::CurrentDirectory`, which `Set-Location` does not change.
   * **Fix:** Wrap paths in `Join-Path (Get-Location).Path "file"`, or set `[Environment]::CurrentDirectory = (Get-Location).Path` once.

6. **Log the real op sequence before writing a graph matcher.**
   * **Symptom:** A multi-node matcher never fires although every op appears supported.
   * **Cause:** The `llama.cpp` scheduler splits the graph wherever `supports_op` returns `false`, and the nodes a split contains (and their order) depend on the runtime version (`2.90.0`) and on whether it is a warm-up or a decode pass.
   * **Fix:** Log `cgraph->n_nodes` and `ggml_op_name(node->op)` for each split on `SpursEngine0` first, then write the matcher against what actually appears. Also verify whether weights such as `ffn_norm` sit in a Spurs buffer (their `data` pointer is then XDR-backed rather than host memory, which must be validated alongside `xdrNorm` / `normEaCache` across multi-turn LM Studio sessions before enabling `fused5`) and whether matched intermediate nodes are read outside the match.
7. **`llama-server.exe` detaches DLL `stdout`/`stderr` handles in its inference worker.**
   * **Symptom:** `std::printf` and `std::fprintf(stderr, ...)` inside `ggml-spursengine.dll` appear during `--list-devices` (`[ggml-spurs] Initialized ...`), yet produce zero console or redirected lines once the HTTP server worker handles requests.
   * **Cause:** `llama-server.exe` (`2.90.0`) rebinds its own logger/console handles in the server worker, leaving the DLL's separate UCRT `stdout`/`stderr` file descriptors detached (`fileno == -1`).
   * **Fix:** For live diagnostics inside `ggml-spursengine.dll`, write directly via Win32 `CreateFileA(..., FILE_APPEND_DATA, ...)` + `WriteFile` + `CloseHandle` (or `OutputDebugStringA`) instead of `printf`/`fprintf(stderr)`, and delete the trace file after reading.
8. **`common_fit_params` skips `94 MiB` `SpursEngine0` unless `-fit off` is passed.**
   * **Symptom:** `llama-server.exe` logs `W common_fit_params: failed to fit params to free device memory` and offloads 0 weight layers (or only tiny activation ops like `RMS_NORM`), running at CPU speed (`~175–205 tok/s`) with a fast ~0.25 s load time instead of the ~1.0 s XDR weight upload.
   * **Cause:** In `llama.cpp` `2.90.0`, `--fit` defaults to `on` with `--fit-target` = `1024 MiB` per device. Because `SpursEngine0` reports `94 MiB` total XDR budget (`94 MiB < 1024 MiB`), auto-fit leaves `0 MiB` usable unless disabled. Also note that in `2.90.0`, `-dev SpursEngine0` alone did not offload weight buffers, whereas `$env:GGML_VK_DISABLE = "1"` with `-fit off -ngl 99` offloaded all 30 layers to `SpursEngine0` (`~21–22 tok/s` decode).
   * **Fix:** Pass `-fit off -ngl 99` alongside `$env:GGML_VK_DISABLE = "1"` (or isolated `ggml-vulkan.dll`) when benchmarking `SpursEngine0` in `llama-server.exe`. Confirm model load takes ~1.0 s (plus `[ggml-spurs] alloc` lines); a ~0.25 s load means weights stayed on CPU. *Unverified alternative:* setting `--fit-target` below `94` MiB (e.g., `--fit-target 16`) instead of `-fit off`.
9. **A failed `g++` link removes the output DLL and breaks downstream `ggml_llamacpp.dll` silently.**
   * **Symptom:** `llama-server.exe` pops up a Windows `STATUS_DLL_NOT_FOUND` dialog claiming `ggml-spursengine.dll` was not found, even after `ggml-spursengine.dll` later compiles cleanly.
   * **Cause:** In the two-DLL backend layout (`ggml_llamacpp.dll` linking directly against `ggml-spursengine.dll`), a failed `g++ -o ...` command deletes its target DLL on error. If `ggml_llamacpp.dll` is built while `ggml-spursengine.dll` is missing (or not re-linked after `ggml-spursengine.dll` is restored), `ggml_llamacpp.dll` either fails to emit (`ld.exe: cannot find ...\ggml-spursengine.dll`) or points to a broken/missing import table.
   * **Fix:** Always check `$LASTEXITCODE -ne 0` immediately after every `g++` invocation, verify both `ggml-spursengine.dll` and `ggml_llamacpp.dll` exist in the runtime directory (`Get-ChildItem "$lmDir\ggml*.dll"`), and rebuild `ggml_llamacpp.dll` whenever `ggml-spursengine.dll` is recreated.
10. **Cell SPEs are big-endian while x86/x86-64 hosts are little-endian—do not byte-swap twice.**
   * **Symptom:** Model outputs degenerate tokens (e.g., repeated `6666...` or `f2be` corruption) or produces garbage logits despite valid weight uploads and zero PCIe errors.
   * **Cause:** Cell Broadband Engine SPEs operate in big-endian byte order while Windows x86/x86-64 hosts are little-endian. Byte-swapping 32-bit words or FP16 scales in both the host upload path (e.g., `pack_q4_0_from_f32` / `set_tensor_*`) and the SPU kernel (or across two intermediate conversion layers) cancels out the swap and leaves data in the wrong endianness.
   * **Fix:** Keep a single, explicit endianness boundary: store XDR resident tensors in the exact word/byte layout expected by the target SPU kernel (`spu/llama_matmul_q4.c`), document per-format endianness in `include/pxvc_quant_layout.hpp`, and verify every new or requantized path with `tests/test_quant_golden.cpp` and `tests/test_requant_q4.cpp` before benchmarking.

## Decode Cost Model & Prioritized Optimization Roadmap (`SpursEngine0`)

$$T_{\text{token}} \approx T_{\text{dispatch}} + T_{\text{weight\_compute}} + T_{\text{attention}} + T_{\text{wcls}} + T_{\text{host}}$$

For dense attention at position $p$, work scales roughly as $2 \cdot n_{\text{layers}} \cdot n_{\text{heads}} \cdot (p + 1) \cdot d_{\text{head}}$ multiply-accumulates (with GQA, KV-read bandwidth tracks $n_{\text{kv\_heads}}$). Weight projections stay large and fixed per token, so always profile **both short and long contexts** to see which term actually dominates.

1. **Profile transport, polling, and `fused5` hit rate first.**
   * Measure `fused5` upload/poll/download overhead, SPE phase splits, `perop_calls` vs. `fused5_calls`, and host attention/`wcls` share before touching SPU kernels.
   * If polling or dispatch dominates, tune backoff/polling or fix `normEaCache` / tensor-setter gaps rather than rewriting math.
2. **Coalesce existing PCIe/IOCTL dispatches before adding new fusion.**
   * Keep Q/K/V and gate/up batching on their existing paths, verify `fused5` matches 7-node decode subgraphs without `xdrNorm` / buffer-pointer mismatches, and keep prompt prefill on a separate multi-row path rather than forcing single-token decode assumptions onto it.
3. **Treat quantization and `fast_silu` as explicit quality/latency gates.**
   * Quantized weights and SPU `fast_silu` shift numerical behavior; pair any `tok/s` check with **relative $L_2$ error, top-1 agreement, and log-prob parity** against CPU before swapping `exp`, `sqrt`, or `softmax` approximations.
4. **Gate host `wcls` work on measured share.**
   * Keep output rows contiguous and avoid OpenMP overhead on small $M$ (where decode is memory-bandwidth bound); only invest in batched GEMM/packing if prefill or `wcls` shows up as a real bottleneck.
5. **Benchmark KV cache layout with exact outputs.**
   * Compare token-major vs. head-major layouts at matching short and long contexts (write locality vs. read stride) only after confirming attention is not dwarfed by dispatch or weight streaming.
6. **Defer RoPE and online softmax prototypes until active and profiled.**
   * Online softmax $(m, \ell, a)$ is mathematically equivalent up to rounding, but sequential accumulation can lose to SIMD passes; likewise, precomputing $\omega_i = \theta^{-2i/d_{\text{head}}}$ and per-position $(c_i, s_i)$ only pays off once `GGML_OP_ROPE` is re-enabled on `SpursEngine0` and proven hot.

## Draft-model feasibility (Steps 1–2), SmolLM2-135M Q4_K_M

| Config | tok/s | ms/tok | Note |
|---|---|---|---|
| Standalone CLI, v0.2.6 (fused5, vector K-quants) | 14.71 | 68 | best case |
| LM Studio `-dev SpursEngine0`, per-op | 3.66 | 273 | 30 tensors resident |
| LM Studio `-dev SpursEngine0`, fused | 4.39 | 228 | 30 tensors resident |
| Same, 210/210 tensors, `PXVC_SPURS_NO_FUSED5=1` (pre-f2be fix) | 3.50 | 286 | INVALID output (`f2be` LE bug) |
| Same, fused (pre-f2be fix) | 4.04 | 247 | INVALID output (`f2be` LE bug) |
| Pure `Q4_0` (`SmolLM2-135M-Instruct-Q4_0`), fused5, 210/210 | 4.22 | 236.76 | valid output; 250 graph splits/tok |
| `SmolLM2-135M-Instruct-Q4_K_M`, `PXVC_SPURS_REQUANT=0` | 16.94 | 59.05 | valid output; Q5_0/Q8_0 on CPU |
| CPU only (`-ngl 0`) | 308.81 | 3.24 | AVX2 host reference |
| `GGML_VK_DISABLE=1`, no `-dev` | ~21.7–22 | | Q5_0/Q8_0 on CPU |

| Vulkan0 (RX 480) `SmolLM2-1.7B-Instruct-Q4_K_M` solo (`-c 2048 -n 128`) | 41.21 | 24.08 | v0.2.67 Gate 2 target baseline (`temp=0`) |
| SpursEngine0 `SmolLM2-135M-Instruct-Q4_0` solo (`-c 2048 -n 128`, `F5_LAYER`) | 5.35 | 185.55 | v0.2.67 Gate 1/2 draft baseline (`c = 7.71`) |

Break-even: $\text{speedup} \approx E / (1 + k \cdot c)$, $E = (1 - \alpha^{k+1}) / (1 - \alpha)$,
$c = \text{draft ms/tok} \div \text{target ms/tok}$. Need $c < \sim 0.3$.
With measured Vulkan0 target (`22.69 ms/tok`), $c \approx 3.0$ (CLI draft `68 ms`) and $c \approx 10.44$ (LM Studio draft `236.76 ms`) — slowdown at any $\alpha$ until `ggml` graph-split overhead (`250` splits/tok) is reduced.

Gate: first-divergence position plus target logprob margin, not "100% identical" (batched verify changes FP order).

## LM Studio Handover & 5-Stage Plan Status (v0.2.66)

### 5-Stage Execution Plan Status

| Stage | Scope | Status | Verified Result |
|---|---|---|---|
| **Stage 1** | XDR weight residency & worker-safe `CreateFileA` diagnostics | **DONE** | `210/210` tensors resident in `SpursEngine_XDR` (`67.50 MB` on `Q4_0`); `PXVC_SPURS_DIAG_LOG` + `PXVC_SPURS_PROF_EVERY` active |
| **Stage 2** | Stabilized inner test loop & host/XDR buffer separation | **DONE** | Host-backed `9.00 MB` compute scratch (`alloc_buffer`), XDR weight buffer (`alloc_buffer_n`), `PXVC_SPURS_REQUANT=0` accuracy fallback |
| **Stage 3** | Single-dispatch `cmd = 5` (`F5_RAWFFN`) & parity/hit-rate check | **DONE** | `100%` hit rate (`1412 / 1412` FFN blocks across 30 layers), `swiglu = 0`, `Greedy exact match: True` |
| **Stage 4** | Steps 1–2 feasibility gate, `PXVC_SPURS_EXTRA_OPS` (`ADD`/`RMS_NORM`/`MUL` + `K/V` batching), & `-c 512` vs. `-c 2048` scaling | **DONE** | Graph splits cut **2×** (`120` → `60`/tok), `perop` cut **2×** (`120` → `60`/tok via `RESHAPE`-skipping `K+V` batching), 100% `fused5` & `K/V` hit rate at both `-c 512` (`4.40 tok/s`, `220.2 ms/tok`) and `-c 2048` (`4.37 tok/s`, `221.5 ms/tok`, `+1.3 ms` attention delta) |
| **Stage 5** | Speculative decoding gate & draft quality (`Vulkan0` 1.7B + `SpursEngine0` 135M) | **RULED OUT (GATE 2)** | Target `41.21 tok/s` (`24.08 ms/tok`), draft `5.35 tok/s` (`185.55 ms/tok`) -> $c = 7.71 > 1.0$ (infeasible at current draft speed; break-even needs `41 tok/s` at $\alpha = 1$, `138 tok/s` at $c < 0.3$). 10-prompt `--spec-draft-n-max 4` draft quality: $\alpha = 43.71\%$ (`278/636`, $E = 2.75$). Note: 135M runs faster on host CPU (`175–205+ tok/s`), so the card's value is VRAM/CPU offload rather than speed |
| **Stage 6** | Full-layer `F5_LAYER` fusion (`wo` + residuals + `RMSNorm` + SwiGLU), `cmd == 6` / `step == 1` prefill stride fix, & asymmetric `d = mx / -8.0f` `Q4_0` quantizer | **DONE** | `test_layer_fused` `rel_l2 = 1.39e-05`; 4-token `Q4_K` prefill `token[3]` `max_err = 0.00e+00`; `SmolLM-135M-Q4_0` matches CPU top-1/logprobs (`5.34 tok/s`); `SmolLM2-135M-Instruct-Q4_K_M` 210/210 tensors coherent (`5.01 tok/s` fused vs. `3.62 tok/s` un-fused, `+38.4%`, exact fused-vs-unfused logprob `-0.9779`) |

### Key Technical Handover Notes for Next Session

1. **Root Cause of `236.76 ms/tok` in `llama-server.exe` (`2.90.0`):** `[prof]` counters proved `llama-server.exe` invokes `spurs_backend_graph_compute` **250 times per decode token** (`~8.3` graph splits/layer × 30 layers) because `GET_ROWS`, `RMS_NORM`, `MUL`, `ROPE`, `ADD`, `SET_ROWS`, and `PERMUTE` are rejected in `spurs_dev_supports_op`. Re-enabling `RMS_NORM`, `MUL`, `ROPE`, and `ADD` on `SpursEngine0` and coalescing `Q/K/V` + `RMS_NORM+FFN` is the primary lever to match standalone `pxvc_gguf.exe` (`14.71–22.88 tok/s`).
2. **All K-Quant, `Q8_0`, and `Q4_0` Row Strides Are 128-Byte Aligned:** `pxvc::SpursQuantFormat::row_stride(cols)` aligns every row to 128 bytes (`+ 127u) & ~127u`). Both `spurs_buft_get_alloc_size()` and `spurs_buf_set_tensor()` must preserve this exact 128-byte stride.
3. **`cmd = 2` Is SPE Shutdown:** Never dispatch `cmd = 2` for matrix math; `Q8_0` (`qtype = 6`) runs through the unified `kQuantSpecs` dispatcher (`cmd = 20u` matmul, `cmd = 21u` SwiGLU, `cmd = 5u` `fused5`).

## Release v0.2.68 Handover: Multi-Model Gate 4 & Seqlock Tray HUD

* **Multi-Model Gate 4 (`tests/gate4_multimodel_ab.ps1` + 5-Launch MAD Latency Baseline):** Expanded Gate 4 to 8 hardware configurations covering `SmolLM2-135M` (`Q4_0` / `Q4_K_M`, `eo=0/1`, `requant=0/1`), `SmolLM2-360M-Instruct` (`-ngl 10` hybrid split, verifying native `Q8_0` `qtype = 6` `perop = 1620` with `tok0_lp_delta = 0.0049` and `5/5` exact prompts), and `Qwen2.5-Coder-0.5B-Instruct` (`-ngl 8` hybrid split with non-zero QKV biases and `4864`-col FFN, `perop = 7551`, `fused5 = 0`, `layer5 = 0`), gated against a 5-launch MAD latency baseline (`tests/baselines/gate4_latency.csv`).
* **96-Byte Seqlock Telemetry & Double-Buffered Tray HUD (`src/pxvc_tray.cpp` + `tests/test_tray_smoke.ps1`):** Extended `pxvc::SpursTelemetry` (`Local\PxvcSpursTelemetryV1`) with atomic `seq` seqlock (`InterlockedIncrement64`), `fused5Hits`, and `layer5Hits`; upgraded `pxvc_tray.exe` with double-buffered DPI-aware GDI rendering, embedded `resources/icons/pxvc_tray.ico` with live status badge, async off-UI-thread card probing (`WM_PROBE_DONE`), `WM_SETCURSOR`/`IDC_ARROW` handling, and automated `delta=0` GDI leak verification (`tests/test_tray_smoke.ps1`).

### Cross-Op 3-Way Q+K+V Batch Coalescing (include/pxvc_qkv_batch.hpp)
- Coalesces Q, K, and V MUL_MAT projections sharing src1 across intervening VIEW/RESHAPE, bias ADD, and ROPE nodes via a completion bitmap (PXVC_SPURS_NO_QKV_BATCH=1 opt-out), verified by 	ests/test_qkv_batch.cpp (7 graph-order & dependency tests) and 3-launch Qwen2.5-Coder-0.5B-Instruct (-ngl 8) A/B (atch: 24 -> 1240, perop: 4975 -> 2543 (-2432 = -2 * 1216 dispatches), bit-identical top-1 logprob -2.163915, 11.83 -> 12.14 tok/s).
