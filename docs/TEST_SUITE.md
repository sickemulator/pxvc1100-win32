# ggml-spursengine Test Suite

**Status: active (Gates 1–4 implemented and verified on PxVC1100 hardware).** Run via `powershell -ExecutionPolicy Bypass -File .\tests\run_all.ps1`. Any gate that is not executed (e.g., `-SkipHardware` or missing PxVC1100 device) is reported as **NOT RUN**, never as passed.

Applies to the Leadtek WinFast PxVC1100 (Toshiba SpursEngine SE1000) backend: `ggml-spursengine.dll`, `src/ggml_spursengine.cpp`, `include/pxvc_quant_layout.hpp`, and `spu/llama_matmul_q4.c`.

## 1. Principles
1. **Lanes do not substitute for each other.** Host unit test, SPU-intrinsics shim, card dispatch, and model run each prove different things.
2. **Three result states only:** `PASS`, `FAIL`, `NOT RUN` (with a reason).
3. **Independent references.** Expected values must not come from the code under test or an author's twin when a vendored ggml reference exists.
4. **Every status is checked.** Check every allocation, upload, dispatch return value, and all 4 SPE status words; initialize outputs to sentinels.
5. **Units are binary.** MiB, KiB (XDR weight budget = 94 MiB).

## 2. Gate matrix

| Gate | Test / lane | Card needed | What it proves | Status |
|---|---|---|---|---|
| 1 | `test_prof` (host unit) | No | Decrementer delta/wrap/reload, KV byte math, 4-SPE stamp aggregation, `F5Prof::decide` | Implemented (PASS) |
| 1 | `test_requant_q4` (host unit) | No | Q4_0 scale byte order; quantizer error bound vs vendored ggml reference | Implemented (PASS) |
| 1 | `test_quant_layout_guards` (host unit) | No | Format lookup, 128B alignment, `TensorKey`, `resolve_xdr_ea` span/overflow guards | Implemented (PASS) |
| 1 | `test_format_metadata` (host unit, fake `Device`) | No | Packed-format descriptor invalidated before upload; retry/failure paths | Implemented (PASS) |
| 2 | `test_q4k_vec` (SPU intrinsics shim) | No | Q4_K vector math vs vendored ggml `get_scale_min_k4` / `dequantize_row_q4_K` | Implemented (PASS) |
| 3 | `test_quant_golden` (hardware) | Yes | All formats: repack, upload, dispatch, prefill addressing `{1,3,4,5,9}`, bounds | Implemented (PASS) |
| 3 | `test_f5_parity` (hardware) | Yes | Fused FFN (op 5) and full layer (`F5_LAYER`) vs independent CPU reference | Implemented (PASS) |
| 4 | Model A/B, SmolLM2-135M (live runner) | Yes | Backend selection, graph shape, fusion hits, logit parity, ubatch invariance | Implemented (PASS) |

Gate 1 also runs `test_f5_skipwo` (`f5_mode_ok` / `F5_RAWFFN` checks); `test_layer_fused` and `test_extra_ops` are retired and deleted (section 10).

## 3. Gate 1: host unit tests (no card)
- **3.1 `test_prof`:** Keep as is. No device initialisation.
- **3.2 `test_requant_q4`:** Deterministic edge blocks (all-zero, negative-only, positive-only, mixed sign) + seeded blocks. Assert the 4 big-endian scale bytes directly; use `__builtin_bswap32` / explicit shifts in the header. Adopt ggml's `d = max / -8` convention (`<= |d|/2` error on all elements except opposite-sign extreme `<= |d|`). Vendor ggml's reference Q4_0 quantizer (`fp16` `d` + `repack_quant_row` byte-equal to `pack_q4_0_from_f32`), cross-check exact blocks, and assert little-endian scale fails.
- **3.3 `test_quant_layout_guards`:** Extract `TensorKey` and `resolve_xdr_ea` into a shared internal header (no test-only exported ABI). Verify `find_spurs_quant` alignment/type acceptance & tail rejection, 128B `row_stride` invariant, `TensorKey` map lookup equality, and `resolve_xdr_ea` span + 32-bit overflow guards.
- **3.4 `test_format_metadata` (fake `Device`):** Fake `xfer` boundary so no card is needed. `set_tensor_q4` must invalidate `{bufId, offset}` **before** attempting upload; test replacement, failed upload + retry, and post-failure dispatch not seeing stale metadata.

## 4. Gate 2: SPU math shim lane (`test_q4k_vec`)
- Shares all 7 SPU quant kernel headers (`spu/q4_vec.h`, `spu/iq4nl_vec.h`, `spu/q4k_vec.h`, `spu/q6k_vec.h`, `spu/iq4xs_vec.h`, `spu/q5k_vec.h`, `spu/q8_vec.h`) directly with `spu/llama_matmul_q4.c` against vendored ggml decoders (`<= 1e-7` shim bound; `<= 5e-4` Gate 3 hardware bound). Replace author scalar reference with vendored ggml `get_scale_min_k4` / `dequantize_row_q4_K`. Test each scale/min extraction branch, nibble order, zero/signed scales, unaligned length rejection, and seeded random blocks.

## 5. Gate 3: hardware kernel and fusion parity
- **5.1 `test_quant_golden`:** Check every alloc/upload/dispatch return; fix negative-alignment parentheses (`||`/`&&`); use sentinel outputs and independent reference decoder; run mixed-format prefill batches (`Q4_0` + `Q4_K`) for `n_tokens` in `{1, 3, 4, 5, 9}` verifying per-token equality with single-token runs.
- **5.2 `test_f5_parity`:** Compare fused FFN (`op 5`) vs explicit fallback (`PXVC_SPURS_NO_FUSED5=1`, fresh process) vs independent CPU reference for `(576, 1536)` and `(2048, 2048)`; compare full layer (`F5_LAYER = 1u`) vs CPU reference including mixed formats (`Q4_0` + `Q4_K`/`Q6_K`). Check all 4 SPE status words (`status + 8 == 0`) and invalid `xdrJob`/`yStrideBytes` guards. Provisional rel-L2 tolerances: `Q4_0 <= 5e-5` (measured `1.39e-5`), `Q4_K/Q6_K <= 5e-4` (measured `1.98e-4`).
- **5.3 Card safety rules:** At most ~20 dispatches/case; restart process on fault; never `pnputil /restart-device` on `VEN_102F&DEV_01BA`; never modify `spurs_engine.img`; stop `pxvc_server.exe` first; keep device handle open across test.

## 6. Gate 4: SmolLM2-135M end-to-end A/B
- Load `ggml-spursengine.dll` and `ggml-cpu.dll` from pinned LM Studio runtime (`2.90.0` + llama.cpp build hash), launching with `GGML_VK_DISABLE=1 --device SpursEngine0 -fit off -ngl 99`.
- Capture graph nodes/shapes for passes #1-#3 (warm-up, prefill, decode) and assert `[prof]` / `[prof final]` fusion counters (`layer5`, `fused5`, `batch`).
- Compare logits (tolerance, top-1, first divergence, reference logit margin), ubatch invariance (`-ub 1 -b 1` vs default), prompt lengths `{1, 2, 5, 7, 33}`, and post-warmup latency median/spread.

## 7. Provenance and result format
- Record commit SHA + dirty state, test binary & SPU ELF SHA256, compiler/flags, PxVC1100 rev/driver/FW/OS, runtime & backend DLL versions + llama.cpp hash, model hash, prompt/seed, env vars, per-case `PASS|FAIL|NOT RUN`, all 4 SPE `status_words`, parity metrics, and latency samples in JSON records alongside raw logs.

## 8. Runner and orchestration (`tests/run_all.ps1`)
- Runs Gates 1–4 in order, prints one line per gate (`PASS`, `FAIL`, or `NOT RUN <reason>`), writes JSON records, and exits nonzero on any `FAIL` (`NOT RUN` is distinct from `PASS`).

## 9. Execution order and failure triage
1. Gate 1 -> Gate 2 before involving the card.
2. On card: `test_quant_golden` -> `test_f5_parity` (triage fused mismatches via 3-way fused vs fallback vs CPU).
3. Gate 4 only after Gate 3 passes. Unavailable card gates report `NOT RUN <reason>`.

## 10. Retired or non-gating tests
- `test_q4k_vec_2.cpp`: duplicate of `test_q4k_vec.cpp` (deleted).
- `test_f5_skipwo.cpp`: host-only mode-plan check of `f5_plan.h` (non-gating helper test).
- `test_extra_ops.cpp`: tests `PXVC_SPURS_EXTRA_OPS` host elementwise ops, not SPU execution (retire from gates).
- `test_layer_fused.cpp`: compared against backend fused FFN on one shape; superseded by `test_f5_parity`.

## 11. Regression catalogue

| Defect | Caught by |
|---|---|
| Scale written little-endian by `f2be` (`Q5_0`/`Q8_0` requant gave `"6666..."`) | `test_requant_q4` byte assertion |
| Quantizer clipped larger-magnitude positive extreme (`d = amax/8`) | `test_requant_q4` ggml golden comparison |
| Single-token ops read `x` from wrong offset when `n_tokens > 1` (`Q4_K_M` gibberish) | `test_quant_golden` batch-vs-single; Gate 4 ubatch invariance |
| Stale packed-format metadata after failed or replaced upload | `test_format_metadata` |
| K-quant row stride mismatch between allocation and upload | `test_quant_layout_guards` |
| SPE fault read from SPE 0 only | `test_f5_parity` (all 4 status words) |


### Gate 4 Operational Notes
* **Microbatch invariance (`-b 2 -ub 2`):** Because `llama-server.exe` runs an internal 2-token startup probe (`n = 2`) that rejects `-ub 1`, the invariance check passes `--no-warmup -np 1 -b 2 -ub 2`. This verifies 2-token microbatch tiling against default 4-token tiling rather than isolating a single-token (`n_ubatch = 1`) path.
* **Latency baseline reset (`tests/baselines/gate4_latency.csv`):** `-RecordBaseline` strictly appends rows to `tests/baselines/gate4_latency.csv`. To discard a bad or thermally throttled recording session, delete those rows manually from the CSV.
* **Process cleanup (`finally`):** Both `run_all.ps1` and `gate4_multimodel_ab.ps1`'s `finally` block call `Stop-Process -Name llama-server -Force`, terminating all running `llama-server` instances on the machine (including any LM Studio-managed server).

### Tray & Telemetry HUD Smoke Test (	ests/test_tray_smoke.ps1)
- Verifies Local\PxvcSpursTelemetryV1 (96-byte seqlock layout with used5Hits and layer5Hits), asymmetric per-SPE load bars (spe=[20,50,80,100]), >500 ms staleness transition (resh=stale while preserving xdrUsedBytes), zero GDI handle drift (delta=0), and optional single-burst real-card verification (-UseRealGolden).


### Tray & Telemetry HUD Smoke Test (	ests/test_tray_smoke.ps1)
- Verifies Local\PxvcSpursTelemetryV1 (96-byte seqlock layout with used5Hits and layer5Hits), asymmetric per-SPE load bars (spe=[20,50,80,100]), >500 ms staleness transition (resh=stale while preserving xdrUsedBytes), zero GDI handle drift (delta=0), and single-burst real-card verification (-UseRealGolden).

## 12. Open items
1. Tighten `Q4_0` (`0.08`) and `Q4_K_M REQUANT=1` (`1.80`) Gate 4 parity thresholds across multi-day live runs (`q4_k_m_req0_eo1 <= 0.05`, `q4_0_360m_ngl10 <= 0.006`, `q4_k_m_360m_req0_ngl10 <= 0.012` already tightened to ~2.5x observed).
2. Verify `test_format_metadata` partial multi-chunk `Q6_K` failure invalidation and `test_quant_golden` `cols > 2048` / `n_tokens in {0, 33}` negative guards on every backend layout change.
3. **(Done)** Gate 4 latency gate: takes 1 warm-up (8 tokens, discarded) plus the median of 7 decodes of 32 tokens, and compares that with a baseline of 5 or more recorded launches in `tests/baselines/gate4_latency.csv`, keyed by case and ELF hash (`case|elf8`). `FAIL` below `base * (1 - k)`, with `k = max(7%, 3 * 1.4826 * MAD / median)`. `WARN` at half of `k` (`1 - k/2`). `NOT RUN` until 5 samples exist. Record with `run_all.ps1 -RecordBaseline`. (Consider tightening the 7% floor to 3% after multi-day thermal-state recording.)
4. **(Done)** Shared all 7 SPU quant kernel headers (`spu/q4_vec.h`, `spu/iq4nl_vec.h`, `spu/q4k_vec.h`, `spu/q6k_vec.h`, `spu/iq4xs_vec.h`, `spu/q5k_vec.h`, `spu/q8_vec.h`) directly with Gate 2 (`<= 1e-7` shim bound; `<= 5e-4` Gate 3 hardware bound).
5. Run the `.github/workflows/gates-1-2.yml` Windows UCRT64 CI workflow on a branch and verify `gate-results` artifact upload (`build/gate_results.json`).
6. Keep `build/` in `.gitignore` so `run_all.ps1` provenance records report `"dirty": false` on clean commits.
7. **(Done)** `SmolLM2-360M-Instruct` hybrid cases (`-ngl 10`): `Q4_0` with `-ngl 10` runs per-op only (`perop = 4860`, `fused5 = 0`, `first_div = 16`, `tok0_lp_delta = 0.0021`, `5/5` exact prompts), and `Q4_K_M` with `PXVC_SPURS_REQUANT=0` runs the native `Q8_0` (`qtype = 6`) subset (`perop = 1620`, `fused5 = 0`, `tok0_lp_delta = 0.0049`, `5/5` exact prompts — hardware evidence that `qtype = 6` works natively in the ELF). `ffn_down` has 2560 columns (`> 2048`), so `fused5 = 0` is by design.
