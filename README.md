README.md

pxvc1100-win32

Open-source Windows x64 userspace runtime and LLM inference engine for the Leadtek WinFast PxVC1100 PCIe accelerator (Toshiba SpursEngine SE1000 — 4× Cell Synergistic Processing Elements @ 1.5 GHz + 128 MB XDR DRAM).
This project bypasses legacy 2008 video-transcoding SDKs to communicate directly with the signed PxVC1100.sys WDF kernel driver via dynamic PnP SetupAPI device discovery, boot the onboard Toshiba MeP SP3 control runtime, manage 128-byte aligned XDR DRAM DMA transfers, and execute arbitrary Cell SPU SIMD binaries across all 4 SPEs concurrently on modern Windows 10/11 x64—including a native GGUF v2/v3 loader (pxvc_gguf.exe) and a unified Ollama + OpenAI REST HTTP server (pxvc_server.exe).

Hardware & Architecture Overview

• Accelerator: Leadtek WinFast PxVC1100 (PCI\VEN_102F&DEV_01BA&SUBSYS_6688107D&REV_01)
• Processor: Toshiba SpursEngine SE1000
	• 4× Cell SPEs @ 1.5 GHz (256 KB Local Store per SPE, 128-bit SIMD, big-endian)
	• 128 MB XDR DRAM (~12.8 GB/s onboard bandwidth) shared across host DMA and all 4 SPEs
	• Toshiba MeP Control Core running SP3 runtime (v1.00.00.04 / command protocol 1.5.2.1)
• Driver Interface: Signed Leadtek/Toshiba x64 WDF driver (PxVC1100.sys, discovered dynamically via GUID_DEVINTERFACE_PXVC1100 {5c637fdc-8f9a-4e7a-9c1e-cb272fc1d2a0})


LLM Inference Benchmarks (4× Cell SPEs @ 1.5 GHz)

Transformer weights stay permanently resident inside the PxVC1100's onboard 128 MB XDR DRAM (~12.8 GB/s), eliminating PCIe 1.1 x1 weight streaming during token generation. Models can be loaded either from llama2.c .bin checkpoints (quantized on load to Q8_0 or Q4_0) or directly from GGUF v2/v3 files (Nejtron-1-50M-Instruct, SmolLM-135M, etc.) with Grouped-Query Attention (GQA) and hybrid XDR/host classifier placement:

Model	Format	Parameters	Precision / Mode	XDR DRAM Used	Dispatches	Throughput
stories15M
	.bin	15M	Q4_0 (--fused4)	12.59 MB	832	55.21 tok/s (1141.2 ms, 63 tok)
stories15M
	.bin	15M	Q4_0 (--q4)	12.59 MB	1,216	43.60 tok/s (1445.0 ms, 63 tok)
stories15M
	.bin	15M	Q8_0 (--q8)	19.10 MB	1,600	37.46 tok/s (1681.9 ms, 63 tok)
stories15M
	.bin	15M	FP32	57.94 MB	1,600	33.91 tok/s (1858.1 ms, 63 tok)
stories42M
	.bin	42M	Q4_0 (--fused4)	29.28 MB	1,088	31.32 tok/s (2011.7 ms, 63 tok)
stories42M
	.bin	42M	Q8_0 (--q8)	49.47 MB	2,112	25.31 tok/s (2489.6 ms, 63 tok)
stories110M
	.bin	110M	Q4_0 (--fused4)	68.88 MB	1,600	15.85 tok/s (3975.0 ms, 63 tok)
stories110M
	.bin	110M	Q4_0 (--q4)	68.88 MB	2,368	13.97 tok/s (4510.6 ms, 63 tok)
Nejtron-1-50M
	.gguf	51.9M (14L)	Q8_0 (8-bit)	61.00 MB (wcls=SPE)	—	10.92 tok/s (8696.1 ms, 95 tok)
SmolLM-135M
	.gguf	135M (30L, GQA 9/3)	Q4_0 (4-bit)	67.50 MB (wcls=Host)	—	4.12 tok/s (15306.7 ms, 63 tok)

LLM Inference Benchmarks (4× Cell SPEs @ 1.5 GHz)Export to Sheets

Key Optimizations


• SPU-Side Multi-Op Attention + FFN Fusion (cmd = 4, --fused4): Executes Wo -> Residual + RMSNorm -> W1/W3 + fast_silu -> W2 + Final Residual across all 4 SPEs in a single PCIe round-trip using stall-guarded onboard XDR barriers (scratch_ea + 24576), cutting DeviceIoControl dispatches down to 2 per layer (1,600 calls for 63 tokens on stories110M -> 15.79 tok/s; 832 calls on stories15M -> 54.94 tok/s).
• SPU-Side Fused FFN Batching (cmd = 3, --q4): Executes [w1, w3] -> fast_silu -> w2 in a single PCIe round-trip with double-buffered w_row MFC DMA prefetches (14.14 tok/s on stories110M, 43.90 tok/s on stories15M).
• Per-Phase Hardware Telemetry ([profile]): Built-in microsecond-resolution breakdown of submit, wait+poll (with poll counts), retrieve, and host overhead.
• Persistent 4-SPE Worker Pool: Launches 4 SP3 threads once at startup, polling 128-byte XDR control/status slots without per-layer thread creation overhead.
• Hardware Fixed-Point SIMD Unpacking: Uses Cell SPU spu_convtf(..., 24) (Q8_0) and spu_convtf(..., 28) (Q4_0) to convert signed quantized weights directly to vec_float4 in hardware.
• Single-XFER Job Submission: Packs input vectors immediately before the 4 ctrl descriptors in a single DeviceIoControl(IOCTL_SPURS_XFER) call, eliminating PCIe round-trips and write-ordering races.

Repository Structure

text
pxvc1100-win32/
├── include/
│   └── pxvc_transport.hpp      # Dynamic SetupAPI discovery, DeviceIoControl transport & XDR allocator
├── spu/
│   ├── hello_spe.c             # Single-SPE MFC DMA + spu_add verification kernel
│   ├── multi_spe.c             # 4-SPE concurrent SIMD benchmark kernel
│   ├── llama_matmul.c          # Persistent 4-SPE FP32 SIMD matmul worker
│   ├── llama_matmul_q8.c       # Persistent 4-SPE Q8_0 (8-bit) SIMD matmul worker
│   └── llama_matmul_q4.c       # Persistent 4-SPE Q4_0 worker + fused FFN (cmd=3) & Attn+FFN (cmd=4)
├── src/
│   ├── pxvc_run_spe.cpp        # Host runner for hello_spe.elf
│   ├── pxvc_multi_spe.cpp      # Host runner for 4-SPE parallel benchmark
│   ├── pxvc_test_matmul.cpp    # Layer-0 768x288 matmul numerical verification against CPU
│   ├── pxvc_llama.cpp          # CLI Llama2 .bin inference engine (FP32 / --q8 / --q4 / --fused4 + [profile])
│   ├── pxvc_gguf.cpp           # Native GGUF v2/v3 model loader & 4-SPE inference runner
│   └── pxvc_server.cpp         # Unified .gguf/.bin Ollama (/api/*) & OpenAI (/v1/*) HTTP server
└── models/                     # Place .gguf or .bin checkpoints & tokenizer.bin here
Use code with caution.

Building & Running


Prerequisites

1. Hardware & Driver: Leadtek WinFast PxVC1100 installed with the signed x64 PxVC1100.sys driver and firmware at C:\SpursEngine\libexec\leadtek\spurs_engine.img.
2. Host Compiler: MSYS2 UCRT64 g++ (C:\msys64\ucrt64\bin\g++.exe).
3. Cell SPU Toolchain: IBM Cell SDK 3.1 spu-gcc (e.g., via WSL2 Debian at /opt/cell/toolchain/bin/spu-gcc).

1. Compile SPU Kernels (WSL2)

bash
/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 spu/hello_spe.c -o spu/hello_spe.elf
/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 spu/multi_spe.c -o spu/multi_spe.elf
/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 spu/llama_matmul.c -o spu/llama_matmul.elf
/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 spu/llama_matmul_q8.c -o spu/llama_matmul_q8.elf
/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 spu/llama_matmul_q4.c -o spu/llama_matmul_q4.elf
Use code with caution.

2. Native GGUF Model Inference (pxvc_gguf.exe)

pxvc_gguf.exe reads GGUF v2/v3 metadata, embedded BPE/SentencePiece vocabularies, special chat tokens (<|user|>, <|assistant|>, <|end|>), and pre-quantized Q4_0 / Q8_0 / F16 / F32 tensors directly without conversion:
powershell
# Build native GGUF runner
C:\msys64\ucrt64\bin\g++.exe -O2 -std=c++20 -Iinclude src\pxvc_gguf.cpp -o pxvc_gguf.exe -lsetupapi

# Run Nejtron-1-50M-Instruct-GGUF (61.00 MB -> 10.97 tok/s)
.\pxvc_gguf.exe --q8 -m models\nejtron50M.gguf -i "<|user|>Tell me a short story about owls.<|end|><|assistant|>" -n 96

# Run SmolLM-135M-Instruct-Q4_0.gguf (67.50 MB across 30 layers -> 4.14 tok/s)
.\pxvc_gguf.exe --q4 -m models\SmolLM-135M-Q4_0.gguf -i "Once upon a time" -n 64
Use code with caution.

3. CLI .bin Inference with Per-Phase Timing (pxvc_llama.exe)

powershell
# Build Llama2 4-SPE CLI binary
C:\msys64\ucrt64\bin\g++.exe -O2 -std=c++20 -Iinclude src\pxvc_llama.cpp -o pxvc_llama.exe -lsetupapi

# Run stories15M in Q4_0 with fused Attention+FFN (cmd=4 -> 54.94 tok/s)
.\pxvc_llama.exe --fused4 -m models\stories15M.bin -i "Once upon a time" -n 64 -t 0.0

# Run stories42M in 8-bit Q8_0 (49.47 MB -> 25.21 tok/s)
.\pxvc_llama.exe --q8 -m models\stories42M.bin -i "Once upon a time" -n 64 -t 0.0

# Run stories110M in Q4_0 with fused Attention+FFN (cmd=4 -> 15.79 tok/s)
.\pxvc_llama.exe --fused4 -m models\stories110M.bin -i "Once upon a time" -n 64 -t 0.0
Use code with caution.

CLI Options (pxvc_llama.exe)

• -m <path>: Path to llama2.c .bin checkpoint (default: models\stories15M.bin)
• -z <path>: Path to tokenizer.bin (default: models\tokenizer.bin)
• -i "<text>": Input prompt string
• -n <int>: Number of tokens to generate (default: 64)
• -t <float>: Sampling temperature (0.0 = greedy deterministic argmax)
• -s <int>: RNG seed when temperature > 0
• --q8: Quantize weights on load to 8-bit Q8_0 (llama_matmul_q8.elf)
• --q4: Quantize weights on load to 4-bit Q4_0 with SPU-side fused FFN (cmd = 3)
• --fused4: Quantize weights on load to 4-bit Q4_0 with full SPU-side Attention-Output + RMSNorm + FFN fusion (cmd = 4)

Unified Ollama + OpenAI Local Server (pxvc_server.exe)

pxvc_server.exe loads either .gguf or .bin models into XDR DRAM and exposes both native Ollama REST endpoints (/api/tags, /api/version, /api/show, /api/generate, /api/chat) and OpenAI-compatible endpoints (/v1/models, /v1/completions, /v1/chat/completions) on http://127.0.0.1:11434. Press Ctrl+C to gracefully shut down all 4 SP3 threads and release XDR DRAM before launching another binary.

1. Build & Start the Server (PowerShell)

powershell
# Build unified server binary (links SetupAPI + WinSock2)
C:\msys64\ucrt64\bin\g++.exe -O2 -std=c++20 -Iinclude src\pxvc_server.cpp -o pxvc_server.exe -lsetupapi -lws2_32

# Start server on default Ollama port 11434 with a .gguf or .bin model
.\pxvc_server.exe --q8 -m models\nejtron50M.gguf -p 11434
# Or with SmolLM-135M / stories110M:
# .\pxvc_server.exe --q4 -m models\SmolLM-135M-Q4_0.gguf -p 11434
# .\pxvc_server.exe --q4 -m models\stories110M.bin -p 11434
Use code with caution.

2. Query via Native Ollama API (http://127.0.0.1:11434/api/*)

• List loaded models (GET /api/tags):bash
Use code with caution.
curl -s 127.0.0
* **Text completion (`POST /api/generate`):**
```bash
curl -s http://127.0.0.1:11434/api/generate \
  -d '{"model":"nejtron50M.gguf","prompt":"Once upon a time","stream":false}'
• Chat completion (POST /api/chat):bash
curl -s http://127.0.0 \
  -d '{"model":"nejtron50M.gguf","messages":[{"role":"user","content":"Tell me a short story about owls."}],"stream":false}'
Use code with caution.

3. Connect Open WebUI, Continue, or OpenAI Python SDK

• Open WebUI (Ollama mode): Open WebUI connects automatically to http://127.0.0.1:11434 out of the box and discovers your loaded .gguf or .bin model via /api/tags.
• Open WebUI / Zoo Code / Continue (OpenAI mode): Add http://127.0.0 with any placeholder key (e.g., spursengine).
• Python openai SDK:python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0", api_key="spursengine")
resp = client.chat.completions.create(
    model="nejtron50M.gguf",
    messages=[{"role": "user", "content": "Tell me a short story about owls."}],
    max_tokens=96,
    temperature=0.0,
)
print(resp.choices[0].message.content)
Use code with caution.

Hardware Power Management & Cold-Boot Notes

1. Unloading pxvc_server.exe Cleanly (Ctrl+C):
	• Because the Toshiba MeP SP3 runtime manages a single global 128 MB XDR DRAM pool across all open sessions (~72–78 MB usable), press Ctrl+C in the pxvc_server.exe console to cleanly shut down the 4 SP3 threads and free XDR DRAM before starting pxvc_llama.exe or pxvc_gguf.exe (avoid Stop-Process -Force while an SP3 session is active).
2. Cold-Boot Warm-Restart Tip:
	• On a cold power-on from AC/wall power, the 2008 Toshiba PCIe-to-MeP bridge and XDR DRAM PLL finish initializing slightly after modern UEFI BIOS PCIe enumeration, so the card may not appear on the first cold boot.
	• Performing one warm Windows Restart (without cutting power) keeps standby rails alive and enumerates VEN_102F&DEV_01BA reliably. Disabling Fast Boot and adding a 1–2 second POST delay in UEFI BIOS can also help on cold boots.
3. Preventing KMDF D3 Idle Drop (CM_PROB_PHANTOM):
	• The PCIe bridge reports PCI S0 wakeup supported = false. By default, PxVC1100.sys enters D3 after 120 seconds of inactivity (d3_delay=120000 ms), from which it cannot wake without a reboot.
	• Disable KMDF S0 idle power-down on the PxVC1100 device instance (Administrator PowerShell) and reboot once:powershell
$dev = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like "*VEN_102F&DEV_01BA*" }
$wdfPath = "HKLM:\SYSTEM\CurrentControlSet\Enum\$($dev.InstanceId)\Device Parameters\WDF"
New-Item -Path $wdfPath -Force | Out-Null
New-ItemProperty -Path $wdfPath -Name "IdleInWorkingState" -PropertyType DWord -Value 0 -Force
Use code with caution.
	• Keep Windows Sleep and PCI Express -> Link State Power Management disabled during active sessions.

Acknowledgments

• spursengine-linux by René Rebe — SP3 protocol reverse-engineering, XDR memory mapping flags, and firmware boot insights.
• llama2.c by Andrej Karpathy — Clean transformer reference architecture and TinyStories checkpoints.
• ggml / llama.cpp by Georgi Gerganov — GGUF v2/v3 specification and Q4_0/Q8_0 block quantization formats.