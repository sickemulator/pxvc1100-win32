

pxvc1100-win32



Open-source Windows x64 userspace runtime and LLM inference engine for the Leadtek WinFast PxVC1100 PCIe accelerator (Toshiba SpursEngine SE1000 — 4× Cell Synergistic Processing Elements @ 1.5 GHz + 128 MB XDR DRAM).

This project bypasses legacy 2008 video-transcoding SDKs to communicate directly with the signed PxVC1100.sys WDF kernel driver via dynamic PnP SetupAPI device discovery, boot the onboard Toshiba MeP SP3 control runtime, manage 128-byte aligned XDR DRAM DMA transfers, and execute arbitrary Cell SPU SIMD binaries across all 4 SPEs concurrently on modern Windows 10/11 x64—including a native GGUF v2/v3 loader (pxvc\_gguf.exe) and an OpenAI-compatible REST HTTP server (pxvc\_server.exe).



Hardware \& Architecture Overview



• Accelerator: Leadtek WinFast PxVC1100 (PCI\\VEN\_102F\&DEV\_01BA\&SUBSYS\_6688107D\&REV\_01)

• Processor: Toshiba SpursEngine SE1000

&#x09;• 4× Cell SPEs @ 1.5 GHz (256 KB Local Store per SPE, 128-bit SIMD, big-endian)

&#x09;• 128 MB XDR DRAM (\~12.8 GB/s onboard bandwidth) shared across host DMA and all 4 SPEs

&#x09;• Toshiba MeP Control Core running SP3 runtime (v1.00.00.04 / command protocol 1.5.2.1)

• Driver Interface: Signed Leadtek/Toshiba x64 WDF driver (PxVC1100.sys, discovered dynamically via GUID\_DEVINTERFACE\_PXVC1100 {5c637fdc-8f9a-4e7a-9c1e-cb272fc1d2a0})



LLM Inference Benchmarks (4× Cell SPEs @ 1.5 GHz)



Transformer weights stay permanently resident inside the PxVC1100's onboard 128 MB XDR DRAM (\~12.8 GB/s), eliminating PCIe 1.1 x1 weight streaming during token generation. Models can be loaded either from llama2.c .bin checkpoints (quantized on load to Q8\_0 or Q4\_0) or directly from GGUF v2/v3 files (SmolLM-135M, etc.) with Grouped-Query Attention (GQA) and hybrid XDR/host classifier placement:



Model	Format	Parameters	Precision	XDR DRAM Used	Throughput (63 Tokens)

stories15M

&#x09;.bin	15M	FP32	57.94 MB	34.14 tok/s (1845.5 ms)

stories15M

&#x09;.bin	15M	Q8\_0 (8-bit)	19.10 MB	37.17 tok/s (1695.0 ms)

stories15M

&#x09;.bin	15M	Q4\_0 (4-bit)	12.59 MB	37.10 tok/s (1698.0 ms)

stories42M

&#x09;.bin	42M	Q8\_0 (8-bit)	49.47 MB	25.21 tok/s (2499.2 ms)

stories110M

&#x09;.bin	110M	Q4\_0 (4-bit)	68.88 MB	13.04 tok/s (4830.0 ms)

SmolLM-135M

&#x09;.gguf	135M (30L, GQA 9/3)	Q4\_0 (4-bit)	67.50 MB (wcls=Host)	4.14 tok/s (15206.2 ms)



LLM Inference Benchmarks (4× Cell SPEs @ 1.5 GHz)Export to Sheets



Key Optimizations



• Persistent 4-SPE Worker Pool: Launches 4 SP3 threads once at startup, polling 128-byte XDR control/status slots without per-layer thread creation overhead.

• Hardware Fixed-Point SIMD Unpacking: Uses Cell SPU spu\_convtf(..., 24) (Q8\_0) and spu\_convtf(..., 28) (Q4\_0) to convert signed quantized weights directly to vec\_float4 in hardware.

• Single-XFER Job Submission: Packs the input vector x immediately before the 4 ctrl descriptors in a single DeviceIoControl(IOCTL\_SPURS\_XFER) call (xOff = maxInBytes - xBytesAligned), eliminating PCIe round-trips and write-ordering races.

• Fused QKV \& SwiGLU Projections (.bin engine): Interleaves \[wq, wk, wv] and \[w1, w3] per transformer layer, cutting dispatches per token from 43 down to 25.

• Overlapped Double-Buffered MFC DMA: Alternates Tag 0 and Tag 1 mfc\_get prefetches with unrolled spu\_madd SIMD dot products and <= 16 KB chunked mfc\_put writebacks.



Repository Structure



Show Code

Download diagram SVG



Building \& Running





Prerequisites



1\. Hardware \& Driver: Leadtek WinFast PxVC1100 installed with the signed x64 PxVC1100.sys driver and firmware at C:\\SpursEngine\\libexec\\leadtek\\spurs\_engine.img.

2\. Host Compiler: MSYS2 UCRT64 g++ (C:\\msys64\\ucrt64\\bin\\g++.exe).

3\. Cell SPU Toolchain: IBM Cell SDK 3.1 spu-gcc (e.g., via WSL2 Debian at /opt/cell/toolchain/bin/spu-gcc).



1\. Compile SPU Kernels (WSL2)



bash

/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 spu/hello\_spe.c -o spu/hello\_spe.elf

/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 spu/multi\_spe.c -o spu/multi\_spe.elf

/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 spu/llama\_matmul.c -o spu/llama\_matmul.elf

/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 spu/llama\_matmul\_q8.c -o spu/llama\_matmul\_q8.elf

/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 spu/llama\_matmul\_q4.c -o spu/llama\_matmul\_q4.elf

Use code with caution.



2\. Native GGUF Model Inference (pxvc\_gguf.exe)



pxvc\_gguf.exe reads GGUF v2/v3 metadata, embedded BPE/SentencePiece vocabularies, and pre-quantized Q4\_0 / Q8\_0 / F16 / F32 tensors directly without conversion:

powershell

\# Build native GGUF runner

C:\\msys64\\ucrt64\\bin\\g++.exe -O2 -std=c++20 -Iinclude src\\pxvc\_gguf.cpp -o pxvc\_gguf.exe -lsetupapi



\# Run SmolLM-135M-Instruct-Q4\_0.gguf (67.50 MB across 30 layers)

.\\pxvc\_gguf.exe --q4 -m models\\SmolLM-135M-Q4\_0.gguf -i "Once upon a time" -n 64

Use code with caution.



3\. CLI .bin Inference (pxvc\_llama.exe)



powershell

\# Build Llama2 4-SPE CLI binary

C:\\msys64\\ucrt64\\bin\\g++.exe -O2 -std=c++20 -Iinclude src\\pxvc\_llama.cpp -o pxvc\_llama.exe -lsetupapi



\# Run stories15M in FP32 (57.94 MB -> 34.14 tok/s)

.\\pxvc\_llama.exe -m models\\stories15M.bin -i "Once upon a time" -n 64 -t 0.0



\# Run stories42M in 8-bit Q8\_0 (49.47 MB -> 25.21 tok/s)

.\\pxvc\_llama.exe --q8 -m models\\stories42M.bin -i "Once upon a time" -n 64 -t 0.0



\# Run stories110M in 4-bit Q4\_0 (68.88 MB -> 13.04 tok/s)

.\\pxvc\_llama.exe --q4 -m models\\stories110M.bin -i "Once upon a time" -n 64 -t 0.0

Use code with caution.



CLI Options (pxvc\_llama.exe)



• -m <path>: Path to llama2.c .bin checkpoint (default: models\\stories15M.bin)

• -z <path>: Path to tokenizer.bin (default: models\\tokenizer.bin)

• -i "<text>": Input prompt string

• -n <int>: Number of tokens to generate (default: 64)

• -t <float>: Sampling temperature (0.0 = greedy deterministic argmax)

• -s <int>: RNG seed when temperature > 0

• --q8: Quantize weights on load to 8-bit Q8\_0 (llama\_matmul\_q8.elf)

• --q4: Quantize weights on load to 4-bit Q4\_0 (llama\_matmul\_q4.elf)



OpenAI-Compatible Local Server (pxvc\_server.exe)



pxvc\_server.exe exposes a zero-dependency WinSock2 REST server on http://127.0.0.1:1236/v1 while keeping all 4 Cell SPEs and model weights hot in XDR DRAM across requests.



1\. Build \& Start the Server (PowerShell)



powershell

\# Build server binary (links SetupAPI + WinSock2)

C:\\msys64\\ucrt64\\bin\\g++.exe -O2 -std=c++20 -Iinclude src\\pxvc\_server.cpp -o pxvc\_server.exe -lsetupapi -lws2\_32



\# Start server on port 1236 with stories42M (Q8\_0) or stories110M (Q4\_0)

.\\pxvc\_server.exe --q8 -m models\\stories42M.bin -p 1236

Use code with caution.



2\. Query via curl or PowerShell



• List loaded models (GET /v1/models):bash

curl -s http://127.0.0.1:1236/v1/models

Use code with caution.

• Chat completion (POST /v1/chat/completions):bash

curl -s http://127.0.0.1:1236/v1/chat/completions \\

&#x20; -H "Content-Type: application/json" \\

&#x20; -d '{"model":"pxvc1100-spursengine","messages":\[{"role":"user","content":"Once upon a time"}],"max\_tokens":64,"temperature":0.0}'

Use code with caution.

• PowerShell Invoke-RestMethod:powershell

Invoke-RestMethod -Uri "http://127.0.0.1:1236/v1/chat/completions" `

&#x20; -Method Post -ContentType "application/json" `

&#x20; -Body '{"model":"pxvc1100-spursengine","messages":\[{"role":"user","content":"Once upon a time"}],"max\_tokens":64,"temperature":0.0}' | ConvertTo-Json -Depth 5

Use code with caution.



3\. Connect Open WebUI / Continue / OpenAI Python SDK



• Open WebUI: Go to Settings -> Connections -> OpenAI API, add http://127.0.0.1:1236/v1 with any placeholder key (e.g., spursengine), and select pxvc1100-spursengine.

• Python openai SDK:python

from openai import OpenAI



client = OpenAI(base\_url="http://127.0.0.1:1236/v1", api\_key="spursengine")

resp = client.chat.completions.create(

&#x20;   model="pxvc1100-spursengine",

&#x20;   messages=\[{"role": "user", "content": "Once upon a time"}],

&#x20;   max\_tokens=64,

&#x20;   temperature=0.0,

)

print(resp.choices\[0].message.content)

Use code with caution.



Hardware Power Management \& Cold-Boot Notes



1\. Cold-Boot Warm-Restart Tip:

&#x09;• On a cold power-on from AC/wall power, the 2008 Toshiba PCIe-to-MeP bridge and XDR DRAM PLL finish initializing slightly after modern UEFI BIOS PCIe enumeration, so the card may not appear on the first cold boot.

&#x09;• Performing one warm Windows Restart (without cutting power) keeps standby rails alive and enumerates VEN\_102F\&DEV\_01BA reliably. Disabling Fast Boot and adding a 1–2 second POST delay in UEFI BIOS can also help on cold boots.

2\. Preventing KMDF D3 Idle Drop (CM\_PROB\_PHANTOM):

&#x09;• The PCIe bridge reports PCI S0 wakeup supported = false. By default, PxVC1100.sys enters D3 after 120 seconds of inactivity (d3\_delay=120000 ms), from which it cannot wake without a reboot.

&#x09;• Disable KMDF S0 idle power-down on the PxVC1100 device instance (Administrator PowerShell) and reboot once:powershell

$dev = Get-PnpDevice -PresentOnly | Where-Object { $\_.InstanceId -like "\*VEN\_102F\&DEV\_01BA\*" }

$wdfPath = "HKLM:\\SYSTEM\\CurrentControlSet\\Enum\\$($dev.InstanceId)\\Device Parameters\\WDF"

New-Item -Path $wdfPath -Force | Out-Null

New-ItemProperty -Path $wdfPath -Name "IdleInWorkingState" -PropertyType DWord -Value 0 -Force

Use code with caution.

&#x09;• Keep Windows Sleep and PCI Express -> Link State Power Management disabled during active sessions.



Acknowledgments



• spursengine-linux by René Rebe — SP3 protocol reverse-engineering, XDR memory mapping flags, and firmware boot insights.

• llama2.c by Andrej Karpathy — Clean transformer reference architecture and TinyStories checkpoints.

• ggml / llama.cpp by Georgi Gerganov — GGUF v2/v3 specification and Q4\_0/Q8\_0 block quantization formats.

Save README.md into C:\\SpursEngine\\Projects\\pxvc1100-win32\\README.md, then commit and push it to GitHub:

powershell

git -C C:\\SpursEngine\\Projects\\pxvc1100-win32 add README.md; git -C C:\\SpursEngine\\Projects\\pxvc1100-win32 commit -m "Document pxvc\_gguf.exe native GGUF loader and SmolLM-135M benchmark in README"; git -C C:\\SpursEngine\\Projects\\pxvc1100-win32 push origin main

Use code with caution.

Let me know once README.md is pushed or if you'd like to generate a fresh Takeover Protocol or add GGUF support to pxvc\_server.exe!

