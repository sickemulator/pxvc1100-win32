pxvc1100-win32



Open-source Windows x64 userspace runtime and LLM inference engine for the Leadtek WinFast PxVC1100 PCIe accelerator (Toshiba SpursEngine SE1000 — 4× Cell Synergistic Processing Elements @ 1.5 GHz + 128 MB XDR DRAM).

This project bypasses legacy 2008 video-transcoding SDKs to communicate directly with the signed PxVC1100.sys WDF kernel driver, boot the onboard Toshiba MeP SP3 control runtime, manage 128-byte aligned XDR DRAM DMA transfers, and execute arbitrary Cell SPU SIMD binaries across all 4 SPEs concurrently on modern Windows 10/11 x64—including an OpenAI-compatible REST HTTP server (pxvc\_server.exe).



Hardware \& Architecture Overview



• Accelerator: Leadtek WinFast PxVC1100 (PCI\\VEN\_102F\&DEV\_01BA\&SUBSYS\_6688107D\&REV\_01)

• Processor: Toshiba SpursEngine SE1000

&#x09;• 4× Cell SPEs @ 1.5 GHz (256 KB Local Store per SPE, 128-bit SIMD, big-endian)

&#x09;• 128 MB XDR DRAM (\~12.8 GB/s onboard bandwidth) shared across host DMA and all 4 SPEs

&#x09;• Toshiba MeP Control Core running SP3 runtime (v1.00.00.04 / command protocol 1.5.2.1)

• Driver Interface: Signed Leadtek/Toshiba x64 WDF driver (PxVC1100.sys, GUID {5c637fdc-8f9a-4e7a-9c1e-cb272fc1d2a0})



Llama2 Inference Benchmarks (4× Cell SPEs @ 1.5 GHz)



All weights stay permanently resident inside the PxVC1100's onboard 128 MB XDR DRAM (\~12.8 GB/s), eliminating PCIe 1.1 x1 weight streaming during token generation. By quantizing models on the fly to 8-bit (Q8\_0) or 4-bit (Q4\_0) block formats (GS = 32 weights/block, unpacked in SIMD via spu\_shuffle), models up to 110M parameters (\~438 MB in FP32) fit inside XDR DRAM:



Model	Parameters	Precision	XDR DRAM Used	Throughput (63 Tokens)

stories15M

&#x09;15M	FP32	57.94 MB	34.14 tok/s (1845.5 ms)

stories15M

&#x09;15M	Q8\_0 (8-bit)	19.10 MB	37.17 tok/s (1695.0 ms)

stories15M

&#x09;15M	Q4\_0 (4-bit)	12.59 MB	37.10 tok/s (1698.0 ms)

stories42M

&#x09;42M	Q8\_0 (8-bit)	49.47 MB	24.79 tok/s (2540.8 ms)

stories110M

&#x09;110M	Q4\_0 (4-bit)	68.88 MB	13.04 tok/s (4830.0 ms)



Export to Sheets



Key Optimizations



• Persistent 4-SPE Worker Pool: Launches 4 SP3 threads once at startup, polling 128-byte XDR control/status slots without per-layer thread creation overhead.

• Single-XFER Job Submission: Packs the input vector x immediately before the 4 ctrl descriptors in a single DeviceIoControl(IOCTL\_SPURS\_XFER) call (xOff = maxInBytes - xBytesAligned), eliminating PCIe round-trips and write-ordering races.

• Fused QKV \& SwiGLU Projections: Interleaves \[wq, wk, wv] and \[w1, w3] per transformer layer, cutting dispatches per token from 43 down to 25.

• Overlapped Double-Buffered MFC DMA: Alternates Tag 0 and Tag 1 mfc\_get prefetches with 4-way unrolled spu\_madd SIMD dot products and <= 16 KB chunked mfc\_put writebacks.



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



2\. Build \& Run CLI Inference (pxvc\_llama.exe)



powershell

\# Build Llama2 4-SPE CLI binary

C:\\msys64\\ucrt64\\bin\\g++.exe -O2 -std=c++20 -Iinclude src\\pxvc\_llama.cpp -o pxvc\_llama.exe



\# Run stories15M in FP32 (57.94 MB -> 34.14 tok/s)

.\\pxvc\_llama.exe -m models\\stories15M.bin -i "Once upon a time" -n 64 -t 0.0



\# Run stories42M in 8-bit Q8\_0 (49.47 MB -> 24.79 tok/s)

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



OpenAI-Compatible Local Server (

