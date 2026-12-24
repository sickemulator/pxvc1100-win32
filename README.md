pxvc1100-win32



Open-source Windows x64 userspace runtime and compute workloads for the Leadtek WinFast PxVC1100 PCIe accelerator (Toshiba SpursEngine SE1000 — 4× Cell Synergistic Processing Elements @ 1.5 GHz + 128 MB XDR DRAM).

This project bypasses legacy 2008 video-transcoding SDKs to talk directly to the signed PxVC1100.sys WDF kernel driver, boot the onboard Toshiba MeP SP3 control runtime, manage 128-byte aligned XDR DRAM DMA transfers, and execute arbitrary Cell SPU SIMD binaries across all 4 SPEs concurrently on modern Windows 10/11 x64.



Hardware \& Architecture Overview



• Accelerator: Leadtek WinFast PxVC1100 (PCI\\VEN\_102F\&DEV\_01BA\&SUBSYS\_6688107D\&REV\_01)

• Processor: Toshiba SpursEngine SE1000

&#x09;• 4× Cell SPEs @ 1.5 GHz (256 KB Local Store per SPE, 128-bit SIMD, big-endian)

&#x09;• 128 MB XDR DRAM shared across host DMA and all 4 SPEs

&#x09;• Toshiba MeP Control Core running SP3 runtime (v1.00.00.04 / command protocol 1.5.2.1)

• Driver Interface: Signed Leadtek/Toshiba x64 WDF driver (PxVC1100.sys, GUID {5c637fdc-8f9a-4e7a-9c1e-cb272fc1d2a0})



Current Milestones





Milestone 1 — Windows x64 SP3 Transport \& SPU SIMD Execution



• Reverse-engineered PxVC1100.sys IOCTL dispatch (EvtIoInCallerContext):

&#x09;• 0x00222020 (IOCTL\_SPURS\_LOAD\_CACHE): Loads spurs\_engine.img (with 64-byte header stripped).

&#x09;• 0x00222008 (IOCTL\_SPURS\_BOOT): Boots the SP3 runtime on the MeP controller.

&#x09;• 0x00222014 (IOCTL\_SPURS\_CMD): Submits 0x3A8-byte big-endian SP3 command packets.

&#x09;• 0x00222034 (IOCTL\_SPURS\_XFER): Executes 0x3B8-byte 128-byte aligned host <-> XDR DRAM DMA transfers.

• Implemented reusable C++20 transport header (include/pxvc\_transport.hpp) with automatic cold/warm boot probing (boot\_if\_needed()).

• Verified end-to-end Cell SPU SIMD execution (spu/hello\_spe.c + src/pxvc\_run\_spe.cpp).



Step 2A — 4-SPE Concurrent Hardware Dispatch



• Verified true parallel execution across all 4 Cell SPEs (spu/multi\_spe.c + src/pxvc\_multi\_spe.cpp):

&#x09;• 200,000,000 SIMD vector operations (50M × 4 SPEs) completed in 139.91 ms total wall-clock time (2.20 ms host dispatch overhead).



Step 2B — Full Llama2 Neural Network Inference Across 4 Cell SPEs (stories15M)



• Ported Andrej Karpathy's llama2.c transformer inference (src/pxvc\_llama.cpp + persistent 4-SPE worker kernel spu/llama\_matmul.c):

&#x09;• Keeps all 57.94 MB of stories15M.bin weights resident inside the PxVC1100's 128 MB XDR DRAM.

&#x09;• Splits matrix-vector multiplications (wq, wk, wv, wo, w1, w2, w3, and 32,000-row wcls) evenly across all 4 SPEs using 128-bit spu\_madd SIMD dot products and chunked (<= 16 KB) MFC DMA transfers.

&#x09;• Verified bit-identical greedy generation (temp = 0.0) against the CPU reference at 16.20 tokens/sec:text

Loaded 57.94 MB weights into XDR DRAM across 4 SPEs.

&#x20;Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine



4-SPE SpursEngine achieved tok/s: 16.20 (23 tokens in 1419.3 ms)

Use code with caution.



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

Use code with caution.



2\. Compile \& Run Host Binaries (PowerShell)



powershell

\# Single-SPE smoke test

C:\\msys64\\ucrt64\\bin\\g++.exe -O2 -std=c++20 -Iinclude src\\pxvc\_run\_spe.cpp -o pxvc\_run\_spe.exe

.\\pxvc\_run\_spe.exe



\# 4-SPE parallel benchmark

C:\\msys64\\ucrt64\\bin\\g++.exe -O2 -std=c++20 -Iinclude src\\pxvc\_multi\_spe.cpp -o pxvc\_multi\_spe.exe

.\\pxvc\_multi\_spe.exe



\# 4-SPE Llama2 (stories15M) inference

C:\\msys64\\ucrt64\\bin\\g++.exe -O2 -std=c++20 -Iinclude src\\pxvc\_llama.cpp -o pxvc\_llama.exe

.\\pxvc\_llama.exe

Use code with caution.



Hardware Power Management Note (Windows D3 Idle Fix)



The 2008 Toshiba PCIe-to-MeP bridge reports PCI S0 wakeup supported = false. By default, PxVC1100.sys triggers a 120-second KMDF S0 idle timer (d3\_delay=120000 ms) when no handle is open, dropping the card into D3 from which it cannot wake without a reboot (CM\_PROB\_PHANTOM).

To keep the card permanently locked in D0 while Windows is awake, disable KMDF S0 idle power-down on the device instance (Administrator PowerShell) and reboot once:

powershell

$dev = Get-PnpDevice -PresentOnly | Where-Object { $\_.InstanceId -like "\*VEN\_102F\&DEV\_01BA\*" }

$wdfPath = "HKLM:\\SYSTEM\\CurrentControlSet\\Enum\\$($dev.InstanceId)\\Device Parameters\\WDF"

New-Item -Path $wdfPath -Force | Out-Null

New-ItemProperty -Path $wdfPath -Name "IdleInWorkingState" -PropertyType DWord -Value 0 -Force

Use code with caution.

(Also disable PCI Express -> Link State Power Management and Sleep in Windows Power Options during active sessions.)



Acknowledgments



• spursengine-linux by René Rebe — SP3 protocol reverse-engineering, XDR memory mapping flags, and firmware boot insights.

• llama2.c by Andrej Karpathy — Clean transformer reference architecture and stories15M weights.

