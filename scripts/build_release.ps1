$ErrorActionPreference = "Stop"
$root     = Split-Path -Parent $PSScriptRoot
$llamaDir = "C:\SpursEngine\Projects\llama.cpp"
$llamaBin = "$llamaDir\build\bin"
$relDir   = "$root\release\pxvc1100-spursengine-llm-win64"
$zipPath  = "$root\release\pxvc1100-spursengine-llm-win64.zip"

Write-Host "1. Compiling SPU kernel (spu/llama_matmul_q4.elf) via Cell SDK spu-gcc..."
wsl -d Debian bash -lc '/opt/cell/toolchain/bin/spu-gcc -O3 -std=c99 /mnt/c/SpursEngine/Projects/pxvc1100-win32/spu/llama_matmul_q4.c -o /mnt/c/SpursEngine/Projects/pxvc1100-win32/spu/llama_matmul_q4.elf'

Write-Host "2. Building Windows host tools & llama.cpp binaries..."
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
g++ -O2 -std=c++20 -mwindows -I"$root\include" "$root\src\pxvc_tray.cpp" -o "$root\pxvc_tray.exe" -lsetupapi -lgdi32 -lshell32 -luser32
cmake --build "$llamaDir\build" --target llama-cli llama-server llama-embedding -j 8

Write-Host "3. Staging release directory & explicitly copying .gitignore-excluded .elf..."
New-Item -ItemType Directory -Force -Path "$relDir\spu", "$relDir\llama.cpp" | Out-Null
Copy-Item "$root\README.md" "$relDir\README.md" -Force
Copy-Item "$root\pxvc_*.exe" "$relDir\" -Force
Copy-Item "$root\spu\llama_matmul_q4.elf" "$relDir\spu\llama_matmul_q4.elf" -Force
Copy-Item "$llamaBin\llama-cli.exe", "$llamaBin\llama-server.exe", "$llamaBin\llama-embedding.exe" "$relDir\llama.cpp\" -Force

$srcHash = (Get-FileHash "$root\spu\llama_matmul_q4.elf").Hash
$dstHash = (Get-FileHash "$relDir\spu\llama_matmul_q4.elf").Hash
if ($srcHash -ne $dstHash) { throw "ELF hash mismatch between spu/ and release/!" }

if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Compress-Archive -Path "$relDir\*" -DestinationPath $zipPath -CompressionLevel Optimal
Write-Host ("Release packaged cleanly: {0} ({1:N2} MB, ELF SHA256={2})" -f $zipPath, ((Get-Item $zipPath).Length / 1MB), $dstHash.Substring(0, 12))
