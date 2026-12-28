$ErrorActionPreference = "Stop"
$root     = Split-Path -Parent $PSScriptRoot
$version  = "0.2.51"
$baseVer  = "2.90.0"
$relDir   = "$root\release\v$version\pxvc1100-win64-lmstudio-$baseVer-v$version"
$zipPath  = "$relDir.zip"

Write-Host "1. Compiling hardened SPU kernels (q4 & q8) via Cell SDK spu-gcc..."
wsl -d Debian bash -lc '/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 /mnt/c/SpursEngine/Projects/pxvc1100-win32/spu/llama_matmul_q4.c -o /mnt/c/SpursEngine/Projects/pxvc1100-win32/spu/llama_matmul_q4.elf'
if ($LASTEXITCODE -ne 0) { throw "spu-gcc q4 failed" }
wsl -d Debian bash -lc '/opt/cell/toolchain/bin/spu-gcc -O2 -std=gnu99 /mnt/c/SpursEngine/Projects/pxvc1100-win32/spu/llama_matmul_q8.c -o /mnt/c/SpursEngine/Projects/pxvc1100-win32/spu/llama_matmul_q8.elf'
if ($LASTEXITCODE -ne 0) { throw "spu-gcc q8 failed" }

Write-Host "2. Building static pxvc_server.exe (zero external MSYS2 DLLs)..."
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
g++ -O2 -march=native -fopenmp -std=c++20 -static -I"$root\include" "$root\src\pxvc_server.cpp" -o "$root\pxvc_server.exe" -lsetupapi -lws2_32
if ($LASTEXITCODE -ne 0) { throw "pxvc_server.exe build failed" }

Write-Host "3. Staging minimal 0.2.51 server + LM Studio runtime payload..."
if (Test-Path $relDir) { Remove-Item $relDir -Recurse -Force }
$subDirs = @("spu", "docs", "src", "include", "llama.cpp-backend\ggml-spursengine", "lmstudio-extension")
foreach ($d in $subDirs) { New-Item -ItemType Directory -Force -Path "$relDir\$d" | Out-Null }

# Basic server + SPU kernels
Copy-Item "$root\pxvc_server.exe", "$root\pxvc_tray.exe" "$relDir\" -Force
Copy-Item "$root\src\pxvc_tray.cpp" "$relDir\src\" -Force
Copy-Item "$root\spu\llama_matmul_q4.elf", "$root\spu\llama_matmul_q8.elf" "$relDir\spu\" -Force
Copy-Item "$root\spu\llama_matmul_q4.c", "$root\spu\llama_matmul_q8.c" "$relDir\spu\" -Force

# LM Studio backend source & hardened installer
$plugFiles = @("install_lmstudio.ps1", "CMakeLists.txt", "ggml-spursengine.cpp", "ggml-spursengine.h")
foreach ($pf in $plugFiles) { Copy-Item "$root\llama.cpp-backend\ggml-spursengine\$pf" "$relDir\llama.cpp-backend\ggml-spursengine\" -Force }
Copy-Item "$root\src\ggml_spursengine.cpp" "$relDir\src\" -Force
$incFiles = @("ggml_spursengine.h", "pxvc_transport.hpp", "pxvc_kquants.hpp", "pxvc_telemetry.hpp")
foreach ($if in $incFiles) { Copy-Item "$root\include\$if" "$relDir\include\" -Force }

# Prebuilt LM Studio extension DLLs + hardened install_release.ps1
$lmPrebuilt = "$env:USERPROFILE\.lmstudio\extensions\backends\llama.cpp-win-x86_64-spursengine-gpu-avx2-$baseVer"
if (-not (Test-Path "$lmPrebuilt\ggml-spursengine.dll")) { $lmPrebuilt = "$root\release\v0.2.0\pxvc1100-win64-lmstudio-$baseVer-v0.2.0\lmstudio-extension" }
Copy-Item "$lmPrebuilt\ggml-spursengine.dll", "$lmPrebuilt\ggml_llamacpp.dll" "$relDir\lmstudio-extension\" -Force
Copy-Item "$root\spu\llama_matmul_q4.elf" "$relDir\lmstudio-extension\llama_matmul_q4.elf" -Force
Copy-Item "$root\scripts\install_release_template.ps1" "$relDir\install_release.ps1" -Force

# Docs
Copy-Item "$root\README.md" "$relDir\README.md" -Force
Copy-Item "$root\docs\lmstudio_takeover_protocol.html" "$relDir\docs\lmstudio_takeover_protocol.html" -Force

$srcHash = (Get-FileHash "$root\spu\llama_matmul_q4.elf").Hash
$dstHash = (Get-FileHash "$relDir\spu\llama_matmul_q4.elf").Hash
$lmHash  = (Get-FileHash "$relDir\lmstudio-extension\llama_matmul_q4.elf").Hash
if ($srcHash -ne $dstHash -or $srcHash -ne $lmHash) { throw "ELF hash mismatch between spu/ and release/!" }

Write-Host "4. Generating RELEASE_MANIFEST.txt and SHA256SUMS.txt..."
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$stagedFiles = Get-ChildItem -Path $relDir -Recurse -File | Sort-Object FullName
$manifestLines = $stagedFiles | ForEach-Object { $_.FullName.Substring($relDir.Length + 1).Replace("\", "/") }
[System.IO.File]::WriteAllText("$relDir\RELEASE_MANIFEST.txt", ($manifestLines -join "`n") + "`n", $utf8NoBom)

$sumLines = $stagedFiles | ForEach-Object {
    $h = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower()
    "$h  $($_.FullName.Substring($relDir.Length + 1).Replace("\", "/"))"
}
[System.IO.File]::WriteAllText("$relDir\SHA256SUMS.txt", ($sumLines -join "`n") + "`n", $utf8NoBom)

if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Compress-Archive -Path "$relDir\*" -DestinationPath $zipPath -CompressionLevel Optimal -Force
Write-Host ("Release packaged cleanly: {0} ({1:N2} MB, ELF SHA256={2})" -f $zipPath, ((Get-Item $zipPath).Length / 1MB), $dstHash.Substring(0, 12))
