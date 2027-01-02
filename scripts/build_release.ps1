param(
    [string]$Version         = $(if (Test-Path (Join-Path (Split-Path -Parent $PSScriptRoot) "VERSION")) { (Get-Content (Join-Path (Split-Path -Parent $PSScriptRoot) "VERSION") -Raw).Trim() } else { "0.2.69" }),
    [switch]$SkipDllBuild,
    [string]$WslDistro       = $(if ($env:WSL_DISTRO) { $env:WSL_DISTRO } else { "Debian" }),
    [string]$SpuToolchainBin = $(if ($env:SPU_TOOLCHAIN_BIN) { $env:SPU_TOOLCHAIN_BIN } else { "/opt/cell/toolchain/bin" }),
    [string]$Msys2Bin        = $(if ($env:MSYS2_ROOT) { Join-Path $env:MSYS2_ROOT "ucrt64\bin" } else { "" })
)

$ErrorActionPreference = "Stop"
$root     = Split-Path -Parent $PSScriptRoot
if ($Version -notmatch '^\d+\.\d+\.\d+$') {
    throw "Invalid -Version '$Version': must match major.minor.patch (e.g. 0.2.69)"
}
$version     = $Version
$baseVer     = "2.90.0"
$releaseRoot = [System.IO.Path]::GetFullPath((Join-Path $root "release")) + [System.IO.Path]::DirectorySeparatorChar
$relDir      = [System.IO.Path]::GetFullPath("$root\release\v$version\pxvc1100-win64-lmstudio-$baseVer-v$version")
if (-not $relDir.StartsWith($releaseRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to stage outside release root: $relDir"
}
$zipPath     = "$relDir.zip"

Write-Host "0a. Verifying full-tier Gate 4 hardware certificate (build/gate_results.json)..."
$gateJsonPath = Join-Path $root "build\gate_results.json"
if (-not (Test-Path $gateJsonPath)) { throw "Missing $gateJsonPath. Run full-tier tests\run_all.ps1 before building a release." }
$gateAll = @(Get-Content $gateJsonPath -Raw | ConvertFrom-Json)
$g4 = $gateAll | Where-Object { $_.gate -eq 4 } | Select-Object -First 1
if (-not $g4 -or $g4.result -ne "PASS" -or $g4.tier -ne "full") {
    throw "Refusing to package release: build/gate_results.json does not show a full-tier Gate 4 PASS (got result='$($g4.result)', tier='$($g4.tier)'). Run full-tier tests\run_all.ps1 first."
}
$curCommit = (git -C $root rev-parse --short HEAD 2>$null).Trim()
if ($curCommit -and $g4.commit -ne $curCommit) {
    throw "Refusing to package release: build/gate_results.json commit ($($g4.commit)) != HEAD ($curCommit). Re-run full-tier tests\run_all.ps1 on HEAD."
}
$curElfSha = (Get-FileHash (Join-Path $root "spu\llama_matmul_q4.elf")).Hash.ToLower()
if ($g4.runtime_elf_sha256 -ne $curElfSha) {
    throw "Refusing to package release: build/gate_results.json ELF SHA-256 ($($g4.runtime_elf_sha256)) != spu\llama_matmul_q4.elf ($curElfSha). Re-run full-tier tests\run_all.ps1."
}Write-Host "0. Running host release gates (tests/run_all.ps1 -SkipHardware)..."
powershell -ExecutionPolicy Bypass -File "$root\tests\run_all.ps1" -SkipHardware
if ($LASTEXITCODE -ne 0) { throw "Pre-release host test gates failed" }

Write-Host "1. Compiling hardened SPU kernels (q4 & q8) via Cell SDK spu-gcc..."
function Assert-SpuLocalStoreBudget {
    param(
    [string]$Version         = $(if (Test-Path (Join-Path (Split-Path -Parent $PSScriptRoot) "VERSION")) { (Get-Content (Join-Path (Split-Path -Parent $PSScriptRoot) "VERSION") -Raw).Trim() } else { "0.2.69" }),
    [switch]$SkipDllBuild,[string]$WslElfPath, [int]$LimitBytes = 262144, [int]$MarginBytes = 4096)
    $nmOut = wsl -d $WslDistro bash -lc "'$SpuToolchainBin/spu-nm' -n '$WslElfPath'"
    $endLine = $nmOut | Select-String '\s[BAb]\s+_end$' | Select-Object -First 1
    if (-not $endLine) { throw "Could not find _end symbol in $WslElfPath" }
    $endAddr = [Convert]::ToInt64(($endLine.ToString().Trim() -split '\s+')[0], 16)
    $dis = wsl -d $WslDistro bash -lc "'$SpuToolchainBin/spu-objdump' -d '$WslElfPath'"
    $frames = @{}; $edges = @{}; $cur = ""
    foreach ($ln in $dis) {
        if ($ln -match '^[0-9a-f]+\s+<([^>]+)>:') { $cur = $Matches[1]; if (-not $frames.ContainsKey($cur)) { $frames[$cur] = 0; $edges[$cur] = [System.Collections.Generic.HashSet[string]]::new() }; continue }
        if ($cur -eq "") { continue }
        if ($ln -match '\bai\s+\$(?:sp|1),\s*\$(?:sp|1),\s*(-?\d+)') { $imm = [int]$Matches[1]; if ($imm -lt 0) { $frames[$cur] += (-$imm) } }
        if ($ln -match '\b(?:brsl|brasl)\s+\$[^,]+,\s*[0-9a-f]+\s+<([^>+]+)') { [void]$edges[$cur].Add($Matches[1]) }
        if ($ln -match '\bbisl?\s+') { if ($cur -match '^(__do_global|frame_dummy|__call_exitprocs|exit$|__libc_fini)') { $frames[$cur] += 512 } else { throw "Unresolved indirect call inside SPU function '$cur' in $WslElfPath" } }
    }
    $vis = [System.Collections.Generic.HashSet[string]]::new()
    function Get-Depth([string]$fn) {
        if (-not $frames.ContainsKey($fn) -or $vis.Contains($fn)) { return 0 }
        [void]$vis.Add($fn); $mx = 0
        foreach ($cal in $edges[$fn]) { $d = Get-Depth $cal; if ($d -gt $mx) { $mx = $d } }
        [void]$vis.Remove($fn); return $frames[$fn] + $mx
    }
    $maxStack = 0
    foreach ($fn in $frames.Keys) { $d = Get-Depth $fn; if ($d -gt $maxStack) { $maxStack = $d } }
    $req = $endAddr + $maxStack + $MarginBytes
    Write-Host ("   SPU LS check ({0}): _end=0x{1:X} ({2} B) + maxStack={3} B + margin={4} B = {5} / {6} B" -f (Split-Path $WslElfPath -Leaf), $endAddr, $endAddr, $maxStack, $MarginBytes, $req, $LimitBytes)
    if ($req -gt $LimitBytes) { throw "SPU Local Store overflow: $req > $LimitBytes" }
}
$wslRoot = (wsl -d $WslDistro --cd "$root" pwd).Trim(); if ($LASTEXITCODE -ne 0 -or -not $wslRoot) { throw "wslpath failed for $root" }
wsl -d $WslDistro bash -lc "'$SpuToolchainBin/spu-gcc' -O2 -Wall -Werror -std=gnu99 -DSPU_COMPACT_BSS=1 '$wslRoot/spu/llama_matmul_q4.c' -o '$wslRoot/spu/llama_matmul_q4.elf'"
if ($LASTEXITCODE -ne 0) { throw "spu-gcc q4 failed" }
Assert-SpuLocalStoreBudget -WslElfPath "$wslRoot/spu/llama_matmul_q4.elf"
wsl -d $WslDistro bash -lc "'$SpuToolchainBin/spu-gcc' -O2 -Wall -Werror -std=gnu99 '$wslRoot/spu/llama_matmul_q8.c' -o '$wslRoot/spu/llama_matmul_q8.elf'"
if ($LASTEXITCODE -ne 0) { throw "spu-gcc q8 failed" }
Assert-SpuLocalStoreBudget -WslElfPath "$wslRoot/spu/llama_matmul_q8.elf"

Write-Host "2. Building static pxvc_server.exe (zero external MSYS2 DLLs)..."
if (-not (Get-Command g++ -ErrorAction SilentlyContinue) -and $Msys2Bin -and (Test-Path $Msys2Bin)) {
    $env:PATH = "$Msys2Bin;$env:PATH"
}
if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) {
    throw "MSYS2 UCRT64 g++ not found in PATH. Add your MSYS2 ucrt64\bin directory to PATH or pass -Msys2Bin / set MSYS2_ROOT."
}
g++ -O2 -march=x86-64-v2 -fopenmp -std=c++20 -static -I"$root\include" "$root\src\pxvc_server.cpp" -o "$root\pxvc_server.exe" -lsetupapi -lws2_32
if ($LASTEXITCODE -ne 0) { throw "pxvc_server.exe build failed" }

Write-Host "3. Staging minimal $version server + LM Studio runtime payload..."
if (Test-Path $relDir) { Remove-Item $relDir -Recurse -Force }
$subDirs = @("spu", "docs", "src", "include", "llama.cpp-backend\ggml-spursengine", "lmstudio-extension")
foreach ($d in $subDirs) { New-Item -ItemType Directory -Force -Path "$relDir\$d" | Out-Null }

# Basic server + SPU kernels
Copy-Item "$root\pxvc_server.exe" "$relDir\" -Force
Stop-Process -Name pxvc_tray -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path "$root\build" | Out-Null
windres "$root\resources\pxvc_tray.rc" -O coff -o "$root\build\pxvc_tray_res.o"
if ($LASTEXITCODE -ne 0) { throw "windres pxvc_tray.rc failed" }
Remove-Item "$root\pxvc_tray.exe" -Force -ErrorAction SilentlyContinue
g++ -O2 -march=x86-64-v2 -std=c++20 -mwindows -static -I"$root\include" "$root\src\pxvc_tray.cpp" "$root\build\pxvc_tray_res.o" -o "$root\pxvc_tray.exe" -lsetupapi -lgdi32 -lshell32 -luser32
if ($LASTEXITCODE -ne 0 -or -not (Test-Path "$root\pxvc_tray.exe")) { throw "pxvc_tray.exe build failed" }
Copy-Item "$root\pxvc_tray.exe" "$relDir\" -Force; Copy-Item "$root\src\pxvc_tray.cpp" "$relDir\src\" -Force
Copy-Item "$root\spu\llama_matmul_q4.elf", "$root\spu\llama_matmul_q8.elf" "$relDir\spu\" -Force
Copy-Item "$root\spu\llama_matmul_q4.c", "$root\spu\llama_matmul_q8.c", "$root\spu\f5_plan.h", "$root\spu\*_vec.h" "$relDir\spu\" -Force

# LM Studio backend source & hardened installer
$plugFiles = @("install_lmstudio.ps1", "CMakeLists.txt", "ggml-spursengine.cpp", "ggml-spursengine.h")
foreach ($pf in $plugFiles) { Copy-Item "$root\llama.cpp-backend\ggml-spursengine\$pf" "$relDir\llama.cpp-backend\ggml-spursengine\" -Force }
Copy-Item "$root\src\ggml_spursengine.cpp" "$relDir\src\" -Force
$incFiles = @("ggml_spursengine.h", "pxvc_transport.hpp", "pxvc_kquants.hpp", "pxvc_quant_layout.hpp", "pxvc_xdr_addr.hpp", "pxvc_qkv_batch.hpp", "pxvc_prof.hpp", "pxvc_telemetry.hpp")
foreach ($if in $incFiles) { Copy-Item "$root\include\$if" "$relDir\include\" -Force }

# Rebuild LM Studio extension DLLs from current src/ggml_spursengine.cpp before staging
if (-not $SkipDllBuild) {
    Write-Host "   Rebuilding ggml-spursengine.dll + ggml_llamacpp.dll via install_lmstudio.ps1..."
    powershell -ExecutionPolicy Bypass -File "$root\llama.cpp-backend\ggml-spursengine\install_lmstudio.ps1"
    if ($LASTEXITCODE -ne 0) { throw "install_lmstudio.ps1 failed; refusing to package stale DLLs" }
}
$lmPrebuilt = "$env:USERPROFILE\.lmstudio\extensions\backends\llama.cpp-win-x86_64-spursengine-gpu-avx2-$baseVer"
if (-not (Test-Path "$lmPrebuilt\ggml-spursengine.dll") -or -not (Test-Path "$lmPrebuilt\ggml_llamacpp.dll")) {
    throw "Missing freshly built DLLs in $lmPrebuilt"
}
Copy-Item "$lmPrebuilt\ggml-spursengine.dll", "$lmPrebuilt\ggml_llamacpp.dll" "$relDir\lmstudio-extension\" -Force
Copy-Item "$root\spu\llama_matmul_q4.elf" "$relDir\lmstudio-extension\llama_matmul_q4.elf" -Force
Copy-Item "$root\scripts\install_release_template.ps1" "$relDir\install_release.ps1" -Force

# Docs
Copy-Item "$root\README.md" "$relDir\README.md" -Force
Copy-Item "$root\docs\lmstudio_takeover_protocol.html", "$root\docs\LMSTUDIO_TESTING_NOTES.md", "$root\docs\TEST_SUITE.md" "$relDir\docs\" -Force

g++ -std=c++20 -fsyntax-only -I"$relDir\include" "$relDir\src\ggml_spursengine.cpp"
if ($LASTEXITCODE -ne 0) { throw "staged src/ggml_spursengine.cpp does not compile against staged include/" }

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
$dllItem = Get-Item "$relDir\lmstudio-extension\ggml-spursengine.dll"
$dllHash = (Get-FileHash $dllItem.FullName).Hash.Substring(0, 12)
$gitRev  = (git -C $root rev-parse --short HEAD 2>$null)
Write-Host ("Release packaged cleanly: {0} ({1:N2} MB, commit={2}, ELF={3}, DLL={4} @ {5:u})" -f $zipPath, ((Get-Item $zipPath).Length / 1MB), $gitRev, $dstHash.Substring(0, 12), $dllHash, $dllItem.LastWriteTimeUtc)
