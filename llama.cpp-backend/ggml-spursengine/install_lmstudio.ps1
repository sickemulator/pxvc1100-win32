param(
    [string]$LmStudioBackends = "$env:USERPROFILE\.lmstudio\extensions\backends",
    [string]$LmStudioInternal = "$env:USERPROFILE\.lmstudio\.internal",
    [string]$BaseVersion      = "2.90.0",
    [string]$LlamaCppRoot     = $(if ($env:LLAMA_CPP_ROOT) { $env:LLAMA_CPP_ROOT } else { Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path "llama.cpp" }),
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$repoRoot  = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$plugDir   = $PSScriptRoot
$projInc   = Join-Path $repoRoot "include"
$projSrc   = Join-Path $repoRoot "src"
$spuElf    = Join-Path $repoRoot "spu\llama_matmul_q4.elf"
$ggmlInc   = Join-Path $LlamaCppRoot "ggml\include"
$ggmlSrc   = Join-Path $LlamaCppRoot "ggml\src"

if (-not (Get-Command g++ -ErrorAction SilentlyContinue) -and $env:MSYS2_ROOT) {
    $msysBin = Join-Path $env:MSYS2_ROOT "ucrt64\bin"
    if (Test-Path $msysBin) { $env:PATH = "$msysBin;$env:PATH" }
}
if (-not (Get-Command g++ -ErrorAction SilentlyContinue)) {
    throw "MSYS2 UCRT64 g++ not found in PATH. Add your MSYS2 ucrt64\bin directory to PATH (or set MSYS2_ROOT) first."
}
if (-not (Test-Path $ggmlInc) -or -not (Test-Path $ggmlSrc)) {
    throw "Matching llama.cpp source tree not found at '$LlamaCppRoot'. Pass -LlamaCppRoot <path>."
}
if (-not (Test-Path $spuElf)) {
    throw "Compiled SPU firmware not found at '$spuElf'. Build llama_matmul_q4.elf via spu-gcc first."
}

$backendsFull = [System.IO.Path]::GetFullPath($LmStudioBackends)
if (-not $backendsFull.EndsWith([System.IO.Path]::DirectorySeparatorChar)) {
    $backendsFull += [System.IO.Path]::DirectorySeparatorChar
}
$vkTemplate = [System.IO.Path]::GetFullPath((Join-Path $backendsFull "llama.cpp-win-x86_64-vulkan-avx2-$BaseVersion"))
$targetDir  = [System.IO.Path]::GetFullPath((Join-Path $backendsFull "llama.cpp-win-x86_64-spursengine-gpu-avx2-$BaseVersion"))

if (-not $vkTemplate.StartsWith($backendsFull, [System.StringComparison]::OrdinalIgnoreCase) -or
    -not $targetDir.StartsWith($backendsFull, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Resolved runtime path escapes '$backendsFull'. Check -BaseVersion '$BaseVersion'."
}
if (-not (Test-Path $vkTemplate)) {
    throw "Prerequisite Vulkan base runtime not found at '$vkTemplate'. Install 'Vulkan llama.cpp (Windows) v$BaseVersion' in LM Studio first."
}

Write-Host "[1/5] Checking for running LM Studio / llama-server processes..."
$running = Get-Process -Name "LM Studio", "llmster", "llama-server" -ErrorAction SilentlyContinue
if ($running) {
    if (-not $Force) {
        $ans = Read-Host "Active processes detected ($($running.ProcessName -join ', ')). Stop them before updating? [y/N]"
        if ($ans -notin @("y", "Y")) { throw "Aborted by user. Close LM Studio or re-run with -Force." }
    }
    $running | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 800
}

Write-Host "[2/5] Preparing LM Studio runtime directory ($BaseVersion)..."
if (Test-Path $targetDir) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $backupDir = "$targetDir.bak-$stamp"
    Write-Host "Backing up existing runtime to: $backupDir" -ForegroundColor Yellow
    Move-Item -Path $targetDir -Destination $backupDir -Force
}
Copy-Item $vkTemplate $targetDir -Recurse
# Keep ggml-vulkan.dll so Vulkan0 + SpursEngine0 coexist for dual-GPU speculative decoding

Write-Host "[3/5] Compiling ggml-spursengine.dll and ggml_llamacpp.dll..."
& g++ -O2 -march=native -fopenmp -shared -std=c++20 `
    -static-libgcc -static-libstdc++ "-Wl,-Bstatic" -lwinpthread "-Wl,-Bdynamic" `
    -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_USE_SPURSENGINE `
    -I"$plugDir" -I"$projInc" -I"$ggmlInc" -I"$ggmlSrc" `
    "$plugDir\ggml-spursengine.cpp" `
    "$projSrc\ggml_spursengine.cpp" `
    "$targetDir\ggml-base.dll" `
    -lsetupapi `
    -o "$targetDir\ggml-spursengine.dll"
if ($LASTEXITCODE -ne 0) { throw "Failed to build ggml-spursengine.dll" }

& g++ -O2 -march=native -shared -std=c++20 -Wno-deprecated-declarations `
    -static-libgcc -static-libstdc++ "-Wl,-Bstatic" -lwinpthread "-Wl,-Bdynamic" `
    -DGGML_BACKEND_SHARED -DGGML_BACKEND_BUILD -DGGML_USE_CPU -DGGML_USE_VULKAN -DGGML_USE_SPURSENGINE `
    -I"$plugDir" -I"$ggmlInc" -I"$ggmlSrc" -I"$ggmlSrc\ggml-cpu" `
    "$ggmlSrc\ggml-backend-reg.cpp" `
    "$ggmlSrc\ggml-backend-dl.cpp" `
    "$targetDir\ggml-base.dll" `
    "$targetDir\ggml-cpu.dll" `
    "$targetDir\ggml-vulkan.dll" `
    "$targetDir\ggml-spursengine.dll" `
    -o "$targetDir\ggml_llamacpp.dll"
if ($LASTEXITCODE -ne 0) { throw "Failed to build ggml_llamacpp.dll" }

Copy-Item $spuElf (Join-Path $targetDir "llama_matmul_q4.elf") -Force
$winpthread = (Get-Command g++).Source | Split-Path -Parent | Join-Path -ChildPath "libwinpthread-1.dll"
if (Test-Path $winpthread) { Copy-Item $winpthread (Join-Path $targetDir "libwinpthread-1.dll") -Force }

Write-Host "[4/5] Writing UTF-8 (no BOM) LM Studio extension manifests..."
$manifest = Get-Content (Join-Path $targetDir "backend-manifest.json") -Raw | ConvertFrom-Json
$manifest.name = "llama.cpp-win-x86_64-spursengine-gpu-avx2"
$manifest.PSObject.Properties.Remove("gpu")
$manifest.PSObject.Properties.Remove("vendor_lib_package_names")
[System.IO.File]::WriteAllText((Join-Path $targetDir "backend-manifest.json"), ($manifest | ConvertTo-Json -Depth 5), $utf8NoBom)

$artifacts = @{
    schema_version = 1
    runtime_kind = "llama-server"
    executable_relative_path = "llama-server.exe"
    files = @(
        @{ relative_path = "ggml-base.dll"; executable = $false },
        @{ relative_path = "ggml-cpu.dll"; executable = $false },
        @{ relative_path = "ggml-vulkan.dll"; executable = $false },
        @{ relative_path = "ggml-spursengine.dll"; executable = $false },
        @{ relative_path = "ggml_llamacpp.dll"; executable = $false },
        @{ relative_path = "libwinpthread-1.dll"; executable = $false },
        @{ relative_path = "llama_matmul_q4.elf"; executable = $false },
        @{ relative_path = "llama-common.dll"; executable = $false },
        @{ relative_path = "llama-server-impl.dll"; executable = $false },
        @{ relative_path = "llama-server.exe"; executable = $true },
        @{ relative_path = "llama.dll"; executable = $false },
        @{ relative_path = "mtmd.dll"; executable = $false }
    )
}
[System.IO.File]::WriteAllText((Join-Path $targetDir "engine-protocol-server-artifacts.json"), ($artifacts | ConvertTo-Json -Depth 4), $utf8NoBom)

$dispPath = Join-Path $targetDir "display-data.json"
$disp = (Get-Content $dispPath -Raw).Replace('"Vulkan llama.cpp (Windows)"', '"SpursEngine llama.cpp (Windows)"').Replace('"Vulkan accelerated llama.cpp engine"', '"Leadtek WinFast PxVC1100 (Toshiba SpursEngine SE1000, 4x SPE)"')
[System.IO.File]::WriteAllText($dispPath, $disp, $utf8NoBom)

$prefsFile = Join-Path $LmStudioInternal "backend-preferences-v2.json"
if (Test-Path $prefsFile) {
    $prefs = Get-Content $prefsFile -Raw | ConvertFrom-Json
    $prefs.formatDefaults.gguf = "llama.cpp-win-x86_64-spursengine-gpu-avx2"
    $prefs.versions | Add-Member -NotePropertyName "llama.cpp-win-x86_64-spursengine-gpu-avx2" -NotePropertyValue $BaseVersion -Force
    [System.IO.File]::WriteAllText($prefsFile, ($prefs | ConvertTo-Json -Depth 5), $utf8NoBom)
}

Write-Host "[5/5] Verifying device discovery via llama-server.exe --list-devices..."
& (Join-Path $targetDir "llama-server.exe") --list-devices