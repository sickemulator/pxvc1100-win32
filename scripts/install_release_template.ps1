param(
    [string]$LmStudioBackends = "$env:USERPROFILE\.lmstudio\extensions\backends",
    [string]$LmStudioInternal = "$env:USERPROFILE\.lmstudio\.internal",
    [string]$BaseVersion      = "2.90.0",
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$utf8NoBom    = [System.Text.UTF8Encoding]::new($false)
$resolvedRoot = [System.IO.Path]::GetFullPath($LmStudioBackends).TrimEnd('\') + '\'
$vkTemplate   = [System.IO.Path]::GetFullPath((Join-Path $resolvedRoot "llama.cpp-win-x86_64-vulkan-avx2-$BaseVersion"))
$targetDir    = [System.IO.Path]::GetFullPath((Join-Path $resolvedRoot "llama.cpp-win-x86_64-spursengine-gpu-avx2-$BaseVersion"))

if (-not $vkTemplate.StartsWith($resolvedRoot, [System.StringComparison]::OrdinalIgnoreCase) -or
    -not $targetDir.StartsWith($resolvedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Safety check failed: target path escapes '$LmStudioBackends'."
}
if (-not (Test-Path $vkTemplate)) {
    throw "Prerequisite missing: Vulkan llama.cpp v$BaseVersion not found at '$vkTemplate'. Install it in LM Studio first."
}

$running = Get-Process -Name "LM Studio", "llmster", "llama-server" -ErrorAction SilentlyContinue
if ($running) {
    if (-not $Force) {
        $ans = Read-Host "Active LM Studio / llama-server processes detected ($($running.Name -join ', ')). Stop them now? [y/N]"
        if ($ans -notin @('y', 'Y', 'yes', 'YES')) { throw "Aborted while LM Studio processes were running." }
    }
    $running | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 800
}

if (Test-Path $targetDir) {
    $backupDir = "${targetDir}.bak-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    if (-not $Force) {
        $ans = Read-Host "Existing runtime found at '$targetDir'. Back up to '$backupDir' and overwrite? [y/N]"
        if ($ans -notin @('y', 'Y', 'yes', 'YES')) { throw "Aborted to preserve existing runtime directory." }
    }
    Move-Item -Path $targetDir -Destination $backupDir -Force
}

Copy-Item $vkTemplate $targetDir -Recurse
Copy-Item (Join-Path $PSScriptRoot "lmstudio-extension\*") $targetDir -Force

$prefsFile = Join-Path $LmStudioInternal "backend-preferences-v2.json"
if (Test-Path $prefsFile) {
    $prefs = Get-Content $prefsFile -Raw | ConvertFrom-Json
    $prefs.formatDefaults.gguf = "llama.cpp-win-x86_64-spursengine-gpu-avx2"
    $prefs.versions | Add-Member -NotePropertyName "llama.cpp-win-x86_64-spursengine-gpu-avx2" -NotePropertyValue $BaseVersion -Force
    [System.IO.File]::WriteAllText($prefsFile, ($prefs | ConvertTo-Json -Depth 5), $utf8NoBom)
}
Write-Host "Installed dual-GPU Vulkan0 + SpursEngine0 runtime to: $targetDir"
