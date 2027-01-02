param([switch]$SkipHardware, [switch]$RecordBaseline, [switch]$Quick)
$ErrorActionPreference = "Stop"; $repo = Split-Path -Parent $PSScriptRoot; Set-Location $repo
$b = Join-Path $repo "build"; New-Item -ItemType Directory -Force -Path $b | Out-Null
$procs = Get-Process -Name pxvc_server,llama-server,pxvc_tray -ErrorAction SilentlyContinue
if ($procs) { Write-Host "[cleanup] stopping: $($procs.ProcessName -join ', ')"; $procs | Stop-Process -Force -ErrorAction SilentlyContinue }
$anyFail = $false; $anyNotRun = $false; $records = @()
$commit = (git -C $repo rev-parse --short HEAD 2>$null); $dirty = [bool](git -C $repo status --porcelain 2>$null)
$elfSha = if (Test-Path "$repo\spu\llama_matmul_q4.elf") { (Get-FileHash "$repo\spu\llama_matmul_q4.elf").Hash.ToLower() } else { "" }

function Run-Cpp($gate, $name, $cmdArgs) {
    $exe = Join-Path $b "$name.exe"
    $cOut = (cmd /c "g++ $cmdArgs -o `"$exe`" 2>&1") | Out-String
    if ($LASTEXITCODE -ne 0) { $script:anyFail = $true; Write-Host "GATE $gate ($name): FAIL (compile)"; Write-Host $cOut; return [ordered]@{ gate=$gate; test=$name; result="FAIL"; reason="compile error"; commit=$commit; dirty=$dirty; log=$cOut.Trim() } }
    if ($gate -ge 3 -and ($SkipHardware -or $script:anyFail)) {
        $why = if ($SkipHardware) { "-SkipHardware (compile OK)" } else { "earlier gate failed" }
        $script:anyNotRun = $true; Write-Host "GATE $gate ($name): NOT RUN ($why)"
        return [ordered]@{ gate=$gate; test=$name; result="NOT RUN"; reason=$why; commit=$commit; dirty=$dirty }
    }
    $out = (cmd /c "`"$exe`" 2>&1") | Out-String; $rc = $LASTEXITCODE
    if ($rc -eq 0) { Write-Host "GATE $gate ($name): PASS"; return [ordered]@{ gate=$gate; test=$name; result="PASS"; reason=""; commit=$commit; dirty=$dirty; elf_sha256=$elfSha; binary_sha256=(Get-FileHash $exe).Hash.ToLower(); log=$out.Trim() } }
    if ($rc -eq 77) { $script:anyNotRun = $true; Write-Host "GATE $gate ($name): NOT RUN ($($out.Trim()))"; return [ordered]@{ gate=$gate; test=$name; result="NOT RUN"; reason=$out.Trim(); commit=$commit; dirty=$dirty } }
    $script:anyFail = $true; Write-Host "GATE $gate ($name): FAIL"; Write-Host $out
    return [ordered]@{ gate=$gate; test=$name; result="FAIL"; reason="nonzero exit ($rc)"; commit=$commit; dirty=$dirty; log=$out.Trim() }
}
$records += Run-Cpp 1 "test_prof"                "-O2 -std=c++20 -I`"$repo\include`" `"$repo\tests\test_prof.cpp`""
$records += Run-Cpp 1 "test_requant_q4"          "-O2 -std=c++20 -I`"$repo\include`" `"$repo\tests\test_requant_q4.cpp`""
$records += Run-Cpp 1 "test_quant_layout_guards" "-O2 -std=c++20 -I`"$repo\include`" `"$repo\tests\test_quant_layout_guards.cpp`""
$records += Run-Cpp 1 "test_format_metadata"     "-O2 -march=native -fopenmp -std=c++20 -I`"$repo\include`" `"$repo\tests\test_format_metadata.cpp`" -lsetupapi"
$records += Run-Cpp 1 "test_qkv_batch"           "-O2 -std=c++20 -I`"$repo\include`" `"$repo\tests\test_qkv_batch.cpp`""
$records += Run-Cpp 1 "test_f5_skipwo"           "-O2 -std=c++20 -I`"$repo\spu`" `"$repo\tests\test_f5_skipwo.cpp`""
$records += Run-Cpp 2 "test_q4k_vec"             "-O2 -std=c++20 -I`"$repo\tests\mock_spu`" `"$repo\tests\test_q4k_vec.cpp`""
$records += Run-Cpp 3 "test_quant_golden"        "-O2 -march=native -fopenmp -std=c++20 -I`"$repo\include`" `"$repo\tests\test_quant_golden.cpp`" `"$repo\src\ggml_spursengine.cpp`" -lsetupapi"
$records += Run-Cpp 3 "test_f5_parity"           "-O2 -march=native -fopenmp -std=c++20 -I`"$repo\include`" `"$repo\tests\test_f5_parity.cpp`" `"$repo\src\ggml_spursengine.cpp`" -lsetupapi"

if ($SkipHardware -or $anyFail) {
    $why = if ($SkipHardware) { "-SkipHardware" } else { "earlier gate failed" }
    $anyNotRun = $true; Write-Host "GATE 4 (gate4_multimodel_ab): NOT RUN ($why)"
    $records += [ordered]@{ gate=4; test="gate4_multimodel_ab"; result="NOT RUN"; reason=$why; commit=$commit; dirty=$dirty }
} else {
    & "$repo\tests\gate4_multimodel_ab.ps1" -OutJson "build\gate4_result.json" -RecordBaseline:$RecordBaseline -Quick:$Quick
    if ($LASTEXITCODE -ne 0) { $anyFail = $true }
    if (Test-Path "$b\gate4_result.json") {
        $g4Rec = Get-Content "$b\gate4_result.json" -Raw | ConvertFrom-Json
        if ($g4Rec.result -eq "NOT RUN") { $anyNotRun = $true }
        if ($g4Rec.tier -eq "quick") { $anyNotRun = $true; Write-Host "[note] Gate 4 ran the quick tier (no latency gate): RELEASE-READY needs the full tier" }
        $records += $g4Rec
    }
}
[IO.File]::WriteAllText((Join-Path $b "gate_results.json"), ($records | ConvertTo-Json -Depth 6), [System.Text.UTF8Encoding]::new($false))
Write-Host "RELEASE-READY: $(if (-not $anyFail -and -not $anyNotRun) { 'YES' } else { 'NO' })"
if ($anyFail) { exit 1 }
