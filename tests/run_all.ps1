param([switch]$SkipHardware)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot; $b = Join-Path $repo "build"; New-Item -ItemType Directory -Force -Path $b | Out-Null
Stop-Process -Name pxvc_server,llama-server,pxvc_tray -Force -ErrorAction SilentlyContinue
$anyFail = $false; $records = @()
$commit = (git -C $repo rev-parse --short HEAD 2>$null); $dirty = [bool](git -C $repo status --porcelain 2>$null)
$elfSha = if (Test-Path "$repo\spu\llama_matmul_q4.elf") { (Get-FileHash "$repo\spu\llama_matmul_q4.elf").Hash.ToLower() } else { "" }

function Run-Cpp($gate, $name, $argsList) {
    $exe = Join-Path $b "$name.exe"
    & g++ @argsList -o $exe 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { $script:anyFail = $true; Write-Host "GATE $gate ($name): FAIL (compile)"; return [ordered]@{ gate=$gate; test=$name; result="FAIL"; reason="compile error"; commit=$commit; dirty=$dirty } }
    if ($gate -ge 3 -and $SkipHardware) { Write-Host "GATE $gate ($name): NOT RUN (-SkipHardware)"; return [ordered]@{ gate=$gate; test=$name; result="NOT RUN"; reason="-SkipHardware"; commit=$commit; dirty=$dirty } }
    $out = & $exe 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0) {
        Write-Host "GATE $gate ($name): PASS"
        return [ordered]@{ gate=$gate; test=$name; result="PASS"; reason=""; commit=$commit; dirty=$dirty; elf_sha256=$elfSha; binary_sha256=(Get-FileHash $exe).Hash.ToLower(); log=$out.Trim() }
    }
    $script:anyFail = $true; Write-Host "GATE $gate ($name): FAIL"; Write-Host $out
    return [ordered]@{ gate=$gate; test=$name; result="FAIL"; reason="nonzero exit ($LASTEXITCODE)"; commit=$commit; dirty=$dirty; log=$out.Trim() }
}

$records += Run-Cpp 1 "test_prof"                @("-O2","-std=c++20","-I$repo\include","$repo\tests\test_prof.cpp")
$records += Run-Cpp 1 "test_requant_q4"          @("-O2","-std=c++20","-I$repo\include","$repo\tests\test_requant_q4.cpp")
$records += Run-Cpp 1 "test_quant_layout_guards" @("-O2","-std=c++20","-I$repo\include","$repo\tests\test_quant_layout_guards.cpp")
$records += Run-Cpp 1 "test_format_metadata"     @("-O2","-march=native","-fopenmp","-std=c++20","-I$repo\include","$repo\tests\test_format_metadata.cpp","-lsetupapi")
$records += Run-Cpp 2 "test_q4k_vec"             @("-O2","-std=c++20","-I$repo\tests\mock_spu","$repo\tests\test_q4k_vec.cpp")
$records += Run-Cpp 3 "test_quant_golden"        @("-O2","-march=native","-fopenmp","-std=c++20","-I$repo\include","$repo\tests\test_quant_golden.cpp","$repo\src\ggml_spursengine.cpp","-lsetupapi")
$records += Run-Cpp 3 "test_f5_parity"           @("-O2","-march=native","-fopenmp","-std=c++20","-I$repo\include","$repo\tests\test_f5_parity.cpp","$repo\src\ggml_spursengine.cpp","-lsetupapi")

if ($SkipHardware -or $anyFail) {
    $why = if ($SkipHardware) { "-SkipHardware" } else { "earlier gate failed" }
    Write-Host "GATE 4 (gate4_smollm2_ab): NOT RUN ($why)"
    $records += [ordered]@{ gate=4; test="gate4_smollm2_ab"; result="NOT RUN"; reason=$why; commit=$commit; dirty=$dirty }
} else {
    & powershell -ExecutionPolicy Bypass -File "$repo\tests\gate4_smollm2_ab.ps1" -OutJson "build\gate4_result.json"
    if ($LASTEXITCODE -ne 0) { $anyFail = $true }
    if (Test-Path "$b\gate4_result.json") { $records += (Get-Content "$b\gate4_result.json" -Raw | ConvertFrom-Json) }
}
[IO.File]::WriteAllText((Join-Path $b "gate_results.json"), ($records | ConvertTo-Json -Depth 6), [System.Text.UTF8Encoding]::new($false))
if ($anyFail) { exit 1 }
