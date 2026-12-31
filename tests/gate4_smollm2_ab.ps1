param([string]$OutJson = "build\gate4_result.json")
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$rtDir = "$env:USERPROFILE\.lmstudio\extensions\backends\llama.cpp-win-x86_64-spursengine-gpu-avx2-2.90.0"
$srvExe = Join-Path $rtDir "llama-server.exe"
$model = "$env:USERPROFILE\.lmstudio\models\amai-gsu\SmolLM2-135M-Instruct-Q4_0-GGUF\smollm2-135m-instruct-q4_0.gguf"
if (-not (Test-Path $model)) { $model = Join-Path $repo "models\SmolLM-135M-Q4_0.gguf" }
function Write-Rec($res, $reason, $cases) {
    $rec = [ordered]@{ gate=4; test="gate4_smollm2_ab"; result=$res; reason=$reason; commit=(git -C $repo rev-parse --short HEAD 2>$null); dirty=[bool](git -C $repo status --porcelain 2>$null); elf_sha256=(Get-FileHash (Join-Path $repo "spu\llama_matmul_q4.elf")).Hash.ToLower(); dll_sha256=(Get-FileHash (Join-Path $rtDir "ggml-spursengine.dll")).Hash.ToLower(); model_sha256=(Get-FileHash $model).Hash.ToLower(); cases=$cases }
    [IO.File]::WriteAllText((Join-Path $repo $OutJson), ($rec | ConvertTo-Json -Depth 5), [System.Text.UTF8Encoding]::new($false))
    if ($res -eq "PASS") { Write-Host "GATE 4: PASS" } elseif ($res -eq "NOT RUN") { Write-Host "GATE 4: NOT RUN ($reason)" } else { Write-Host "GATE 4: FAIL ($reason)"; exit 1 }
}
if (-not (Test-Path $srvExe) -or -not (Test-Path $model)) { Write-Rec "NOT RUN" "missing runtime or model" @(); exit 0 }
$devs = (cmd /c "`"$srvExe`" --list-devices 2>&1") | Out-String
if ($devs -notmatch "SpursEngine0") { Write-Rec "NOT RUN" "SpursEngine0 not detected" @(); exit 0 }

$port = 18085; $uri = "http" + "://127.0.0.1" + ":$port"; $log = Join-Path $repo "build\gate4_diag.log"; $cases = @()
function Start-Srv($srvArgs, $diag) {
    if ($diag -and (Test-Path $diag)) { Remove-Item $diag -Force }
    $env:GGML_VK_DISABLE = "1"; $env:PXVC_SPURS_EXTRA_OPS = "1"; $env:PXVC_SPURS_PROF_EVERY = "100"
    if ($diag) { $env:PXVC_SPURS_DIAG_LOG = $diag } else { Remove-Item Env:\PXVC_SPURS_DIAG_LOG -ErrorAction SilentlyContinue }
    $p = Start-Process $srvExe -ArgumentList $srvArgs -WorkingDirectory $rtDir -PassThru -WindowStyle Hidden
    for ($w = 0; $w -lt 40 -and -not $p.HasExited; $w++) { Start-Sleep -Milliseconds 400; try { if ((Invoke-RestMethod "$uri/health").status -eq "ok") { return $p } } catch {} }
    throw "server failed to start"
}
try {
    # 1. CPU reference logprobs & output
    $p = Start-Srv "-m `"$model`" -ngl 0 -c 512 --port $port" $null
    $body = '{"prompt":"Once upon a time, in a quiet forest, a wise old owl","max_tokens":16,"temperature":0.0,"seed":42,"n_probs":2}'
    $rCpu = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $body
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue

    # 2. SpursEngine0 default batch + fusion hit check + 3 latency repeats
    $p = Start-Srv "-m `"$model`" -dev SpursEngine0 -fit off -ngl 99 -nkvo -fa off -c 512 --port $port" $log
    $rSpu = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $body
    $lat = @(); for ($rep = 0; $rep -lt 3; $rep++) { $rr = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body '{"prompt":"Explain PCIe DMA:","max_tokens":24,"temperature":0.0,"seed":42}'; $lat += [double]$rr.timings.predicted_per_second }
    # Prompt lengths {1, 2, 5, 7, 33}
    foreach ($pr in @("Hi", "Hello world", "In a quiet green forest", "Once upon a time in a forest", "Write a clear technical summary of how a PCIe DMA engine moves blocks between host memory and device XDR DRAM without CPU intervention today:")) {
        $rp = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body ((@{prompt=$pr; max_tokens=4; temperature=0.0; seed=42} | ConvertTo-Json -Compress))
        if ($rp.choices[0].text.Length -eq 0) { throw "empty output for prompt '$pr'" }
    }
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue

    # 3. Ubatch invariance (-b 32 -ub 32 vs default)
    $p = Start-Srv "-m `"$model`" -dev SpursEngine0 -fit off -ngl 99 -nkvo -fa off -c 512 -b 32 -ub 32 --port $port" $null
    $rUb = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $body
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue

    $profLine = (Get-Content $log | Select-String "\[prof" | Select-Object -Last 1).ToString()
    if ($profLine -notmatch "layer5=([1-9][0-9]*)") { Write-Rec "FAIL" "layer5 fusion hits == 0 ($profLine)" $cases; exit 1 }
    $cpuTok0 = $rCpu.choices[0].logprobs.content[0]; $spuTok0 = $rSpu.choices[0].logprobs.content[0]; $ubTok0 = $rUb.choices[0].logprobs.content[0]
    $margin = [double]$cpuTok0.top_logprobs[0].logprob - [double]$cpuTok0.top_logprobs[1].logprob
    $ubDiff = [math]::Abs([double]$spuTok0.logprob - [double]$ubTok0.logprob)
    if ($cpuTok0.token -ne $spuTok0.token -or $ubDiff -gt 1e-3) { Write-Rec "FAIL" "parity/ubatch mismatch cpu=$($cpuTok0.token) spu=$($spuTok0.token) ubDiff=$ubDiff" $cases; exit 1 }
    $sorted = $lat | Sort-Object
    $cases += [ordered]@{ name="smollm2_135m_ab"; result="PASS"; top1=$spuTok0.token; ref_margin=[math]::Round($margin,4); ubatch_lp_diff=[math]::Round($ubDiff,6); prof=$profLine; median_tok_s=[math]::Round($sorted[1],2); spread_tok_s="$([math]::Round($sorted[0],2))-$([math]::Round($sorted[2],2))" }
    Write-Rec "PASS" "" $cases
} finally {
    Stop-Process -Name llama-server -Force -ErrorAction SilentlyContinue
    Remove-Item Env:\GGML_VK_DISABLE,Env:\PXVC_SPURS_EXTRA_OPS,Env:\PXVC_SPURS_PROF_EVERY,Env:\PXVC_SPURS_DIAG_LOG -ErrorAction SilentlyContinue
}
