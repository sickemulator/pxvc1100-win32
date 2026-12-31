param([string]$OutJson = "build\gate4_result.json")
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$rtDir = "$env:USERPROFILE\.lmstudio\extensions\backends\llama.cpp-win-x86_64-spursengine-gpu-avx2-2.90.0"
$srvExe = Join-Path $rtDir "llama-server.exe"
$rtElf = Join-Path $rtDir "llama_matmul_q4.elf"
$mQ4 = "$env:USERPROFILE\.lmstudio\models\amai-gsu\SmolLM2-135M-Instruct-Q4_0-GGUF\smollm2-135m-instruct-q4_0.gguf"
$mK4 = Join-Path $repo "models\SmolLM2-135M-Instruct-Q4_K_M.gguf"
function Write-Rec($res, $reason, $cases) {
    $rec = [ordered]@{ gate=4; test="gate4_smollm2_ab"; result=$res; reason=$reason; commit=(git -C $repo rev-parse --short HEAD 2>$null); dirty=[bool](git -C $repo status --porcelain 2>$null); runtime_elf_sha256=$(if (Test-Path $rtElf) { (Get-FileHash $rtElf).Hash.ToLower() } else { "" }); dll_sha256=$(if (Test-Path "$rtDir\ggml-spursengine.dll") { (Get-FileHash "$rtDir\ggml-spursengine.dll").Hash.ToLower() } else { "" }); cases=$cases }
    [IO.File]::WriteAllText((Join-Path $repo $OutJson), ($rec | ConvertTo-Json -Depth 6), [System.Text.UTF8Encoding]::new($false))
    if ($res -eq "PASS") { Write-Host "GATE 4: PASS" } elseif ($res -eq "NOT RUN") { Write-Host "GATE 4: NOT RUN ($reason)" } else { Write-Host "GATE 4: FAIL ($reason)"; exit 1 }
}
if (-not (Test-Path $srvExe) -or -not (Test-Path $mQ4) -or -not (Test-Path $mK4)) { Write-Rec "NOT RUN" "missing runtime or Q4_0/Q4_K_M models" @(); exit 0 }
$devs = (cmd /c "`"$srvExe`" --list-devices 2>&1") | Out-String
if ($devs -notmatch "SpursEngine0") { Write-Rec "NOT RUN" "SpursEngine0 not detected" @(); exit 0 }

$port = 18085; $uri = "http" + "://127.0.0.1" + ":$port"; $log = Join-Path $repo "build\gate4_diag.log"; $cases = @()
$prompts5 = @("Hi", "Hello world", "In a quiet green forest", "Once upon a time in a forest", "Write a clear technical summary of how a PCIe DMA engine moves blocks between host memory and device XDR DRAM without CPU intervention today:")
function Start-Srv($srvArgs, $extraOps, $diag) {
    if ($diag -and (Test-Path $diag)) { Remove-Item $diag -Force }
    $env:GGML_VK_DISABLE = "1"; $env:PXVC_SPURS_EXTRA_OPS = $extraOps; $env:PXVC_SPURS_PROF_EVERY = "10"
    if ($diag) { $env:PXVC_SPURS_DIAG_LOG = $diag } else { Remove-Item Env:\PXVC_SPURS_DIAG_LOG -ErrorAction SilentlyContinue }
    $p = Start-Process $srvExe -ArgumentList $srvArgs -WorkingDirectory $rtDir -PassThru -WindowStyle Hidden
    for ($w = 0; $w -lt 40 -and -not $p.HasExited; $w++) { Start-Sleep -Milliseconds 400; try { if ((Invoke-RestMethod "$uri/health").status -eq "ok") { return $p } } catch {} }
    throw "server failed to start ($srvArgs)"
}
try {
    foreach ($mc in @( @{tag="q4_0"; path=$mQ4; maxLpDelta=0.35}, @{tag="q4_k_m"; path=$mK4; maxLpDelta=1.25} )) {
        $mp = $mc.path; $mSha = (Get-FileHash $mp).Hash.ToLower()
        $p = Start-Srv "-m `"$mp`" -ngl 0 -c 512 --port $port" "0" $null
        $body16 = '{"prompt":"Once upon a time, in a quiet forest, a wise old owl","max_tokens":16,"temperature":0.0,"seed":42,"n_probs":2}'
        $rCpu = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $body16
        $cpuP5 = @(); foreach ($pr in $prompts5) { $cpuP5 += (Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body ((@{prompt=$pr; max_tokens=4; temperature=0.0; seed=42} | ConvertTo-Json -Compress))).choices[0].text }
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue

        foreach ($eo in @("0", "1")) {
            $p = Start-Srv "-m `"$mp`" -dev SpursEngine0 -fit off -ngl 99 -nkvo -fa off -c 512 --port $port" $eo $log
            $rSpu = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $body16
            $p5Match = 0; for ($pi = 0; $pi -lt 5; $pi++) { $spT = (Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body ((@{prompt=$prompts5[$pi]; max_tokens=4; temperature=0.0; seed=42} | ConvertTo-Json -Compress))).choices[0].text; if ($spT -eq $cpuP5[$pi]) { $p5Match++ } }
            $lat = @(); for ($rep = 0; $rep -lt 3; $rep++) { $rr = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body '{"prompt":"Explain PCIe DMA:","max_tokens":16,"temperature":0.0,"seed":42}'; $lat += [double]$rr.timings.predicted_per_second }
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue

            $profLines = Get-Content $log | Select-String "\[prof"
            $lastProf = ($profLines | Select-Object -Last 1).ToString()
            $l5Hits = if ($lastProf -match "layer5=([0-9]+)") { [int]$Matches[1] } else { 0 }
            $f5Hits = if ($lastProf -match "fused5=([0-9]+)") { [int]$Matches[1] } else { 0 }
            $activeHits = if ($eo -eq "1") { $l5Hits } else { $f5Hits }
            if ($activeHits -lt (30 * 16)) { Write-Rec "FAIL" "$($mc.tag) eo=$eo insufficient fusion hits ($activeHits < 480): $lastProf" $cases; exit 1 }

            $cToks = $rCpu.choices[0].logprobs.content; $sToks = $rSpu.choices[0].logprobs.content
            $firstDiv = -1; for ($k = 0; $k -lt 16; $k++) { if ($cToks[$k].token -ne $sToks[$k].token) { $firstDiv = $k; break } }
            $margin = [double]$cToks[0].top_logprobs[0].logprob - [double]$cToks[0].top_logprobs[1].logprob
            $lpDelta = [math]::Abs([double]$cToks[0].logprob - [double]$sToks[0].logprob)
            if ($cToks[0].token -ne $sToks[0].token -or $lpDelta -gt $mc.maxLpDelta) { Write-Rec "FAIL" "$($mc.tag) eo=$eo parity fail tok0=$($sToks[0].token) lpDelta=$lpDelta" $cases; exit 1 }

            $ubDiff = -1.0
            if ($eo -eq "1") {
                $ubBody = '{"prompt":"Once upon a time, in a quiet ancient forest filled with tall pine trees and moss-covered stones, a wise old owl sat perched on a branch watching the moon rise slowly over the valley below and","max_tokens":4,"temperature":0.0,"seed":42,"n_probs":1}'
                $p = Start-Srv "-m `"$mp`" -dev SpursEngine0 -fit off -ngl 99 -nkvo -fa off -c 512 --port $port" "1" $null
                $rDef = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $ubBody
                Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                $p = Start-Srv "-m `"$mp`" -dev SpursEngine0 -fit off -ngl 99 -nkvo -fa off -c 512 -b 32 -ub 32 --port $port" "1" $null
                $rUb = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $ubBody
                Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                $ubDiff = [math]::Abs([double]$rDef.choices[0].logprobs.content[0].logprob - [double]$rUb.choices[0].logprobs.content[0].logprob)
                if ($rDef.choices[0].logprobs.content[0].token -ne $rUb.choices[0].logprobs.content[0].token -or $ubDiff -gt 1e-3) { Write-Rec "FAIL" "$($mc.tag) 48-tok -b 32 -ub 32 invariance fail ubDiff=$ubDiff" $cases; exit 1 }
            }
            $sorted = $lat | Sort-Object
            $cases += [ordered]@{ name="$($mc.tag)_eo$eo"; model_sha256=$mSha; extra_ops=$eo; result="PASS"; top1=$sToks[0].token; first_div=$firstDiv; ref_margin=[math]::Round($margin,4); tok0_lp_delta=[math]::Round($lpDelta,4); prompts5_exact="$p5Match/5"; ubatch_1x1_lp_diff=[math]::Round($ubDiff,6); layer5_hits=$l5Hits; median_tok_s=[math]::Round($sorted[1],2); spread_tok_s="$([math]::Round($sorted[0],2))-$([math]::Round($sorted[2],2))" }
        }
    }
    Write-Rec "PASS" "" $cases
} finally {
    Stop-Process -Name llama-server -Force -ErrorAction SilentlyContinue
    Remove-Item Env:\GGML_VK_DISABLE,Env:\PXVC_SPURS_EXTRA_OPS,Env:\PXVC_SPURS_PROF_EVERY,Env:\PXVC_SPURS_DIAG_LOG -ErrorAction SilentlyContinue
}
