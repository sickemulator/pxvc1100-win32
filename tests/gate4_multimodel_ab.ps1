param([string]$OutJson = "build\gate4_result.json", [switch]$RecordBaseline, [switch]$Quick)
$ErrorActionPreference = "Stop"; $repo = Split-Path -Parent $PSScriptRoot
$rtDir = "$env:USERPROFILE\.lmstudio\extensions\backends\llama.cpp-win-x86_64-spursengine-gpu-avx2-2.90.0"
$srvExe = Join-Path $rtDir "llama-server.exe"; $rtElf = Join-Path $rtDir "llama_matmul_q4.elf"
$mQ4 = "$env:USERPROFILE\.lmstudio\models\amai-gsu\SmolLM2-135M-Instruct-Q4_0-GGUF\smollm2-135m-instruct-q4_0.gguf"
$mK4 = Join-Path $repo "models\SmolLM2-135M-Instruct-Q4_K_M.gguf"
$m360Q4 = Join-Path $repo "models\smollm2-360m-instruct-q4_0.gguf"; $m360K4 = Join-Path $repo "models\smollm2-360m-instruct-q4_k_m.gguf"
$qwenHit = Get-ChildItem "$env:USERPROFILE\.lmstudio\models", (Join-Path $repo "models") -Recurse -Filter "Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf" -ErrorAction SilentlyContinue | Select-Object -First 1; $mQwen05 = if ($qwenHit) { $qwenHit.FullName } else { Join-Path $repo "models\Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf" }
$baseDir = Join-Path $repo "tests\baselines"; New-Item -ItemType Directory -Force -Path $baseDir | Out-Null
$baseFile = Join-Path $baseDir "gate4_latency.csv"
function Get-Median($a) { $s=@($a|Sort-Object); $m=[int][math]::Floor($s.Count/2); if ($s.Count%2) {$s[$m]} else {($s[$m-1]+$s[$m])/2} }
function Measure-Decode($uri,$reps=7,$n=32) {
  $w='{"prompt":"Explain PCIe DMA:","max_tokens":8,"temperature":0.0,"seed":42}'
  $null=Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $w
  $b=(@{prompt="Explain PCIe DMA:";max_tokens=$n;temperature=0.0;seed=42}|ConvertTo-Json -Compress)
  $v=@(); for($i=0;$i -lt $reps;$i++){ $v+=[double](Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $b).timings.predicted_per_second }
  return $v
}
function Test-Latency($key,$med,$file,$record) {
  if ($record) { [pscustomobject]@{key=$key;med=[math]::Round($med,4)}|Export-Csv $file -Append -NoTypeInformation; return "RECORDED" }
  $h=@(); if (Test-Path $file) { $h=@(Import-Csv $file|Where-Object key -eq $key|ForEach-Object {[double]$_.med}) }
  if ($h.Count -lt 5) { return "NOT RUN" }
  $b=Get-Median $h; $mad=Get-Median ($h|ForEach-Object {[math]::Abs($_-$b)})
  $k=[math]::Max(0.07, 3*1.4826*$mad/$b)
  if ($med -lt $b*(1-$k)) { "FAIL" } elseif ($med -lt $b*(1-$k/2)) { "WARN" } else { "PASS" }
}
# Quick tier decodes ~1/7 of the tokens of the full tier, so absolute counter floors scale down. Zero/exclusivity rules do not scale.
$qscale = if ($Quick) { 0.1 } else { 1.0 }
function Read-LastProf($file) {
  try { $fs = [IO.File]::Open($file, 'Open', 'Read', 'ReadWrite'); $sr = New-Object IO.StreamReader($fs); $t = $sr.ReadToEnd(); $sr.Close(); $fs.Close() } catch { return $null }
  $m = @($t -split "`r?`n" | Where-Object { $_ -match "\[prof" }); if ($m.Count) { return $m[-1] } else { return $null }
}
function Test-Routing($c, $prof, $scale) {
  $g = { param($n) if ($prof -match "$n=([0-9]+)") { [int]$Matches[1] } else { 0 } }
  $l5 = & $g "layer5"; $f5 = & $g "fused5"; $ba = & $g "batch"; $po = & $g "perop"
  $f = { param($v) [int][math]::Ceiling($v * $scale) }
  if ($c.exp -eq "layer5" -and $l5 -lt (& $f 480)) { return "expected layer5>=$(& $f 480): $prof" }
  if ($c.exp -eq "fused5" -and $f5 -lt (& $f 480)) { return "expected fused5>=$(& $f 480): $prof" }
  if ($c.minBatch -and $ba -lt (& $f $c.minBatch)) { return "expected batch>=$(& $f $c.minBatch): $prof" }
  if ($c.exp -eq "perop" -and ($po -le 0 -or $f5 -ne 0 -or $l5 -ne 0)) { return "expected perop>0 and fused5=0: $prof" }
  if ($c.exp -eq "zero" -and ($po -ne 0 -or $f5 -ne 0)) { return "expected perop=0 and fused5=0: $prof" }
  return $null
}
function Write-Rec($res, $reason, $cases) {
  $elfSha = if (Test-Path $rtElf) { (Get-FileHash $rtElf).Hash.ToLower() } else { "" }
  $rec = [ordered]@{ gate=4; test="gate4_multimodel_ab"; tier=$(if ($Quick) { "quick" } else { "full" }); result=$res; reason=$reason; commit=(git -C $repo rev-parse --short HEAD 2>$null); dirty=[bool](git -C $repo status --porcelain 2>$null); runtime_elf_sha256=$elfSha; dll_sha256=$(if (Test-Path "$rtDir\ggml-spursengine.dll") { (Get-FileHash "$rtDir\ggml-spursengine.dll").Hash.ToLower() } else { "" }); cases=$cases }
  [IO.File]::WriteAllText((Join-Path $repo $OutJson), ($rec | ConvertTo-Json -Depth 6), [System.Text.UTF8Encoding]::new($false))
  if ($res -eq "PASS") { Write-Host "GATE 4: PASS" } elseif ($res -eq "NOT RUN") { Write-Host "GATE 4: NOT RUN ($reason)" } else { Write-Host "GATE 4: FAIL ($reason)"; exit 1 }
}
if (-not (Test-Path $srvExe) -or -not (Test-Path $rtElf) -or -not (Test-Path $mQ4) -or -not (Test-Path $mK4)) { Write-Rec "NOT RUN" "missing runtime, ELF, or models" @(); exit 0 }
if (((cmd /c "`"$srvExe`" --list-devices 2>&1") | Out-String) -notmatch "SpursEngine0") { Write-Rec "NOT RUN" "SpursEngine0 not detected" @(); exit 0 }
$elf8 = (Get-FileHash $rtElf).Hash.ToLower().Substring(0,8)
$port = 18085; $uri = "http" + "://127.0.0.1" + ":$port"; $log = Join-Path $repo "build\gate4_diag.log"; $cases = @(); $missing = @(); $anyLatNotRun = $false
$prompts5 = @("Hi", "Hello world", "In a quiet green forest", "Once upon a time in a forest", "Write a clear technical summary of how a PCIe DMA engine moves blocks between host memory and device XDR DRAM without CPU intervention today:")
function Start-Srv($srvArgs, $extraOps, $requant, $diag) {
  if ($diag -and (Test-Path $diag)) { Remove-Item $diag -Force }
  $env:GGML_VK_DISABLE = "1"; $env:PXVC_SPURS_EXTRA_OPS = $extraOps; $env:PXVC_SPURS_REQUANT = $requant; $env:PXVC_SPURS_PROF_EVERY = "10"
  if ($diag) { $env:PXVC_SPURS_DIAG_LOG = $diag } else { Remove-Item Env:\PXVC_SPURS_DIAG_LOG -ErrorAction SilentlyContinue }
  $p = Start-Process $srvExe -ArgumentList $srvArgs -WorkingDirectory $rtDir -PassThru -WindowStyle Hidden
  for ($w = 0; $w -lt 45 -and -not $p.HasExited; $w++) { Start-Sleep -Milliseconds 400; try { if ((Invoke-RestMethod "$uri/health").status -eq "ok") { return $p } } catch {} }
  throw "server failed to start ($srvArgs)"
}
try {
  $cfgs = @(
    @{name="q4_0_eo0";              path=$mQ4;    ngl=99; eo="0"; req="1"; exp="fused5"; maxLp=0.08; minDiv=6; minP5=3; checkUb=$false; gateLat=$true},
    @{name="q4_0_eo1";              path=$mQ4;    ngl=99; eo="1"; req="1"; exp="layer5"; maxLp=0.08; minDiv=6; minP5=3; checkUb=$true;  gateLat=$true},
    @{name="q4_k_m_req0_eo1";       path=$mK4;    ngl=99; eo="1"; req="0"; exp="perop";  maxLp=0.05; minDiv=3; minP5=2; checkUb=$false; gateLat=$true},
    @{name="q4_k_m_req1_eo0";       path=$mK4;    ngl=99; eo="0"; req="1"; exp="fused5"; maxLp=1.80; minDiv=1; minP5=0; checkUb=$false; gateLat=$true},
    @{name="q4_k_m_req1_eo1";       path=$mK4;    ngl=99; eo="1"; req="1"; exp="layer5"; maxLp=1.80; minDiv=1; minP5=0; checkUb=$true;  gateLat=$true},
    @{name="q4_0_360m_ngl10";       path=$m360Q4; ngl=10; eo="1"; req="1"; exp="fused5";  maxLp=0.006;minDiv=12;minP5=4; checkUb=$false; gateLat=$false},
    @{name="q4_k_m_360m_req0_ngl10";path=$m360K4; ngl=10; eo="1"; req="0"; exp="perop";  maxLp=0.030;minDiv=2; minP5=4; checkUb=$false; gateLat=$false},
    @{name="qwen25_05b_ngl8";       path=$mQwen05;ngl=8;  eo="1"; req="1"; exp="fused5"; minBatch=500; maxLp=1.80; minDiv=0; minP5=0; checkUb=$false; gateLat=$false; smoke=$true}
  )
  $cpuCache = @{}; $modelHashCache = @{}
  foreach ($c in $cfgs) {
    $sw = [Diagnostics.Stopwatch]::StartNew(); $tm = [ordered]@{}
    $mp = $c.path; if (-not (Test-Path $mp)) { $missing += $c.name; continue }; if (-not $modelHashCache.ContainsKey($mp)) { $modelHashCache[$mp] = (Get-FileHash $mp).Hash.ToLower() }
    $b16 = '{"prompt":"Once upon a time, in a quiet forest, a wise old owl","max_tokens":16,"temperature":0.0,"seed":42,"n_probs":2}'
    if (-not $cpuCache.ContainsKey($mp)) {
      $p = Start-Srv "-m `"$mp`" -ngl 0 -c 512 --port $port" "0" "1" $null
      $rc = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $b16
      $p5 = @(); foreach ($pr in $prompts5) { $p5 += (Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body ((@{prompt=$pr; max_tokens=4; temperature=0.0; seed=42} | ConvertTo-Json -Compress))).choices[0].text }
      Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; $cpuCache[$mp] = @{ r=$rc; p5=$p5 }
    }
    $rCpu = $cpuCache[$mp].r; $cpuP5 = $cpuCache[$mp].p5; $tm.cpu_ref_s = [math]::Round($sw.Elapsed.TotalSeconds,1); $sw.Restart()
    $p = Start-Srv "-m `"$mp`" -np 1 -dev SpursEngine0 -fit off -ngl $($c.ngl) -nkvo -fa off -c 512 --port $port" $c.eo $c.req $log
    $rSpu = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $b16
    $p5Match = 0; for ($pi = 0; $pi -lt 5; $pi++) { $spT = (Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body ((@{prompt=$prompts5[$pi]; max_tokens=4; temperature=0.0; seed=42} | ConvertTo-Json -Compress))).choices[0].text; if ($spT -eq $cpuP5[$pi]) { $p5Match++ } }
    $tm.spu_parity_s = [math]::Round($sw.Elapsed.TotalSeconds,1); $sw.Restart()
    # Fail fast: judge parity and routing before spending the 7x32-token latency runs.
    $cToks = $rCpu.choices[0].logprobs.content; $sToks = $rSpu.choices[0].logprobs.content
    $firstDiv = 16; for ($k = 0; $k -lt 16; $k++) { if ($cToks[$k].token -ne $sToks[$k].token) { $firstDiv = $k; break } }
    $lpDelta = [math]::Abs([double]$cToks[0].logprob - [double]$sToks[0].logprob)
    if (($c.minDiv -gt 0 -and $cToks[0].token -ne $sToks[0].token) -or $lpDelta -gt $c.maxLp -or $firstDiv -lt $c.minDiv -or $p5Match -lt $c.minP5) {
      Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
      Write-Rec "FAIL" "$($c.name) parity fail lpDelta=$lpDelta firstDiv=$firstDiv p5=$p5Match/5" $cases; exit 1
    }
    $early = Read-LastProf $log
    if ($early) { $why = Test-Routing $c $early 0.1; if ($why) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; Write-Rec "FAIL" "$($c.name) $why" $cases; exit 1 } }
    $lat = @(); if (-not $Quick) { $lat = Measure-Decode $uri }
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    $tm.latency_s = [math]::Round($sw.Elapsed.TotalSeconds,1); $sw.Restart()

    $lastProf = Read-LastProf $log
    if (-not $lastProf) { Write-Rec "FAIL" "$($c.name) missing [prof] output" $cases; exit 1 }
    $l5 = if ($lastProf -match "layer5=([0-9]+)") { [int]$Matches[1] } else { 0 }
    $f5 = if ($lastProf -match "fused5=([0-9]+)") { [int]$Matches[1] } else { 0 }
    $ba = if ($lastProf -match "batch=([0-9]+)")  { [int]$Matches[1] } else { 0 }
    $q3 = if ($lastProf -match "qkv3=([0-9]+)")   { [int]$Matches[1] } else { 0 }
    $po = if ($lastProf -match "perop=([0-9]+)")  { [int]$Matches[1] } else { 0 }
    $why = Test-Routing $c $lastProf $qscale; if ($why) { Write-Rec "FAIL" "$($c.name) $why" $cases; exit 1 }

    $ubDiff = -1.0
    if ($c.checkUb) {
      $p = Start-Srv "-m `"$mp`" --no-warmup -np 1 -dev SpursEngine0 -fit off -ngl $($c.ngl) -nkvo -fa off -c 512 -b 2 -ub 2 --port $port" $c.eo $c.req $null
      $rUb = Invoke-RestMethod "$uri/v1/completions" -Method Post -ContentType "application/json" -Body $b16
      Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
      $ubDiff = [math]::Abs([double]$sToks[0].logprob - [double]$rUb.choices[0].logprobs.content[0].logprob)
      if ($sToks[0].token -ne $rUb.choices[0].logprobs.content[0].token -or $ubDiff -gt 1e-3) { Write-Rec "FAIL" "$($c.name) ubatch invariance fail ubDiff=$ubDiff" $cases; exit 1 }
    }
    $tm.ubatch_s = [math]::Round($sw.Elapsed.TotalSeconds,1)
    $med = 0.0; $sorted = @(0.0); if ($lat.Count) { $med = Get-Median $lat; $sorted = $lat | Sort-Object }
    $latRes = if ($Quick) { "SKIP (quick)" } elseif ($c.gateLat) { Test-Latency "$($c.name)|$elf8" $med $baseFile $RecordBaseline } else { "SKIP" }
    if ($latRes -eq "FAIL") { Write-Rec "FAIL" "$($c.name) latency regression: $med tok/s" $cases; exit 1 }
    if ($latRes -eq "WARN") { Write-Warning "$($c.name) latency warning: $med tok/s" }
    if ($latRes -eq "NOT RUN") { $anyLatNotRun = $true }
    $cases += [ordered]@{ name=$c.name; model_file=([IO.Path]::GetFileName($mp)); model_sha256=$modelHashCache[$mp]; smoke_only=[bool]$c.smoke; ngl=$c.ngl; extra_ops=$c.eo; requant=$c.req; result="PASS"; top1=$sToks[0].token; first_div=$firstDiv; tok0_lp_delta=[math]::Round($lpDelta,4); prompts5_exact="$p5Match/5"; ubatch_lp_diff=[math]::Round($ubDiff,6); layer5=$l5; fused5=$f5; batch=$ba; qkv3=$q3; perop=$po; median_tok_s=[math]::Round($med,2); spread_tok_s="$([math]::Round($sorted[0],2))-$([math]::Round($sorted[-1],2))"; latency_gate=$latRes; timing_s=$tm }
    Write-Host ("[case] {0}: PASS  cpu_ref={1}s parity={2}s latency={3}s ubatch={4}s" -f $c.name, $tm.cpu_ref_s, $tm.spu_parity_s, $tm.latency_s, $tm.ubatch_s)
  }
  if ($missing.Count) { Write-Rec "NOT RUN" "missing models: $($missing -join ', ')" $cases; exit 0 }
  if ($anyLatNotRun -and -not $Quick) { Write-Rec "NOT RUN" "fewer than 5 latency baseline samples for elf=$elf8 (run with -RecordBaseline)" $cases; exit 0 }
  Write-Rec "PASS" "" $cases
} finally {
  Stop-Process -Name llama-server -Force -ErrorAction SilentlyContinue
  Remove-Item Env:\GGML_VK_DISABLE,Env:\PXVC_SPURS_EXTRA_OPS,Env:\PXVC_SPURS_REQUANT,Env:\PXVC_SPURS_PROF_EVERY,Env:\PXVC_SPURS_DIAG_LOG -ErrorAction SilentlyContinue
}
