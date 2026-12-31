[CmdletBinding()]
param([string]$TrayExePath = ".\pxvc_tray.exe", [string]$TrayProcessName = "", [string]$GoldenExePath = ".\build\test_quant_golden.exe", [int]$IdleSeconds = 15, [int]$RampSeconds = 30, [int]$StaleSeconds = 15, [int]$CleanupSeconds = 15, [switch]$UseRealGolden, [switch]$LaunchTrayIfMissing)
Set-StrictMode -Version Latest; $ErrorActionPreference = "Stop"
Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class PxvcMsgWin32 { [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr FindWindowExW(IntPtr p, IntPtr a, string c, string t); public static IntPtr FindTray() { return FindWindowExW(new IntPtr(-3), IntPtr.Zero, "PxvcTrayMonitorClass", null); } }'
Add-Type -TypeDefinition @"
using System; using System.Runtime.InteropServices;
public static class PxvcSmokeWin32 {
    public static readonly IntPtr INVALID_HANDLE_VALUE = new IntPtr(-1);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)] public static extern IntPtr CreateFileMappingW(IntPtr h, IntPtr a, uint p, uint hi, uint lo, string n);
    [DllImport("kernel32.dll", SetLastError = true)] public static extern IntPtr MapViewOfFile(IntPtr h, uint acc, uint hi, uint lo, UIntPtr sz);
    [DllImport("kernel32.dll", SetLastError = true)] public static extern bool UnmapViewOfFile(IntPtr p);
    [DllImport("kernel32.dll", SetLastError = true)] public static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll")] public static extern ulong GetTickCount64();
    [DllImport("user32.dll", SetLastError = true)] public static extern bool OpenClipboard(IntPtr w);
    [DllImport("user32.dll", SetLastError = true)] public static extern bool CloseClipboard();
    [DllImport("user32.dll", SetLastError = true)] public static extern IntPtr GetClipboardData(uint f);
    [DllImport("kernel32.dll", SetLastError = true)] public static extern IntPtr GlobalLock(IntPtr m);
    [DllImport("kernel32.dll", SetLastError = true)] public static extern bool GlobalUnlock(IntPtr m);
    [DllImport("user32.dll", SetLastError = true, CharSet = CharSet.Unicode)] public static extern IntPtr FindWindowW(string c, string t); [DllImport("user32.dll", SetLastError = true, CharSet = CharSet.Unicode)] public static extern IntPtr FindWindowExW(IntPtr p, IntPtr a, string c, string t);
    [DllImport("user32.dll")] public static extern bool PostMessageW(IntPtr w, uint m, IntPtr wp, IntPtr lp);
    [DllImport("user32.dll", SetLastError = true)] public static extern uint GetGuiResources(IntPtr p, uint f);
}
"@

$IDM_TELEMETRY = 2002; $IDM_COPY_SNAP = 2003; if (-not $TrayProcessName) { $TrayProcessName = [IO.Path]::GetFileNameWithoutExtension($TrayExePath) }; $TELEMETRY_SIZE = [UIntPtr]::new(96); $MAGIC_SPU1 = [UInt32]0x53505531; $BUDGET_BYTES = [UInt64](94MB); $script:seqVal = [UInt64]0
function Write-TelemetrySnapshot([IntPtr]$View, [UInt32]$ActiveSpecs, [UInt32[]]$SpeLoad, [UInt64]$XdrUsedBytes, [UInt64]$TotalDispatches, [UInt64]$Fused5, [UInt64]$Layer5, [UInt64]$ActiveSpeUs, [double]$Gflops, [UInt64]$UpdateMs) {
    if ($View -eq [IntPtr]::Zero) { return }
    $script:seqVal += 2; $b = New-Object byte[] 96
    [BitConverter]::GetBytes($MAGIC_SPU1).CopyTo($b, 0); [BitConverter]::GetBytes($ActiveSpecs).CopyTo($b, 4)
    for ($i = 0; $i -lt 4; $i++) { [BitConverter]::GetBytes([UInt32][Math]::Min(100, $SpeLoad[$i])).CopyTo($b, 8 + ($i * 4)) }
    [BitConverter]::GetBytes($XdrUsedBytes).CopyTo($b, 24); [BitConverter]::GetBytes($BUDGET_BYTES).CopyTo($b, 32)
    [BitConverter]::GetBytes($TotalDispatches).CopyTo($b, 40); [BitConverter]::GetBytes($ActiveSpeUs).CopyTo($b, 48)
    [BitConverter]::GetBytes($UpdateMs).CopyTo($b, 56); [BitConverter]::GetBytes([double]$Gflops).CopyTo($b, 64)
    [BitConverter]::GetBytes($script:seqVal).CopyTo($b, 72); [BitConverter]::GetBytes($Fused5).CopyTo($b, 80); [BitConverter]::GetBytes($Layer5).CopyTo($b, 88)
    [System.Runtime.InteropServices.Marshal]::Copy($b, 0, $View, 96)
}
function Get-TrayGdiCount { $p = Get-Process -Name "pxvc_tray" -ErrorAction SilentlyContinue | Select-Object -First 1; if (-not $p) { return -1 }; return [int][PxvcSmokeWin32]::GetGuiResources($p.Handle, 0) }
function Get-ClipboardTextSafe {
    if (-not [PxvcSmokeWin32]::OpenClipboard([IntPtr]::Zero)) { return "" }
    try { $h = [PxvcSmokeWin32]::GetClipboardData(13); if ($h -eq [IntPtr]::Zero) { return "" }; $ptr = [PxvcSmokeWin32]::GlobalLock($h); if ($ptr -eq [IntPtr]::Zero) { return "" }; try { return [System.Runtime.InteropServices.Marshal]::PtrToStringUni($ptr) } finally { [void][PxvcSmokeWin32]::GlobalUnlock($h) } } finally { [void][PxvcSmokeWin32]::CloseClipboard() }
}
$startedTray = $null; $hMap = [IntPtr]::Zero; $view = [IntPtr]::Zero; $faulted = $false
try {
    $trayProc = Get-Process -Name "pxvc_tray" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $trayProc -and $LaunchTrayIfMissing) {
        if (-not (Test-Path -LiteralPath $TrayExePath)) { throw "Tray binary not found: $TrayExePath" }
        $startedTray = Start-Process -FilePath $TrayExePath -PassThru; Start-Sleep -Milliseconds 800
    }
    $trayWnd = [IntPtr]::Zero; for ($w = 0; $w -lt 30 -and $trayWnd -eq [IntPtr]::Zero; $w++) { $trayWnd = [PxvcMsgWin32]::FindTray(); if ($trayWnd -eq [IntPtr]::Zero) { Start-Sleep -Milliseconds 100 } }
    if ($trayWnd -eq [IntPtr]::Zero) { throw "PxvcTrayMonitorClass window not found" }

    [void][PxvcSmokeWin32]::PostMessageW($trayWnd, 0x0111, [IntPtr]$IDM_TELEMETRY, [IntPtr]::Zero)
    Start-Sleep -Milliseconds 500
    $gdiStart = Get-TrayGdiCount; if ($gdiStart -lt 0) { throw "Could not query GDI count for tray process" }; Write-Host "[step 0] Tray GDI objects at start (HUD open): $gdiStart"

    $hMap = [PxvcSmokeWin32]::CreateFileMappingW([PxvcSmokeWin32]::INVALID_HANDLE_VALUE, [IntPtr]::Zero, 0x04, 0, 96, "Local\PxvcSpursTelemetryV1")
    if ($hMap -eq [IntPtr]::Zero) { throw "CreateFileMappingW failed" }
    $view = [PxvcSmokeWin32]::MapViewOfFile($hMap, 0xF001F, 0, 0, $TELEMETRY_SIZE)
    if ($view -eq [IntPtr]::Zero) { throw "MapViewOfFile failed" }

    Write-Host "[step 1] Idle baseline (${IdleSeconds}s)..."
    $disp = [UInt64]0; $speUs = [UInt64]0; $deadline = (Get-Date).AddSeconds($IdleSeconds)
    while ((Get-Date) -lt $deadline) { Write-TelemetrySnapshot $view 0 @(0,0,0,0) 0 $disp 0 0 $speUs 0.0 ([PxvcSmokeWin32]::GetTickCount64()); Start-Sleep -Milliseconds 500 }

    Write-Host "[step 2] Active load phase (${RampSeconds}s, UseRealGolden=$UseRealGolden)..."
    $rampDeadline = (Get-Date).AddSeconds($RampSeconds); $tick = 0
    if ($UseRealGolden) {
        if (-not (Test-Path -LiteralPath $GoldenExePath)) { throw "test_quant_golden binary not found: $GoldenExePath" }
        [void][PxvcSmokeWin32]::UnmapViewOfFile($view); $view = [IntPtr]::Zero
        [void][PxvcSmokeWin32]::CloseHandle($hMap); $hMap = [IntPtr]::Zero
        $goldenProc = Start-Process -FilePath $GoldenExePath -PassThru -NoNewWindow; $null = $goldenProc.Handle
        $snapBurst = ""; for ($b = 0; $b -lt 20 -and -not $goldenProc.HasExited; $b++) { Start-Sleep -Milliseconds 120; [void][PxvcSmokeWin32]::PostMessageW($trayWnd, 0x0111, [IntPtr]$IDM_COPY_SNAP, [IntPtr]::Zero); Start-Sleep -Milliseconds 80; $cand = Get-ClipboardTextSafe; if ($cand -match "disp=[1-9][0-9]*") { $snapBurst = $cand; break } }
        if (-not $snapBurst) { [void][PxvcSmokeWin32]::PostMessageW($trayWnd, 0x0111, [IntPtr]$IDM_COPY_SNAP, [IntPtr]::Zero); Start-Sleep -Milliseconds 120; $snapBurst = Get-ClipboardTextSafe }
        Write-Host "[step 2] Mid-burst snapshot:  $snapBurst"
        if (-not $goldenProc.WaitForExit(15000)) { $faulted = $true; Stop-Process -Id $goldenProc.Id -Force -ErrorAction SilentlyContinue; throw "test_quant_golden timed out" }
        if ($goldenProc.ExitCode -ne 0) { $faulted = $true; throw "test_quant_golden failed ($($goldenProc.ExitCode))" }
        if ($snapBurst -notmatch "disp=[1-9][0-9]*") { throw "Mid-burst snapshot missing non-zero dispatches: $snapBurst" }
    } else {
        while ((Get-Date) -lt $rampDeadline) {
            $tick++; $xdr = [UInt64][Math]::Min(88MB, (12MB + ($tick * 4MB))); $disp += 4; $speUs += 8000
            Write-TelemetrySnapshot $view 4 @([UInt32]20,[UInt32]50,[UInt32]80,[UInt32]100) $xdr $disp ($disp/2) ($disp/2) $speUs 18.4 ([PxvcSmokeWin32]::GetTickCount64())
            Start-Sleep -Milliseconds 250
        }
        Write-TelemetrySnapshot $view 4 @([UInt32]20,[UInt32]50,[UInt32]80,[UInt32]100) ([UInt64]88MB) $disp ($disp/2) ($disp/2) $speUs 18.4 ([PxvcSmokeWin32]::GetTickCount64()); Start-Sleep -Milliseconds 350; [void][PxvcSmokeWin32]::PostMessageW($trayWnd, 0x0111, [IntPtr]$IDM_COPY_SNAP, [IntPtr]::Zero); Start-Sleep -Milliseconds 150
        $snapAct = Get-ClipboardTextSafe; Write-Host "[step 2] Active snapshot: $snapAct"
        if ($snapAct -notmatch "spe=\[20,50,80,100\]" -or $snapAct -notmatch "fresh=yes") { throw "Active snapshot failed: $snapAct" }

        Write-Host "[step 3] Staleness simulation (${StaleSeconds}s)..."
        Write-TelemetrySnapshot $view 4 @(50,50,50,50) ([UInt64]64MB) $disp ($disp/2) ($disp/2) $speUs 12.1 ([PxvcSmokeWin32]::GetTickCount64() - 2000)
        Start-Sleep -Seconds $StaleSeconds
        [void][PxvcSmokeWin32]::PostMessageW($trayWnd, 0x0111, [IntPtr]$IDM_COPY_SNAP, [IntPtr]::Zero); Start-Sleep -Milliseconds 250
        $snapStale = Get-ClipboardTextSafe; Write-Host "[step 3] Stale snapshot:  $snapStale"
        if ($snapStale -notmatch "fresh=stale" -or $snapStale -notmatch "xdr=64\.0/94MB" -or ($snapStale -notmatch "age_ms=([0-9]+)" -or [int]$Matches[1] -le 500)) { throw "Stale snapshot failed: $snapStale" }
    }

    $gdiEnd = Get-TrayGdiCount; $delta = if ($gdiStart -ge 0 -and $gdiEnd -ge 0) { $gdiEnd - $gdiStart } else { 0 }
    Write-Host "[step 4] Tray GDI objects at end: $gdiEnd (delta=$delta)"
    if ([Math]::Abs($delta) -gt 2) { throw "GDI object leak: start=$gdiStart end=$gdiEnd" }
    Start-Sleep -Seconds $CleanupSeconds
    Write-Host "TRAY SMOKE TEST: PASS"
} finally {
    if ($view -ne [IntPtr]::Zero) { [void][PxvcSmokeWin32]::UnmapViewOfFile($view) }
    if ($hMap -ne [IntPtr]::Zero) { [void][PxvcSmokeWin32]::CloseHandle($hMap) }
    if ($startedTray -and -not $startedTray.HasExited) {
        $hudHwnd = [PxvcSmokeWin32]::FindWindowW("PxvcHudClass", $null); if ($hudHwnd -ne [IntPtr]::Zero) { [void][PxvcSmokeWin32]::PostMessageW($hudHwnd, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero) }
        $trayHwnd = [PxvcSmokeWin32]::FindWindowExW([IntPtr]::new(-3), [IntPtr]::Zero, "PxvcTrayMonitorClass", $null); if ($trayHwnd -ne [IntPtr]::Zero) { [void][PxvcSmokeWin32]::PostMessageW($trayHwnd, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero); [void]$startedTray.WaitForExit(3000) }
    }
    if ($faulted) { Write-Warning "Hardware fault detected during smoke run; restart any active inference/test process before retrying." }
}
