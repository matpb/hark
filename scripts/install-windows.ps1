# Installs hark as a per-user Scheduled Task "hark" (no admin), speaker-helper from a release archive, and downloads the default and VAD models unless -NoModels is given.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\install-windows.ps1 [-Binary target\release\hark.exe] [-NoModels]
param([string]$Binary = "", [switch]$NoModels)
$ErrorActionPreference = "Stop"

# Inside a release archive hark.exe sits one level above scripts\; in the repo the build output is used.
if (-not $Binary) {
    $bundled = Join-Path $PSScriptRoot "..\hark.exe"
    if (Test-Path $bundled) { $Binary = $bundled } else { $Binary = "target\release\hark.exe" }
}

if (-not (Test-Path $Binary)) {
    throw "no binary at $Binary; build with: cargo build --release --features vulkan"
}
if (-not (Get-Command ffmpeg -CommandType Application -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg is not on PATH; hark needs it to decode anything but plain WAV. Install it with: winget install Gyan.FFmpeg"
}
$binDir = Join-Path $env:LOCALAPPDATA "hark\bin"
New-Item -ItemType Directory -Force -Path $binDir | Out-Null
$exe = Join-Path $binDir "hark.exe"

$existing = Get-ScheduledTask -TaskName "hark" -ErrorAction SilentlyContinue
if ($existing) {
    Stop-ScheduledTask -TaskName "hark" -ErrorAction SilentlyContinue
    # A running exe cannot be overwritten.
    $end = (Get-Date).AddSeconds(15)
    while (Get-Process -Name hark -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }) {
        if ((Get-Date) -ge $end) { throw "$exe is still running after 15 s; stop it, then rerun scripts\install-windows.ps1" }
        Start-Sleep -Milliseconds 200
    }
}
Copy-Item -Force $Binary $exe
Write-Host "binary: $exe"

# A release archive holds speaker-helper beside scripts; it goes to %LOCALAPPDATA%\hark\speaker-helper with the previous one kept as .prev. The config is not touched.
$helperSrc = Join-Path $PSScriptRoot "..\speaker-helper"
if (Test-Path (Join-Path $helperSrc "speaker-helper.exe")) {
    $helperDir = Join-Path $env:LOCALAPPDATA "hark\speaker-helper"
    $helperNew = "$helperDir.new"
    $helperPrev = "$helperDir.prev"
    if (Test-Path $helperNew) { Remove-Item -Recurse -Force $helperNew }
    Copy-Item -Recurse -Force $helperSrc $helperNew
    $hadHelper = Test-Path $helperDir
    try {
        if ($hadHelper) {
            if (Test-Path $helperPrev) { Remove-Item -Recurse -Force $helperPrev }
            Move-Item $helperDir $helperPrev
        }
        Move-Item $helperNew $helperDir
    } catch {
        if ($hadHelper -and (Test-Path $helperPrev) -and -not (Test-Path $helperDir)) { Move-Item $helperPrev $helperDir }
        throw "could not install speaker-helper to $helperDir (is it running? close it and rerun): $_"
    }
    Write-Host "speaker-helper: $helperDir"
}

$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$log = Join-Path $env:LOCALAPPDATA "hark\hark.log"
$action = New-ScheduledTaskAction -Execute $exe -Argument "serve --log-file `"$log`""
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName "hark" -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName "hark"
Write-Host "scheduled task hark registered and started for $user"
Write-Host "logs: $log"

if (-not $NoModels) {
    # "hark status" reads the address and key from the config and succeeds when any hark answers there, so the task must also stay Running; one call is cut off after 5 s.
    Write-Host "waiting for hark to answer"
    $healthy = $false
    $answered = $false
    $lastError = ""
    # A hark whose port is taken can take 2 s to exit, and the task shows Running until then.
    Start-Sleep -Seconds 2
    $end = (Get-Date).AddSeconds(60)
    while ((Get-Date) -lt $end) {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $exe
        $psi.Arguments = "status"
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $status = [System.Diagnostics.Process]::Start($psi)
        if ($status.WaitForExit(5000)) {
            if ($status.ExitCode -eq 0) {
                $answered = $true
                if ((Get-ScheduledTask -TaskName "hark").State -eq "Running") {
                    Start-Sleep -Seconds 1
                    if ((Get-ScheduledTask -TaskName "hark").State -eq "Running") { $healthy = $true; break }
                }
            } else {
                $text = $status.StandardError.ReadToEnd().Trim()
                if ($text) { $lastError = ": $text" }
            }
        } else {
            $status.Kill()
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $healthy -and $answered) {
        throw "hark did not become healthy within 60 s: another program answers as hark at the configured address, and the scheduled task hark is not running; stop it, then rerun scripts\install-windows.ps1"
    }
    if (-not $healthy) { throw "hark did not answer within 60 s$lastError; see $log" }
    Write-Host "downloading the default and VAD models (large-v3-turbo is about 1.6 GB)"
    & $exe models pull --defaults
    if ($LASTEXITCODE -ne 0) {
        throw "downloading the models failed; rerun install-windows.ps1, or use -NoModels and put the model files in the models directory yourself"
    }
}
