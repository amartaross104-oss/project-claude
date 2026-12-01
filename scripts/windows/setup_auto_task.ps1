# Registers the hourly autopilot task (gold Mon-Fri market hours, a chosen crypto pair on weekends).
# Run setup_task.ps1 FIRST (it stores your Telegram token and Chat ID as user environment variables).
# Run from PowerShell:   powershell -ExecutionPolicy Bypass -File scripts\windows\setup_auto_task.ps1
# Use -Scalp for gold scalping (15-minute bars, checked every 15 minutes, up to 3 stacked entries).
param([string]$TaskName = "SignalbotAuto", [switch]$Scalp)
$ErrorActionPreference = "Stop"

$runner = Join-Path $PSScriptRoot $(if ($Scalp) { "run_auto_scalp.cmd" } else { "run_auto.cmd" })
$vbs    = Join-Path $PSScriptRoot "run_hidden.vbs"
if (-not (Test-Path $runner)) { throw "$runner not found" }
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { throw "Python not found in PATH" }
foreach ($v in "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID") {
  if (-not [Environment]::GetEnvironmentVariable($v, "User")) {
    throw "$v belum disimpan. Jalankan scripts\windows\setup_task.ps1 dahulu."
  }
}

# Hourly: first run 2 minutes after the next full hour. Scalp: next quarter-hour mark + 20 seconds, then every 15 minutes.
$now = Get-Date
if ($Scalp) {
  $mins = [math]::Ceiling(($now - $now.Date).TotalMinutes / 15) * 15
  $start = $now.Date.AddMinutes($mins).AddSeconds(20)
  if ($start -le $now) { $start = $start.AddMinutes(15) }
  $every = New-TimeSpan -Minutes 15
} else {
  $start = $now.Date.AddHours($now.Hour + 1).AddMinutes(2)
  $every = New-TimeSpan -Hours 1
}

$action   = New-ScheduledTaskAction -Execute "wscript.exe" -Argument "`"$vbs`" `"$runner`"" `
            -WorkingDirectory (Split-Path $runner -Parent)
$trigger  = New-ScheduledTaskTrigger -Once -At $start -RepetitionInterval $every `
            -RepetitionDuration (New-TimeSpan -Days 3650)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
            -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 20)
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
  -Description "signalbot autopilot: gold on weekdays, crypto on weekends (paper, with why-analysis)" -Force | Out-Null

Write-Host ""
Write-Host "Siap. '$TaskName' jalan setiap $(if ($Scalp) { '15 minit (scalping emas)' } else { 'jam' }) (mula $start)."
Write-Host "Pertama kali ia memuat turun data emas dan crypto (beberapa minit)."
Write-Host "Uji sekarang:   Start-ScheduledTask -TaskName $TaskName"
Write-Host "Lihat log:      Get-Content data\auto.log -Tail 30"
Write-Host "Buang tugas:    Unregister-ScheduledTask -TaskName $TaskName -Confirm:`$false"
