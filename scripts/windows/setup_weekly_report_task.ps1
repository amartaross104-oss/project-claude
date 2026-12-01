# Registers the weekly report task: every weekend it writes a chart (PNG) and an Excel workbook to the
# "Laporan Mingguan" folder inside your AI-trade folder, and sends the chart to Telegram.
# Run setup_task.ps1 FIRST (it stores your Telegram token and Chat ID as user environment variables).
# Run from PowerShell:   powershell -ExecutionPolicy Bypass -File scripts\windows\setup_weekly_report_task.ps1
# Optional: -Day Saturday -Time 09:00   (default: Sunday 21:00, your computer's local time)
param([string]$TaskName = "SignalbotWeeklyReport", [string]$Day = "Sunday", [string]$Time = "21:00")
$ErrorActionPreference = "Stop"

$runner = Join-Path $PSScriptRoot "run_weekly.cmd"
$vbs    = Join-Path $PSScriptRoot "run_hidden.vbs"
if (-not (Test-Path $runner)) { throw "run_weekly.cmd not found next to this script" }
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { throw "Python not found in PATH" }
foreach ($v in "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID") {
  if (-not [Environment]::GetEnvironmentVariable($v, "User")) {
    throw "$v belum disimpan. Jalankan scripts\windows\setup_task.ps1 dahulu."
  }
}

$action   = New-ScheduledTaskAction -Execute "wscript.exe" -Argument "`"$vbs`" `"$runner`"" `
            -WorkingDirectory (Split-Path $runner -Parent)
$trigger  = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $Day -At $Time
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
            -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 15)
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
  -Description "signalbot: weekly profit/loss chart + Excel report" -Force | Out-Null

Write-Host ""
Write-Host "Siap. '$TaskName' jalan setiap $Day pukul $Time."
Write-Host "Jika komputer tidur pada waktu itu, laporan dijana sebaik komputer hidup semula."
Write-Host "Uji sekarang:   Start-ScheduledTask -TaskName $TaskName"
Write-Host "Contoh laporan: python -m signalbot weekly-report --demo"
Write-Host "Lihat log:      Get-Content (Join-Path (python -m signalbot where --home) 'weekly.log') -Tail 20"
Write-Host "Buang tugas:    Unregister-ScheduledTask -TaskName $TaskName -Confirm:`$false"
