@echo off
rem Weekly profit/loss report (PNG chart + Excel) into the "Laporan Mingguan" folder; the chart is also sent to Telegram.
cd /d "%~dp0..\.."
set "HOMEDIR=data"
for /f "delims=" %%i in ('python -m signalbot where --home 2^>nul') do set "HOMEDIR=%%i"
if not exist "%HOMEDIR%" mkdir "%HOMEDIR%"
echo ===== %date% %time% >> "%HOMEDIR%\weekly.log"
python -m signalbot weekly-report --notify >> "%HOMEDIR%\weekly.log" 2>&1
