@echo off
rem Autopilot with GOLD SCALPING (15m). Logs go to the AI-trade folder (see: python -m signalbot where).
cd /d "%~dp0..\.."
set "HOMEDIR=data"
for /f "delims=" %%i in ('python -m signalbot where --home 2^>nul') do set "HOMEDIR=%%i"
if not exist "%HOMEDIR%" mkdir "%HOMEDIR%"
echo ===== %date% %time% >> "%HOMEDIR%\auto.log"
python -m signalbot auto --once --gold-interval 15m --max-per-day 10 --stack 3 >> "%HOMEDIR%\auto.log" 2>&1
