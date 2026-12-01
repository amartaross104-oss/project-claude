@echo off
rem Autopilot: gold while its market is open, a chosen crypto pair on weekends. Logs go to the AI-trade folder (see: python -m signalbot where).
cd /d "%~dp0..\.."
set "HOMEDIR=data"
for /f "delims=" %%i in ('python -m signalbot where --home 2^>nul') do set "HOMEDIR=%%i"
if not exist "%HOMEDIR%" mkdir "%HOMEDIR%"
echo ===== %date% %time% >> "%HOMEDIR%\auto.log"
python -m signalbot auto --once >> "%HOMEDIR%\auto.log" 2>&1
