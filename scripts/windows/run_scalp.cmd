@echo off
rem 15m scalp check (BTCUSDT). Logs go to the AI-trade folder (see: python -m signalbot where).
cd /d "%~dp0..\.."
set "HOMEDIR=data"
for /f "delims=" %%i in ('python -m signalbot where --home 2^>nul') do set "HOMEDIR=%%i"
if not exist "%HOMEDIR%" mkdir "%HOMEDIR%"
echo ===== %date% %time% >> "%HOMEDIR%\scalp.log"
python -m signalbot scalp BTCUSDT --once --max-per-day 6 >> "%HOMEDIR%\scalp.log" 2>&1
