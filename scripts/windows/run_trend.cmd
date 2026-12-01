@echo off
rem Daily paper trend check (crypto only) and the daily account summary. Logs go to the AI-trade folder (see: python -m signalbot where).
cd /d "%~dp0..\.."
set "HOMEDIR=data"
for /f "delims=" %%i in ('python -m signalbot where --home 2^>nul') do set "HOMEDIR=%%i"
if not exist "%HOMEDIR%" mkdir "%HOMEDIR%"
echo ===== %date% %time% >> "%HOMEDIR%\task.log"
python -m signalbot trend BTCUSDT ETHUSDT --system 2 --paper --notify >> "%HOMEDIR%\task.log" 2>&1
python -m signalbot report --daily --notify >> "%HOMEDIR%\task.log" 2>&1
