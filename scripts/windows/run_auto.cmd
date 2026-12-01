@echo off
rem Autopilot: gold while its market is open, a chosen crypto pair on weekends. Output appended to data\auto.log
cd /d "%~dp0..\.."
if not exist data mkdir data
echo ===== %date% %time% >> data\auto.log
python -m signalbot auto --once >> data\auto.log 2>&1
