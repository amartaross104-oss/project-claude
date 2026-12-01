@echo off
rem Autopilot with GOLD SCALPING (15m): gold while its market is open, a chosen crypto pair on weekends. Log: data\auto.log
cd /d "%~dp0..\.."
if not exist data mkdir data
echo ===== %date% %time% >> data\auto.log
python -m signalbot auto --once --gold-interval 15m --max-per-day 10 --stack 3 >> data\auto.log 2>&1
