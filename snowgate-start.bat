@echo off
schtasks /run /tn Snowgate >nul
timeout /t 12 >nul
tasklist | findstr /i snowgate.exe && echo Snowgate RUNNING || echo Snowgate NOT running
pause
