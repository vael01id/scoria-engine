@echo off
schtasks /end /tn Snowgate >nul 2>&1
taskkill /f /im snowgate.exe >nul 2>&1
taskkill /f /im ngrok.exe >nul 2>&1
echo Snowgate stopped
pause
