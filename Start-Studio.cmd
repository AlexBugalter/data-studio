@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -File "%~dp0Start-Studio.ps1"
if errorlevel 1 pause
