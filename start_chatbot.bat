@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_chatbot.ps1"
if errorlevel 1 (
  echo Chatbot could not start. Check %LOCALAPPDATA%\ChatbotGesture\startup.log
  pause
)
