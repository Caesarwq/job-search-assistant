@echo off
REM Double-click to start the app (run from Anaconda Prompt if double-click can't find Python).
cd /d "%~dp0"
start "" http://127.0.0.1:7860
python app.py
pause
