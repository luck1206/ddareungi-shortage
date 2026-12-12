@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (python RUN_F_REPLAY.py) else (py -3 RUN_F_REPLAY.py)
pause
