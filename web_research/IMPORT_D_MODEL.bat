@echo off
cd /d "%~dp0"
set "RUN=%~1"
if not defined RUN set "RUN=ddareungi_retrained_models.zip"
if not exist "%RUN%" (
  echo Put ddareungi_retrained_models.zip here, or drag the run ZIP onto this BAT.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  where py >nul 2>nul
  if errorlevel 1 (
    python -m venv .venv
  ) else (
    py -3 -m venv .venv
  )
  if errorlevel 1 goto failed
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
.venv\Scripts\python.exe prepare_research.py --run "%RUN%"
if errorlevel 1 goto failed
.venv\Scripts\python.exe serve_research.py
pause
exit /b 0
:failed
echo Import failed. Existing research.json, if any, has been preserved.
pause
exit /b 1
