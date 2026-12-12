@echo off
cd /d "%~dp0"
set "DAY=%~1"
if not defined DAY set /p "DAY=Replay date (2025-MM-DD): "
if not defined DAY exit /b 1
if not exist "inputs\F_LightGBM.joblib" goto missing
if not exist "inputs\final_table.parquet" goto missing
if not exist "inputs\pred_test.parquet" goto missing
if not exist "inputs\results.csv" goto missing
if not exist ".venv\Scripts\python.exe" (
  where py >nul 2>nul
  if errorlevel 1 (python -m venv .venv) else (py -3 -m venv .venv)
  if errorlevel 1 goto failed
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
.venv\Scripts\python.exe prepare_research.py --date "%DAY%" --model inputs\F_LightGBM.joblib --table inputs\final_table.parquet --pred inputs\pred_test.parquet --results inputs\results.csv
if errorlevel 1 goto failed
.venv\Scripts\python.exe serve_research.py
pause
exit /b 0
:missing
echo Missing official F model or evaluation files in inputs\. See README_KO.md.
pause
exit /b 1
:failed
echo Import failed. Existing research.json, if any, has been preserved.
pause
exit /b 1
