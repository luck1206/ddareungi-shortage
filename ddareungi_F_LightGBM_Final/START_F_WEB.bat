@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto check_python
echo Creating Python 3.11 virtual environment...
where py >nul 2>nul
if errorlevel 1 goto fallback_python
py -3.11 -m venv .venv
if errorlevel 1 goto fallback_python
goto check_python
:fallback_python
python -c "import sys,struct; sys.exit(0 if sys.version_info[:2]==(3,11) and struct.calcsize('P')==8 else 1)"
if errorlevel 1 goto python_error
python -m venv .venv
if errorlevel 1 goto fail
:check_python
"%PY%" -c "import sys,struct; sys.exit(0 if sys.version_info[:2]==(3,11) and struct.calcsize('P')==8 else 1)"
if errorlevel 1 goto python_error
"%PY%" -c "import importlib.metadata as m; from pathlib import Path; req=[s.strip().split('==') for s in Path('requirements.txt').read_text(encoding='utf-8-sig').splitlines() if s.strip() and not s.lstrip().startswith('#')]; assert all(m.version(n)==v for n,v in req)" >nul 2>nul
if not errorlevel 1 goto run
echo Installing pinned dependencies...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
:run
echo F LightGBM Final - using project virtual environment
for %%F in (F_LightGBM.joblib final_table.parquet pred_test.parquet) do if not exist "inputs\%%F" echo Missing inputs\%%F - prediction requires the official team file.
"%PY%" RUN_F_REPLAY.py
if errorlevel 1 goto fail
pause
exit /b 0
:python_error
echo Python 3.11 64-bit is required. Install it or rename the incompatible .venv folder and retry.
:fail
echo Setup or execution failed. See README.md and CHECK_F_FILES.py.
pause
exit /b 1
