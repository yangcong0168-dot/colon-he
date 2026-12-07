@echo off
setlocal
cd /d "%~dp0"
set "COLON_PY=python"
if exist "..\.venv-shan\Scripts\python.exe" set "COLON_PY=..\.venv-shan\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "COLON_PY=.venv\Scripts\python.exe"
"%COLON_PY%" tools\fetch_weights.py --include-transfer
if errorlevel 1 goto failure
"%COLON_PY%" -m colon_he.web --open
if errorlevel 1 goto failure
exit /b 0
:failure
echo See README.md for the Python dependencies and setup steps.
pause
exit /b 1
