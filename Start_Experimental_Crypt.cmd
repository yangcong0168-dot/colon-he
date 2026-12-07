@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "EXPERIMENTAL_CRYPT_PY=python"
if exist "%~dp0..\.venv-shan\Scripts\python.exe" set "EXPERIMENTAL_CRYPT_PY=%~dp0..\.venv-shan\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "EXPERIMENTAL_CRYPT_PY=%~dp0.venv\Scripts\python.exe"
"%EXPERIMENTAL_CRYPT_PY%" "%~dp0tools\experimental_crypt_launcher.py" %*
set "EXPERIMENTAL_CRYPT_EXIT=%errorlevel%"
if not "%EXPERIMENTAL_CRYPT_EXIT%"=="0" if "%~1"=="" pause
exit /b %EXPERIMENTAL_CRYPT_EXIT%
