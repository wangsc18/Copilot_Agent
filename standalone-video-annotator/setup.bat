@echo off
setlocal
cd /d "%~dp0"

py -3.11 -c "import sys; assert sys.version_info >= (3, 11)" >nul 2>nul
if not errorlevel 1 (
  set "PYTHON_COMMAND=py -3.11"
) else (
  python -c "import sys; assert sys.version_info >= (3, 11)" >nul 2>nul
  if errorlevel 1 (
    echo Python 3.11 or newer was not found.
    exit /b 1
  )
  set "PYTHON_COMMAND=python"
)

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; assert sys.version_info >= (3, 11)" >nul 2>nul
  if not errorlevel 1 goto environment_ready
)

%PYTHON_COMMAND% -m venv --clear .venv
if errorlevel 1 exit /b 1

:environment_ready
".venv\Scripts\python.exe" -c "import sys; assert sys.version_info >= (3, 11), 'Python 3.11+ is required'"
if errorlevel 1 exit /b 1

".venv\Scripts\python.exe" -m compileall -q app
if errorlevel 1 exit /b 1

echo Environment ready. Start with: start.bat --open
