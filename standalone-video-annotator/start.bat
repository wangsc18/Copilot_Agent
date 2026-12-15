@echo off
setlocal
cd /d "%~dp0"

set "DEFAULT_ARGS="
if "%~1"=="" set "DEFAULT_ARGS=--open"

fltmc >nul 2>nul
if not errorlevel 1 (
  echo WARNING: Do not run this launcher as Administrator.
  echo Windows can block drag-and-drop from a normal File Explorer into an elevated browser.
)

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m app.server %DEFAULT_ARGS% %*
) else (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3 -m app.server %DEFAULT_ARGS% %*
  ) else (
    python -m app.server %DEFAULT_ARGS% %*
  )
)
