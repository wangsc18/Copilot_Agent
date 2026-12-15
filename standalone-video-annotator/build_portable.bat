@echo off
setlocal
cd /d "%~dp0"

call setup.bat
if errorlevel 1 goto failed

echo Installing the build-only PyInstaller dependency...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-build.txt
if errorlevel 1 goto failed

echo Building and verifying the Windows portable package...
".venv\Scripts\python.exe" scripts\build_windows_portable.py
if errorlevel 1 goto failed

echo.
echo Portable package created in the dist folder.
pause
exit /b 0

:failed
echo.
echo Portable package build failed. Review the message above.
pause
exit /b 1
