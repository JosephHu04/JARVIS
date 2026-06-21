@echo off
setlocal

set "ROOT_DIR=%~dp0"
where pwsh >nul 2>nul
if %errorlevel%==0 (
  pwsh -ExecutionPolicy Bypass -File "%ROOT_DIR%run_one_click.ps1" -AutoRunPickPlace
) else (
  powershell -ExecutionPolicy Bypass -File "%ROOT_DIR%run_one_click.ps1" -AutoRunPickPlace
)

if errorlevel 1 (
  echo.
  echo [UR5] Startup failed. Check the messages above.
  pause
)
