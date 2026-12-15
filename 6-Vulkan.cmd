@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist run.cmd (
  echo Extract the full ZIP before starting.
  pause
  exit /b 1
)
call run.cmd vulkan
exit /b %errorlevel%
