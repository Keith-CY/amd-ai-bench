@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
if not exist "fixed8050.py" goto :unpack
echo.
echo   Radeon 8050S  /  Windows x64  /  2.0
echo   The results ZIP stays local. No admin privileges or remote login needed.
echo   Uses Windows HTTPS and verifies the benchmark archives.
echo   If needed, downloads a verified 12 MB portable Python from python.org.
echo   GPU and Qwen4-35B-A3B HIP EP, including sustained load and batch tests.
echo   About 42 GB for the model if not cached. Use AC power.
choice /C YN /N /M "Run all benchmarks? [Y/N] "
if not errorlevel 1 exit /b 0
if errorlevel 2 exit /b 0
where py.exe >nul 2>&1
if errorlevel 1 goto :python
py.exe -3 -I -c "import sys;sys.exit(0 if sys.version_info >= (3,10) and sys.maxsize > 2**32 else 1)" >nul 2>&1
if errorlevel 1 goto :python
py.exe -3 -I -u fixed8050.py all
goto :end
:python
if exist "runtime-3149\python.exe" goto :portable
echo Preparing portable Python...
if exist "runtime-3149" goto :failed
"%SystemRoot%\System32\curl.exe" -q --fail --location --proto "=https" --proto-redir "=https" --retry 2 --output "python-portable.zip" "https://www.python.org/ftp/python/3.14.9/python-3.14.9-embed-amd64.zip"
if errorlevel 1 goto :failed
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; if((Get-FileHash -LiteralPath 'python-portable.zip' -Algorithm SHA256).Hash -ne '3c01d7cfc666f746a6f064f60fb2156ab0ec464d3d738ab796371a46a9bb24a2'){throw 'SHA-256 mismatch'}; Expand-Archive -LiteralPath 'python-portable.zip' -DestinationPath 'runtime-3149'"
if errorlevel 1 goto :failed
:portable
"runtime-3149\python.exe" -I -u fixed8050.py all
goto :end
:failed
echo Python runtime setup failed. Check Windows date and network, then retry. You can use a local Python 3.10+ and run python -I fixed8050.py all
goto :end
:unpack
echo Extract the complete ZIP to a writable directory such as C:\AMDTest first.
:end
echo.
if not defined SSH_CONNECTION pause
