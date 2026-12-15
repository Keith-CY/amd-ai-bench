@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "RC=1"
set "MODE="
for %%A in (gpu all check llama hip vulkan rocm) do if /i "%~1"=="%%A" set "MODE=%%A"
if not defined MODE goto :usage
for %%F in (fixed8050.py telemetry.py llama_windows.py rocm_windows.py tps_check.py) do if not exist "%%F" goto :unpack
echo.
echo   Radeon 8050S  /  Windows x64  /  Qwen4-35B-A3B  /  v3.1
echo   Local reports only. No admin access needed.
echo   Do not run two benchmarks at once. Use AC power.
if "%MODE%"=="check" goto :launch
if "%MODE%"=="gpu" echo   GPU only. clpeak Vulkan, about 15 MB.
if "%MODE%"=="all" echo   Full suite. clpeak, HIP EP, llama.cpp Vulkan and ROCm.
if "%MODE%"=="all" echo   Downloads about 80 GB if new, about 38 GB with v2 downloads.
if "%MODE%"=="hip" echo   AMD HIP EP incl. 90 sustained runs and batch tests. About 42 GB if new.
if "%MODE%"=="llama" echo   llama.cpp Vulkan and ROCm, including MTP and DFlash2. About 38 GB if new.
if "%MODE%"=="vulkan" echo   llama.cpp Vulkan only, shared GGUF. About 38 GB if new.
if "%MODE%"=="rocm" echo   llama.cpp ROCm only, shared GGUF. About 38 GB if new.
if "%MODE%"=="all" if not exist "Qwen4-AMD-INT4\genai_config.json" echo   No AMD cache here. Copy the v3 files to your old benchmark folder first to reuse it.
for %%A in (all llama rocm) do if "%MODE%"=="%%A" echo   If ROCm lists no GPU, an additional 1.68 GB AMD runtime is downloaded once.
if "%MODE%"=="rocm" if exist "Qwen4-GGUF\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" echo   Existing GGUF cache detected. Verified files are reused.
echo   Uses existing Python or downloads verified portable Python if needed.
choice /C YN /N /M "Start %MODE%? [Y/N] "
if not errorlevel 1 exit /b 0
if errorlevel 2 exit /b 0
:launch
if exist "runtime-3149\python.exe" goto :portable
where py.exe >nul 2>&1
if errorlevel 1 goto :python
py.exe -3 -I -c "import sys;sys.exit(0 if sys.version_info >= (3,10) and sys.maxsize > 2**32 else 1)" >nul 2>&1
if errorlevel 1 goto :python
py.exe -3 -I -u fixed8050.py %MODE%
set "RC=%errorlevel%"
goto :end
:python
if "%MODE%"=="check" goto :missing
echo Preparing portable Python...
if exist "runtime-3149" goto :failed
"%SystemRoot%\System32\curl.exe" -q --fail --location --proto "=https" --proto-redir "=https" --retry 2 --output "python-portable.zip" "https://www.python.org/ftp/python/3.14.9/python-3.14.9-embed-amd64.zip"
if errorlevel 1 goto :failed
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; if((Get-FileHash -LiteralPath 'python-portable.zip' -Algorithm SHA256).Hash -ne '3c01d7cfc666f746a6f064f60fb2156ab0ec464d3d738ab796371a46a9bb24a2'){throw 'SHA-256 mismatch'}; Expand-Archive -LiteralPath 'python-portable.zip' -DestinationPath 'runtime-3149'"
if errorlevel 1 goto :failed
:portable
"runtime-3149\python.exe" -I -u fixed8050.py %MODE%
set "RC=%errorlevel%"
goto :end
:missing
echo Offline check needs the existing runtime-3149 or a local 64-bit Python 3.10+.
echo Run python -I -u fixed8050.py check in the original folder.
goto :end
:failed
echo Python setup failed. Check your Windows clock and connection.
echo You can also run python -I -u fixed8050.py %MODE% with 64-bit Python 3.10+.
goto :end
:usage
echo Double-click a numbered launcher, e.g. 2-All.cmd.
goto :end
:unpack
echo Extract the entire ZIP into a writable folder first, e.g. C:\AMDTest.
:end
echo.
if not defined SSH_CONNECTION pause
exit /b %RC%
