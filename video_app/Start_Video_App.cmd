@echo off
setlocal
cd /d "%~dp0"
where conda >nul 2>&1
if not errorlevel 1 (
  call conda run --no-capture-output -n vlm python main.py --open
) else (
  where python >nul 2>&1
  if errorlevel 1 (
    echo Open Anaconda Prompt, activate vlm, and run python video_app\main.py --open from the repository root.
    pause
    exit /b 1
  )
  python main.py --open
)
if errorlevel 1 pause
