@echo off
setlocal
cd /d "%~dp0" || exit /b 1
uv run --cache-dir .cache\uv --locked python build.py
set "build_status=%errorlevel%"
if not "%build_status%"=="0" pause
exit /b %build_status%
