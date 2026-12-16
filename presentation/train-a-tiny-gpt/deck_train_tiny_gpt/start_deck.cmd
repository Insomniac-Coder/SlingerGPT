@echo off
rem Opens the deck with live training (the live slide runs the real C++ trainer on this computer).
rem Keep this window open while presenting; close it to stop. If something is missing it says so and waits.
cd /d "%~dp0"

rem Find Python 3.8 or newer: the "py" launcher first, then "python" (Windows' own "python" shortcut, which only
rem opens the Microsoft Store, fails the version test below and is skipped).
set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 8))" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 8))" >nul 2>nul && set "PY=python"
if not defined PY goto nopython

if not exist "..\demo_cpp\tiny_gpt.exe" (
  echo The trainer demo_cpp\tiny_gpt.exe is missing. Build it with demo_cpp\build.cmd, or pull the repository again.
  goto fail
)
if not exist "..\data\hvac\trane_hvac.txt" (
  echo The training text data\hvac\trane_hvac.txt is missing. Pull the repository again.
  goto fail
)

echo Starting the deck with %PY% ...
%PY% serve.py
if errorlevel 1 goto fail
exit /b 0

:nopython
echo Python 3.8 or newer was not found on this computer.
echo Install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), then run this again.
echo Meanwhile you can double-click index.html: the live slide then replays the recorded run instead of training live.

:fail
echo.
pause
exit /b 1
