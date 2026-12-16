@echo off
rem Opens the deck with live training (slide 23 runs the real C++ trainer on this computer).
rem Keep this window open while presenting; close it to stop.
cd /d "%~dp0"
if not exist "..\demo_cpp\tiny_gpt.exe" call "..\demo_cpp\build.cmd" || exit /b 1
python -P serve.py
