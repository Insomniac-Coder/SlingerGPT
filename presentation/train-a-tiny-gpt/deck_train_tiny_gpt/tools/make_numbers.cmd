@echo off
rem Builds numbers.exe (same compiler settings as demo_cpp\build.cmd) and writes numbers.json. About 2.5 minutes.
cd /d "%~dp0"
call "%~dp0..\..\demo_cpp\find_compiler.cmd" || exit /b 1
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 numbers.cpp || exit /b 1
del numbers.obj 2>nul
"%~dp0numbers.exe"
