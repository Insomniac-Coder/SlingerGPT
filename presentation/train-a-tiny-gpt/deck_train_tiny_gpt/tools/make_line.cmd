@echo off
rem Builds line.exe and writes line.json (runs from demo_cpp, where tiny_gpt.bin lives). A second.
cd /d "%~dp0"
call "%~dp0..\..\demo_cpp\find_compiler.cmd" || exit /b 1
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 line.cpp || exit /b 1
del line.obj 2>nul
cd /d "%~dp0..\..\demo_cpp"
"%~dp0line.exe"
