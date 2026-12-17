@echo off
rem Builds story.exe and writes story.json: the numbers of the story slides (5-13). A second.
cd /d "%~dp0"
call "%~dp0..\..\demo_cpp\find_compiler.cmd" || exit /b 1
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 story.cpp || exit /b 1
del story.obj 2>nul
cd /d "%~dp0..\..\demo_cpp"
"%~dp0story.exe"
