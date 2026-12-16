@echo off
rem Builds line.exe and writes line.json (runs from demo_cpp, where tiny_gpt.bin lives). A second.
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 line.cpp || exit /b 1
del line.obj 2>nul
cd /d "%~dp0..\..\demo_cpp"
"%~dp0line.exe"
