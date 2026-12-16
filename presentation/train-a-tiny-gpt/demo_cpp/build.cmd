@echo off
rem Builds tiny_gpt.exe with Microsoft's C++ compiler (MSVC Build Tools).
rem   /O2 = optimise   /fp:fast /arch:AVX2 = do 8 multiplications at once   /openmp = use every processor core
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 tiny_gpt.cpp || exit /b 1
del tiny_gpt.obj 2>nul
