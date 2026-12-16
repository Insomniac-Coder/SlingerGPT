@echo off
rem Builds tiny_gpt.exe and tiny_gpt_gpu.exe with Microsoft's C++ compiler (found by find_compiler.cmd).
rem /O2 = optimise, /fp:fast /arch:AVX2 = do 8 multiplications at once, /openmp = use every processor core.
cd /d "%~dp0"
call "%~dp0find_compiler.cmd" || exit /b 1
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 tiny_gpt.cpp || exit /b 1
rem the graphics-chip version (OpenCL comes with the graphics driver; nothing else to install)
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 tiny_gpt_gpu.cpp || exit /b 1
del tiny_gpt.obj tiny_gpt_gpu.obj 2>nul
