@echo off
rem Builds the demo programs with Microsoft's C++ compiler (found by find_compiler.cmd).
rem /O2 = optimise, /fp:fast /arch:AVX2 = do 8 multiplications at once, /openmp = use every processor core.
cd /d "%~dp0"
call "%~dp0find_compiler.cmd" || exit /b 1
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 tiny_gpt.cpp || exit /b 1
rem the graphics-chip version (OpenCL comes with the graphics driver; nothing else to install)
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 tiny_gpt_gpu.cpp || exit /b 1

rem The live demo's 3x bigger model: tiny_gpt.cpp with three sizes changed (4 layers, 8 heads, width 256 =
rem 3,216,463 weights). The two sources are made here, built, then deleted, so tiny_gpt.cpp stays the one to read.
powershell -NoProfile -Command "(Get-Content -Raw tiny_gpt.cpp) -replace '(?m)^constexpr int LAYERS = 5;', 'constexpr int LAYERS = 4;' -replace '(?m)^constexpr int HEADS = 4;', 'constexpr int HEADS = 8;' -replace '(?m)^constexpr int WIDTH = 128;', 'constexpr int WIDTH = 256;' | Set-Content -NoNewline -Encoding utf8 tiny_gpt_3m.cpp" || exit /b 1
powershell -NoProfile -Command "(Get-Content -Raw tiny_gpt_gpu.cpp) -replace '#include \"tiny_gpt.cpp\"', '#include \"tiny_gpt_3m.cpp\"' | Set-Content -NoNewline -Encoding utf8 tiny_gpt_gpu_3m.cpp" || exit /b 1
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 tiny_gpt_3m.cpp || exit /b 1
cl /nologo /O2 /fp:fast /arch:AVX2 /openmp /EHsc /std:c++17 tiny_gpt_gpu_3m.cpp || exit /b 1
del tiny_gpt_3m.cpp tiny_gpt_gpu_3m.cpp 2>nul
del tiny_gpt.obj tiny_gpt_gpu.obj tiny_gpt_3m.obj tiny_gpt_gpu_3m.obj 2>nul
