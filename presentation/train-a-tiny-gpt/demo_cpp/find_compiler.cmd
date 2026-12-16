@echo off
rem Sets up Microsoft's C++ compiler (cl) in this window, wherever Visual Studio or its Build Tools are installed.
rem Used by build.cmd and the deck's tools:  call find_compiler.cmd || exit /b 1
rem Already set up (a Developer Command Prompt)? Then nothing to do.
where cl >nul 2>nul && exit /b 0
rem Otherwise ask vswhere, Microsoft's own finder that comes with every Visual Studio install, where it is.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto none
set "VCVARS="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -find VC\Auxiliary\Build\vcvars64.bat`) do set "VCVARS=%%i"
if not defined VCVARS goto none
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
call "%VCVARS%" >nul || exit /b 1
exit /b 0

:none
echo Microsoft's C++ compiler was not found. Install Visual Studio Build Tools with "Desktop development with C++".
echo The prebuilt tiny_gpt.exe and tiny_gpt_gpu.exe in demo_cpp work without it.
exit /b 1
