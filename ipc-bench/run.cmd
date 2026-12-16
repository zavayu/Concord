@echo off
setlocal
cd /d "%~dp0"
if not defined VCToolsInstallDir call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
if not exist build mkdir build
cl /nologo /O2 /MD /EHsc /c kernel.cpp /Fobuild\kernel.obj || exit /b 1
cl /nologo /O2 /MD /EHsc worker.cpp build\kernel.obj /Fobuild\worker.obj /Febuild\worker.exe || exit /b 1
rustc --edition=2021 -O main.rs -C link-arg=build\kernel.obj -o build\bench.exe || exit /b 1
build\bench.exe
