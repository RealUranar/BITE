@echo off
rem Build the stand-alone libcint driver with clang-cl against the NoSpherA2 build's cint.lib (needs /MD).
set VSCMD_SKIP_SENDTELEMETRY=1
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
D:\Claude_Integration\.mambaenv\llvm\Library\bin\clang-cl.exe /MD /O2 /nologo -Wno-deprecated-declarations -fuse-ld=lld driver.c /I D:\NoSpherA2_work\build\release-windows\_deps\libcint\include D:\NoSpherA2_work\build\release-windows\_deps\libcint\cint.lib /Fe:driver.exe
