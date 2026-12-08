@echo off
rem Environment for compiling Triton kernels on Windows (triton 3.8.0 XPU backend). Run with "call setup\triton_env.bat",
rem then start python in the same cmd window. Set the variables beforehand or edit the placeholders.
rem   VCVARS                   Visual Studio 2022 vcvars64.bat
rem   LEVEL_ZERO_V1_SDK_PATH   unpacked Level Zero SDK root (v1.36.0): contains include\level_zero\ze_api.h and lib\ze_loader.lib
if "%VCVARS%"=="" set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
if "%LEVEL_ZERO_V1_SDK_PATH%"=="" set LEVEL_ZERO_V1_SDK_PATH=PATH\TO\level-zero-sdk-1.36.0
call "%VCVARS%" >nul
set CC=cl
set CXX=cl
rem Alternative to LEVEL_ZERO_V1_SDK_PATH (what older triton-xpu builds read):
rem   set LIB=%LEVEL_ZERO_V1_SDK_PATH%\lib;%LIB%
rem   set INCLUDE=%LEVEL_ZERO_V1_SDK_PATH%\include;%INCLUDE%
rem optional: pick one GPU when several are installed
rem set ZE_AFFINITY_MASK=0
rem NOTE: do NOT set PYTORCH_ALLOC_CONF=expandable_segments:True with the stack in the README (it broke a 30-layer forward here)
echo Triton env ready: CC=%CC%, Level Zero SDK=%LEVEL_ZERO_V1_SDK_PATH%
