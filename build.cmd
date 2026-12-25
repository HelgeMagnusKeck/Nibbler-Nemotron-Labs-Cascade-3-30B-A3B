@echo off
rem Build for the machine it runs on, Ninja, Release:
rem   an x64 Windows: MSVC x64 + CUDA 13.5 x64 (sm_89, the RTX 4070 Laptop GPU)
rem   an Arm64 Windows: MSVC Arm64 + CUDA 13.5 Arm64 (sm_121a, the RTX Spark N1X)
rem
rem usage: build.cmd <build name> [components] [target ...]
rem   build name   a folder under build\. Use your own name so builds running at the same time do not collide.
rem   components   "all" (default) or component folders joined with +, for example src/text+tests/text
rem   target       Ninja targets; none builds everything that was configured
rem Binaries land in build\<build name>\bin.
setlocal
if "%~1"=="" (
    echo usage: build.cmd ^<build name^> [components^|all] [target ...]
    exit /b 2
)
rem Windows' own architecture, from the registry: %PROCESSOR_ARCHITECTURE% says AMD64 in an emulated x64 shell.
set "MACHINE=rtx4070"
reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" /v PROCESSOR_ARCHITECTURE | findstr /i "ARM64" >nul && set "MACHINE=n1x"
rem CUDA 13.5: an unpacked copy if there is one, else the toolkit NVIDIA's installer set up
if "%MACHINE%"=="n1x" (
    call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsarm64.bat" >nul || exit /b 1
    set "CUDA_DIR=%USERPROFILE%\cuda-13.5"
) else (
    call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
    set "CUDA_DIR=%USERPROFILE%\cuda\13.5.1"
)
if not exist "%CUDA_DIR%\bin\nvcc.exe" set "CUDA_DIR=%CUDA_PATH_V13_5%"
if not exist "%CUDA_DIR%\bin\nvcc.exe" (
    echo CUDA 13.5 not found: install the CUDA Toolkit 13.5, or unpack it to %%USERPROFILE%%\cuda\13.5.1 ^(x64^) or %%USERPROFILE%%\cuda-13.5 ^(Arm64^)
    exit /b 1
)
set "CUDA_PATH=%CUDA_DIR%"
set "CUDAToolkit_ROOT=%CUDA_DIR%"
set "CUDACXX=%CUDA_DIR%\bin\nvcc.exe"
set "PATH=%CUDA_DIR%\bin;%CUDA_DIR%\bin\x64;%PATH%"
set "ROOT=%~dp0"
set "B=%ROOT%build\%~1"
set "COMP=%~2"
if "%COMP%"=="" set "COMP=all"
set "TARGETS="
:next
if "%~3"=="" goto run
set "TARGETS=%TARGETS% %~3"
shift /3
goto next
:run
if not exist "%B%\tmp" mkdir "%B%\tmp"
set "TEMP=%B%\tmp"
set "TMP=%B%\tmp"
rem NIBBLER_CMAKE_ARGS: more cmake options, e.g. -DNIBBLER_RELEASE=ON (tools\release\build-release.ps1)
cmake -S "%ROOT%." -B "%B%" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DNIBBLER_MACHINE=%MACHINE%" "-DFP4_COMPONENTS=%COMP%" %NIBBLER_CMAKE_ARGS% >"%B%\configure.log" 2>&1
if errorlevel 1 (
    type "%B%\configure.log"
    exit /b 1
)
if defined TARGETS (cmake --build "%B%" --target %TARGETS%) else (cmake --build "%B%")
exit /b %ERRORLEVEL%
