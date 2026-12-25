@echo off
rem wslgpu.cmd - runs a Linux GPU program in WSL through tools/gpu.sh; made to be started by gpu.ps1, which
rem then holds the Windows GPU lock around it:  pwsh -File tools\gpu.ps1 -TimeoutSec 120 tools\wslgpu.cmd <program> [args]
rem gpu.ps1 would take wsl.exe's own -d and -- as its parameters; here they are out of its sight.
rem NIBBLER_WSL_DISTRO names the distribution (default Ubuntu-24.04), NIBBLER_GPU_SEC the Linux side's time limit (default 110).
rem The WSL VM gives the RAM a model load took back to Windows only 15-20 s after the program ends, so a Windows GPU
rem program that takes the lock right after found too little free RAM (2026-12-22): the lock is held until the VM's
rem working set is back within 3 GB of what it was before, 45 s at most.
setlocal
if not defined NIBBLER_WSL_DISTRO set "NIBBLER_WSL_DISTRO=Ubuntu-24.04"
if not defined NIBBLER_GPU_SEC set "NIBBLER_GPU_SEC=110"
set "WSL_SET=[int64]((Get-Process vmmemWSL -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum).Sum)"
for /f %%m in ('pwsh -NoProfile -Command "%WSL_SET%"') do set "WSL_BEFORE=%%m"
wsl.exe -d %NIBBLER_WSL_DISTRO% --cd "%~dp0." -- bash ./gpu.sh -t %NIBBLER_GPU_SEC% %*
set "RC=%ERRORLEVEL%"
pwsh -NoProfile -Command "$b = [int64]$env:WSL_BEFORE; $t = Get-Date; while (((Get-Date) - $t).TotalSeconds -lt 45) { if (%WSL_SET% -le $b + 3GB) { break }; Start-Sleep 1 }"
exit /b %RC%
