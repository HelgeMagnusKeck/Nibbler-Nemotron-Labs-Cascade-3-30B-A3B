# build-release.ps1 - builds nibbler.exe for other laptops into build\relbuild: NIBBLER_RELEASE on (no development
# folders compiled in, src/model/paths.h; no CUDA -lineinfo, whose line tables carry the source files' full paths),
# only the server and what it links. Then tools\release\package.ps1 makes the zip from it.
# Plain ASCII source; runs in Windows PowerShell 5.1 and pwsh 7.
#   build-release.ps1
param([string]$Name = 'relbuild')

$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# The components nibbler.exe needs (the test programs and labs are not built): the server, and the Cascade-3 engine
# (src/nh), linked only when it is in the build. The Qwen engine's parts are not in this fork's builds.
$Components = 'src/json+src/net+src/text+src/chat+src/media+src/grammar+src/server+src/model+src/nh/gemm+src/nh/fattn+' +
              'src/nh/sample+src/nh+src/nh/engine'
$before = $env:NIBBLER_CMAKE_ARGS
$env:NIBBLER_CMAKE_ARGS = '-DNIBBLER_RELEASE=ON'
try {
    # A build folder made without the option would keep its old cache: start it fresh.
    $bd = Join-Path $Repo "build\$Name"
    if (Test-Path -LiteralPath (Join-Path $bd 'CMakeCache.txt')) { Remove-Item -LiteralPath $bd -Recurse -Force }
    & cmd.exe /c "`"$Repo\build.cmd`" $Name $Components nibbler"
    if ($LASTEXITCODE -ne 0) { Write-Host "The release build failed (exit $LASTEXITCODE)." -ForegroundColor Red; exit 1 }
    # The Cascade-3 engine made it in (src/nh/engine): one of its error texts says so, a long one (a
    # compiler may store a short one in pieces). Without it only --fake would run.
    $exeBytes = [IO.File]::ReadAllBytes((Join-Path $bd 'bin\nibbler.exe'))
    if ([Text.Encoding]::ASCII.GetString($exeBytes).IndexOf('is not the drafter this server knows', [StringComparison]::Ordinal) -lt 0) {
        Write-Host 'The release build has no Cascade-3 engine (src/nh/engine): is it in the build?' -ForegroundColor Red
        exit 1
    }
} finally { $env:NIBBLER_CMAKE_ARGS = $before }
Write-Host "Release build: $bd\bin\nibbler.exe" -ForegroundColor Green
