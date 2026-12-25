# start_args_tests.ps1 - the two start scripts give the server the same arguments for the same settings.json:
# tools\start-nibbler.ps1 -PrintOnly against installer/linux/start-nibbler.sh --print-only (in WSL), the same words in
# the same order apart from quoting and the models folder's path. Both scripts sit in one stand-in installation under
# %TEMP% (empty bin\nibbler.exe and bin/nibbler); nothing is started, no GPU, no network.
#   pwsh -File tests\installer\start_args_tests.ps1        (and powershell.exe -File ..., as the start script runs in both)
param([string]$Distro = 'Ubuntu-24.04', [switch]$Keep)   # -Keep: leave the work folder for a look

$ErrorActionPreference = 'Stop'
$clock = [Diagnostics.Stopwatch]::StartNew()
$script:checks = 0; $script:fails = 0
function Expect([bool]$Ok, [string]$What, [string[]]$Detail = @()) {
    $script:checks++
    if ($Ok) { Write-Host "  ok    $What" }
    else { $script:fails++; Write-Host "  FAIL  $What" -ForegroundColor Red; foreach ($d in $Detail) { Write-Host "        | $d" } }
}

$Repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$Shell = (Get-Process -Id $PID).Path
Write-Host ("the start scripts' arguments, PowerShell {0} {1} against bash in WSL ({2})" -f $PSVersionTable.PSEdition, $PSVersionTable.PSVersion, $Distro)
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { Write-Host '  FAIL  no wsl.exe: start-nibbler.sh cannot run here' -ForegroundColor Red; exit 1 }
$Work = Join-Path ([IO.Path]::GetTempPath()) ('nibbler-args-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path (Join-Path $Work 'bin') | Out-Null
Copy-Item -LiteralPath (Join-Path $Repo 'tools\start-nibbler.ps1') -Destination $Work
Copy-Item -LiteralPath (Join-Path $Repo 'installer\linux\start-nibbler.sh') -Destination $Work
[IO.File]::WriteAllBytes((Join-Path $Work 'bin\nibbler.exe'), (New-Object byte[] 0))
[IO.File]::WriteAllBytes((Join-Path $Work 'bin\nibbler'), (New-Object byte[] 0))
$Full = [IO.Path]::GetFullPath($Work)
$LinuxWork = '/mnt/' + $Full.Substring(0, 1).ToLowerInvariant() + $Full.Substring(2).Replace('\', '/')

# The words of a command line: start-nibbler.ps1 quotes as PowerShell does ('a b', '' for a quote), start-nibbler.sh
# as a POSIX shell does ('a b', '\'' for a quote). The first word (the program) is left out, --models' path is MODELS.
function Split-PowerShell([string]$Line) {
    $words = @(foreach ($m in [regex]::Matches($Line, "'((?:[^']|'')*)'|(\S+)")) {
        if ($m.Groups[1].Success) { $m.Groups[1].Value.Replace("''", "'") } else { $m.Groups[2].Value }
    })
    return $words
}
function Split-Posix([string]$Line) {
    $words = New-Object Collections.Generic.List[string]
    $word = New-Object Text.StringBuilder; $inWord = $false; $quoted = $false
    for ($i = 0; $i -lt $Line.Length; $i++) {
        $c = $Line[$i]
        if ($quoted) { if ($c -eq "'") { $quoted = $false } else { [void]$word.Append($c) }; continue }
        if ($c -eq "'") { $quoted = $true; $inWord = $true }
        elseif ($c -eq '\' -and $i + 1 -lt $Line.Length) { $i++; [void]$word.Append($Line[$i]); $inWord = $true }
        elseif ($c -eq ' ' -or $c -eq "`t") { if ($inWord) { $words.Add($word.ToString()); [void]$word.Clear(); $inWord = $false } }
        else { [void]$word.Append($c); $inWord = $true }
    }
    if ($inWord) { $words.Add($word.ToString()) }
    return , $words.ToArray()
}
function Normalize([string[]]$Words) {
    $out = @($Words | Select-Object -Skip 1)
    for ($i = 0; $i -lt $out.Count - 1; $i++) { if ($out[$i] -eq '--models') { $out[$i + 1] = 'MODELS' } }
    return , $out
}

function Get-Arguments([string]$Json) {
    [IO.File]::WriteAllText((Join-Path $Work 'settings.json'), $Json)
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $ps = @(& $Shell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Work 'start-nibbler.ps1') -PrintOnly 2>&1 | ForEach-Object { "$_" })
    $psCode = $LASTEXITCODE
    $sh = @(& wsl.exe -d $Distro -- bash "$LinuxWork/start-nibbler.sh" --print-only 2>&1 | ForEach-Object { "$_" })
    $shCode = $LASTEXITCODE
    $ErrorActionPreference = $old
    $psLine = $ps | Where-Object { $_.StartsWith('nibbler.exe ') } | Select-Object -Last 1
    $shLine = $sh | Where-Object { $_.StartsWith('nibbler ') } | Select-Object -Last 1
    [pscustomobject]@{
        Ok = $psCode -eq 0 -and $shCode -eq 0 -and $psLine -and $shLine
        Ps = if ($psLine) { Normalize (Split-PowerShell $psLine) } else { @() }
        Sh = if ($shLine) { Normalize (Split-Posix $shLine) } else { @() }
        Raw = @("start-nibbler.ps1 (exit $psCode):") + $ps + @("start-nibbler.sh (exit $shCode):") + $sh
    }
}
# The options of keys the server no longer has (2026-12-22): a settings.json that still holds them must start the server,
# which ends on an unknown option, so neither script may pass one
$Removed = @('--prompt-r16', '--no-prompt-r16', '--prompt-hc2', '--no-prompt-hc2', '--prompt-gdnc', '--no-prompt-gdnc',
             '--prompt-k4x2', '--no-prompt-k4x2', '--prompt-a16', '--no-prompt-a16', '--late-system-as-user', '--build-info',
             '--hc2-level', '--sel8', '--block-verify', '--no-block-verify')
function Test-Same([string]$Name, [string]$Json, [string[]]$Has = @(), [string[]]$HasNot = @()) {
    $r = Get-Arguments $Json
    $same = $r.Ok -and (($r.Ps -join "`n") -ceq ($r.Sh -join "`n"))
    $detail = $r.Raw
    if ($r.Ok -and -not $same) {
        $detail = @(('start-nibbler.ps1: ' + ($r.Ps -join ' ')), ('start-nibbler.sh:  ' + ($r.Sh -join ' ')))
        for ($i = 0; $i -lt [Math]::Max($r.Ps.Count, $r.Sh.Count); $i++) {
            if ($r.Ps[$i] -cne $r.Sh[$i]) { $detail += "first difference at word ${i}: '$($r.Ps[$i])' against '$($r.Sh[$i])'"; break }
        }
    }
    Expect $same ("{0}: the same {1} words" -f $Name, $r.Ps.Count) $detail
    $line = ' ' + ($r.Ps -join ' ') + ' '
    foreach ($h in $Has) { Expect ($line.Contains(" $h ")) "${Name}: $h" @($line) }
    foreach ($h in $HasNot) { Expect (-not $line.Contains(" $h")) "${Name}: no $h" @($line) }
    $left = @($Removed | Where-Object { $line.Contains(" $_ ") })
    Expect ($left.Count -eq 0) "${Name}: no option of a removed key" @(('passed: ' + ($left -join ' ')), $line)
}

try {
    # Every key, set to on (or a value), with the keys of removed options; the W4 file does not exist on either side: a
    # note, not an option
    Test-Same 'all on' @'
{"port": 8123, "ctx": 524288, "slots": 4, "listen": "0.0.0.0", "apiKey": "se cret", "kvGib": 12.5, "promptK8": "off",
 "alias": "my 'model'", "images": true, "imageMaxPixels": 1048576, "imageCacheMib": 64, "imageFetch": true,
 "thinkingLoop": 0, "answerRoom": -1, "lateSystemAsUser": true, "allowedHosts": ["spark.local", "*"],
 "trustedOrigins": ["http://a"], "buildInfo": "x y", "promptChunk": 16384, "kv8": true, "promptR16": true,
 "promptHc2": true, "promptGdnc": true, "promptK4x2": true, "promptA16": true, "promptK8Min": 0, "copyWide": 128,
 "snapStride": 8192, "promptSliceMs": 600, "hostCacheGib": 8, "qsaKey16": true, "tablesGpu": true, "snapshots": 8,
 "w4File": "/nowhere/dense.safetensors", "w4": true, "k8Tma": true, "qfuse": true, "hc2Level": 3, "sel8": "v3",
 "pickParts": true, "ultra": true, "ngramSsd": true, "ngramCacheMib": 512, "gdn16": true, "blockVerify": true,
 "copyCorpusMib": 64, "sc5": true}
'@ @('--ultra', '--copy-corpus 64', '--sc5', '--gdn16', '--k8-tma', '--kv8', '--qsa-key16') @('--no-sc5', '--w4-file')
    # Every key, set to off (0, false, empty), with the keys of removed options
    Test-Same 'all off' @'
{"port": 8123, "ctx": 196608, "slots": 8, "listen": "127.0.0.1", "apiKey": "", "kvGib": 0, "alias": "",
 "images": false, "imageFetch": false, "thinkingLoop": 0, "answerRoom": 0, "lateSystemAsUser": false,
 "allowedHosts": [], "trustedOrigins": [], "buildInfo": "", "promptChunk": 0, "kv8": false, "promptR16": false,
 "promptHc2": false, "promptGdnc": false, "promptK4x2": false, "promptA16": false, "copyWide": 0, "snapStride": 0,
 "promptSliceMs": 0, "hostCacheGib": 0, "qsaKey16": false, "tablesGpu": false, "snapshots": 0, "w4": false,
 "k8Tma": false, "qfuse": false, "hc2Level": 2, "sel8": "v1", "pickParts": false, "ultra": false, "ngramSsd": false,
 "ngramCacheMib": 512, "gdn16": false, "blockVerify": false, "copyCorpusMib": 0, "sc5": false}
'@ @('--no-sc5', '--no-gdn16', '--no-w4', '--no-kv8', '--no-qsa-key16') @('--copy-corpus', '--ultra', '--sc5', '--ngram-cache-mib')
    # Only the keys of removed options: the defaults' command line, as with no keys
    Test-Same 'removed keys only' @'
{"lateSystemAsUser": true, "buildInfo": "x y", "promptR16": false, "promptHc2": false, "promptGdnc": false,
 "promptK4x2": false, "promptA16": false, "hc2Level": 2, "sel8": "v1", "blockVerify": true}
'@ @('--port 8085', '--host 127.0.0.1') @('--no-', '--kv8', '--ultra')
    Test-Same 'copyCorpusMib 64 only' '{"copyCorpusMib": 64}' @('--copy-corpus 64') @('--no-sc5', '--sc5')
    Test-Same 'sc5 false only' '{"sc5": false}' @('--no-sc5') @('--copy-corpus', '--sc5')
    Test-Same 'no keys' '{}' @() @('--copy-corpus', '--no-sc5', '--sc5', '--ultra')
} finally {
    if (-not $Keep) { Remove-Item -LiteralPath $Work -Recurse -Force -ErrorAction SilentlyContinue } else { Write-Host "kept $Work" }
}
Write-Host ("{0} checks, {1} failed, {2:N0} s" -f $script:checks, $script:fails, $clock.Elapsed.TotalSeconds)
exit $(if ($script:fails) { 1 } else { 0 })
