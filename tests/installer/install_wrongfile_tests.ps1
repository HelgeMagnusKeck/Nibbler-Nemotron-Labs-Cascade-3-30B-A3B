# install_wrongfile_tests.ps1 - model files that are not the pinned ones (install.ps1): a file with a sha256 of the
# entry's "sha256Also" is kept, a wrong file in the user's model folder is left as it is unless -ReplaceModelFiles,
# and a file is only ever replaced by a complete, checked one (a failed download keeps the old file). End to end as
# install_modeldir_tests.ps1 does it: the real script installs a stand-in package (whoami.exe as nibbler.exe, model
# files of a few bytes) into folders under %TEMP%; downloads come from a file server on 127.0.0.1 (NIBBLER_HF_BASE).
# No GPU, no shortcuts, nothing outside %TEMP% is touched.
#   pwsh -File tests\installer\install_wrongfile_tests.ps1        (and powershell.exe -File ...)
param([switch]$Keep)   # -Keep: leave the work folder for a look

$ErrorActionPreference = 'Stop'
$clock = [Diagnostics.Stopwatch]::StartNew()
$script:checks = 0; $script:fails = 0; $script:last = $null
function Expect([bool]$Ok, [string]$What) {
    $script:checks++
    if ($Ok) { Write-Host "  ok    $What" }
    else {
        $script:fails++; Write-Host "  FAIL  $What" -ForegroundColor Red
        if ($script:last) { Write-Host ("        the script's output (exit {0}):" -f $script:last.Code); $script:last.Text -split "`n" | ForEach-Object { Write-Host "        | $_" }; $script:last = $null }
    }
}
function Has([string]$Text, [string]$Part) { return $Text.IndexOf($Part, [StringComparison]::OrdinalIgnoreCase) -ge 0 }

$Repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$Shell = (Get-Process -Id $PID).Path
Write-Host ("model files that are not the pinned ones, PowerShell {0} {1}" -f $PSVersionTable.PSEdition, $PSVersionTable.PSVersion)
$Work = Join-Path ([IO.Path]::GetTempPath()) ('nibbler-wrongfile-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $Work | Out-Null

# ---- Model files of a few bytes; the shard in two known versions of the same size ------------------------------------
$sha256 = [Security.Cryptography.SHA256]::Create()
function Body([string]$Text, [int]$Times) { [Text.Encoding]::ASCII.GetBytes($Text * $Times) }
function Sha([byte[]]$Bytes) { -join ($sha256.ComputeHash($Bytes) | ForEach-Object { $_.ToString('x2') }) }
function Put([string]$Path, [byte[]]$Bytes) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Path) | Out-Null
    [IO.File]::WriteAllBytes($Path, $Bytes)
}
function Entry([string]$Dir, [string]$Name, [byte[]]$Bytes) {
    [ordered]@{ dir = $Dir; name = $Name; size = $Bytes.Length; sha256 = (Sha $Bytes)
                source = [ordered]@{ repo = 'example/test'; commit = '0000000'; path = $Name } }
}
$Cp = 'qwen4-nvfp4'
$Shard = 'model-00001-of-00001.safetensors'
$data = [ordered]@{
    drafterConfig = Body 'drafter config ' 3; drafter = Body 'drafter weights ' 400; side = Body 'side file ' 300
    config = Body 'nvidia config ' 5; tokenizer = Body 'tokenizer ' 50
    shard = Body 'nvidia shard ' 900          # the pinned version
    newer = Body 'NVIDIA SHARD ' 900          # another known version: same size, another sha256 ("sha256Also")
}
$wrong = [byte[]]$data.shard.Clone(); $wrong[10] = 0x58   # neither
function Manifest([bool]$WithAlso) {
    $shardEntry = Entry $Cp $Shard $data.shard
    if ($WithAlso) {
        # as installer\models.json has it: after "sha256", one more value; the case of the hex does not matter
        $e = [ordered]@{}
        foreach ($k in $shardEntry.Keys) { $e[$k] = $shardEntry[$k]; if ($k -eq 'sha256') { $e['sha256Also'] = @((Sha $data.newer).ToUpperInvariant()) } }
        $shardEntry = $e
    }
    $nvidia = @((Entry $Cp 'config.json' $data.config), (Entry $Cp 'tiktoken.model' $data.tokenizer), $shardEntry)
    [ordered]@{
        format = 1
        files = @($nvidia) + @((Entry 'dflash2' 'config.json' $data.drafterConfig), (Entry 'dflash2' 'model.safetensors' $data.drafter),
                               (Entry 'w4' 'dense-nvfp4.safetensors' $data.side))
        checkpoints = [ordered]@{ dir = $Cp; default = 'nvidia'; choices = @(
            [ordered]@{ id = 'nvidia'; name = 'NVIDIA'; repo = 'example/test'; detail = ''; files = $nvidia }) }
    }
}

# ---- Two packages: the repository's scripts with this version's models.json, and with one without "sha256Also" -----
function New-Package([string]$Folder, $Manifest) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Folder 'bin') | Out-Null
    foreach ($f in 'installer\install.ps1', 'installer\uninstall.ps1', 'installer\THIRD-PARTY-NOTICES.md', 'tools\start-nibbler.ps1',
                   'tools\stop-nibbler.ps1', 'tools\banner.ps1', 'tools\Start Nibbler.cmd', 'tools\Stop Nibbler.cmd',
                   'installer\Uninstall Nibbler.cmd', 'LICENSE') {
        Copy-Item -LiteralPath (Join-Path $Repo $f) -Destination (Join-Path $Folder (Split-Path -Leaf $f))
    }
    Copy-Item -LiteralPath (Join-Path $env:SystemRoot 'System32\whoami.exe') -Destination (Join-Path $Folder 'bin\nibbler.exe')
    [IO.File]::WriteAllText((Join-Path $Folder 'models.json'), ($Manifest | ConvertTo-Json -Depth 8))
    [IO.File]::WriteAllText((Join-Path $Folder 'package.json'), '{"version": "0.0.0", "commit": "test"}')
}
$PkgNew = Join-Path $Work 'package'
$PkgOld = Join-Path $Work 'package-old'
New-Package $PkgNew (Manifest $true)
New-Package $PkgOld (Manifest $false)

# The drafter and the side file always come from -Source; the checkpoint from the hub or another -Source
$Src = Join-Path $Work 'source'
Put (Join-Path $Src 'dflash2\config.json') $data.drafterConfig
Put (Join-Path $Src 'dflash2\model.safetensors') $data.drafter
Put (Join-Path $Src 'w4\dense-nvfp4.safetensors') $data.side
$SrcAll = Join-Path $Work 'source-all'
Copy-Item -LiteralPath $Src -Destination $SrcAll -Recurse
Put (Join-Path $SrcAll "nvidia\config.json") $data.config
Put (Join-Path $SrcAll "nvidia\tiktoken.model") $data.tokenizer
Put (Join-Path $SrcAll "nvidia\$Shard") $data.shard
$SrcNewer = Join-Path $Work 'source-newer'
Copy-Item -LiteralPath $Src -Destination $SrcNewer -Recurse
Put (Join-Path $SrcNewer "nvidia\config.json") $data.config
Put (Join-Path $SrcNewer "nvidia\tiktoken.model") $data.tokenizer
Put (Join-Path $SrcNewer "nvidia\$Shard") $data.newer

# The file server: GET and HEAD of a file of $Served by its last path part (the pinned versions only)
$Served = Join-Path $Work 'served'
Put (Join-Path $Served 'config.json') $data.config
Put (Join-Path $Served 'tiktoken.model') $data.tokenizer
Put (Join-Path $Served $Shard) $data.shard
$listener = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Loopback, 0)
$listener.Start()
$port = $listener.LocalEndpoint.Port
$server = [PowerShell]::Create()
[void]$server.AddScript({
    param($listener, $root)
    while ($true) {
        try { $client = $listener.AcceptTcpClient() } catch { break }
        try {
            $stream = $client.GetStream()
            $reader = New-Object IO.StreamReader($stream, [Text.Encoding]::ASCII, $false, 4096, $true)
            $line = $reader.ReadLine()
            while ($true) { $h = $reader.ReadLine(); if ($null -eq $h -or $h -eq '') { break } }
            $name = ''
            if ($line -match '^(GET|HEAD) \S*/([^/\s?]+) ') { $name = [Uri]::UnescapeDataString($Matches[2]) }
            $file = Join-Path $root $name
            if ($name -and (Test-Path -LiteralPath $file -PathType Leaf)) {
                $body = [IO.File]::ReadAllBytes($file)
                $head = "HTTP/1.1 200 OK`r`nContent-Length: $($body.Length)`r`nContent-Type: application/octet-stream`r`nConnection: close`r`n`r`n"
            } else { $body = New-Object byte[] 0; $head = "HTTP/1.1 404 Not Found`r`nContent-Length: 0`r`nConnection: close`r`n`r`n" }
            $hb = [Text.Encoding]::ASCII.GetBytes($head)
            $stream.Write($hb, 0, $hb.Length)
            if ($line -like 'GET *' -and $body.Length) { $stream.Write($body, 0, $body.Length) }
            $stream.Flush()
        } catch { } finally { $client.Close() }
    }
}).AddArgument($listener).AddArgument($Served)
$serving = $server.BeginInvoke()
$Hub = "http://127.0.0.1:$port"
$NoHub = 'http://127.0.0.1:9'   # nothing listens there: a download that is tried fails at once

function Invoke-Script([string]$Script, [string[]]$Arguments) {
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $Script) + $Arguments
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $out = & $Shell @a 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    $script:last = [pscustomobject]@{ Code = $code; Text = ($out -join "`n") }
    return $script:last
}
function Install([string]$Pkg, [string]$Target, [string]$From, [string[]]$More = @()) {
    $env:NIBBLER_HF_BASE = $From
    try {
        Invoke-Script (Join-Path $Pkg 'install.ps1') (@('-Target', $Target, '-Unattended', '-NoShortcuts', '-Force',
            '-MinDiskGB', '0.001', '-MinRamGB', '1', '-MinShareGB', '1') + $More)
    } finally { $env:NIBBLER_HF_BASE = $null }
}
function Same([string]$Path, [byte[]]$Bytes) { (Test-Path -LiteralPath $Path) -and ((Sha ([IO.File]::ReadAllBytes($Path))) -eq (Sha $Bytes)) }
function Stamp([string]$Path) { (Get-Item -LiteralPath $Path).LastWriteTimeUtc.Ticks }
function Cached([string]$Target) { (Get-Content -Raw -LiteralPath (Join-Path $Target 'models\.verified.json') | ConvertFrom-Json)."$Cp/$Shard".sha256 }
# curl.exe goes on with an empty .part; BITS would need byte ranges, which this server does not answer
function Prime([string]$Path) { Put "$Path.part" (New-Object byte[] 0) }
function Put-Checkpoint([string]$Folder, [byte[]]$ShardBytes) {
    Put (Join-Path $Folder 'config.json') $data.config
    Put (Join-Path $Folder 'tiktoken.model') $data.tokenizer
    Put (Join-Path $Folder $Shard) $ShardBytes
    (Get-Item -LiteralPath (Join-Path $Folder $Shard)).LastWriteTimeUtc = [DateTime]::UtcNow.AddMinutes(-5)
}

try {
    # ---- A: the other known version of the shard in the user's model folder ----------------------------------------
    Write-Host 'A: a model folder with the other known version of the shard ("sha256Also")'
    $Mine = Join-Path $Work 'My models\qwen'
    Put-Checkpoint $Mine $data.newer
    $minePath = Join-Path $Mine $Shard
    $mineStamp = Stamp $minePath
    $A = Join-Path $Work 'install-a'
    $r = Install $PkgNew $A $NoHub @('-ModelDir', $Mine, '-Source', $Src)
    Expect ($r.Code -eq 0 -and (Has $r.Text "ok       $Cp/$Shard (another known version of this file)")) 'it is kept, as another known version of the file'
    Expect ((Same $minePath $data.newer) -and (Stamp $minePath) -eq $mineStamp) 'the file is as it was'
    Expect ((Cached $A) -eq (Sha $data.newer)) 'the checked-files cache holds the sha256 it has'
    $r = Install $PkgNew $A $NoHub
    Expect ($r.Code -eq 0 -and (Has $r.Text "ok       $Cp/$Shard (checked before)") -and (Has $r.Text '6 model files kept, 0 fetched')) 'a rerun trusts it as checked before'

    # ---- B: the same folder with a models.json that does not know "sha256Also" (an older one) ----------------------
    Write-Host 'B: a models.json without "sha256Also"'
    # an empty .part as a download that had begun leaves one: were the file fetched, curl.exe would go on with it
    Prime $minePath
    $r = Install $PkgOld $A $Hub
    Expect ($r.Code -eq 1 -and (Has $r.Text "WRONG    $Cp/$Shard (sha256 differs from this version's file): it is in your model folder, so it was left as it is")) 'the install reads it; the file is wrong to it, named, and the install ends with 1'
    Expect ((Has $r.Text "           $minePath") -and (Has $r.Text "the right file: $Hub/example/test/resolve/0000000/$Shard")) 'the lines below give its path and where the right file is'
    Expect ((Has $r.Text "Left as they are in your model folder $Mine (the installer never deletes or overwrites a file there on its own): $Shard.") -and
            (Has $r.Text 'run the installer again with -ReplaceModelFiles') -and -not (Has $r.Text 'Run the installer again to retry')) 'the last lines say what to do (no download to retry)'
    Expect ((Same $minePath $data.newer) -and (Stamp $minePath) -eq $mineStamp -and (Get-Item -LiteralPath "$minePath.part").Length -eq 0 -and
            -not (Has $r.Text '  download ')) 'the file is as it was, and nothing was downloaded, though the hub has the pinned one'
    Expect ((Has $r.Text "ok       $Cp/config.json") -and (Has $r.Text 'ok       dflash2/model.safetensors')) 'the other files are kept as before'

    # ---- C: a file of another size in the model folder; -ReplaceModelFiles with a download that fails, then works -----
    Write-Host 'C: a file of another size in the model folder, -ReplaceModelFiles'
    $short = Body 'short ' 10
    [IO.File]::WriteAllBytes($minePath, $short)
    $r = Install $PkgNew $A $Hub
    Expect ($r.Code -eq 1 -and (Has $r.Text "WRONG    $Cp/$Shard (60 bytes, this version's file has $($data.shard.Length)): it is in your model folder, so it was left as it is")) 'it is named with both sizes, and the install ends with 1'
    Expect ((Same $minePath $short) -and (Get-Item -LiteralPath "$minePath.part").Length -eq 0 -and -not (Has $r.Text '  download ')) 'it is left as it is, nothing downloaded'
    $r = Install $PkgNew $A $NoHub @('-ReplaceModelFiles')
    Expect ($r.Code -eq 1 -and (Has $r.Text "replace  $Cp/$Shard (60 bytes") -and (Has $r.Text 'curl.exe stopped')) '-ReplaceModelFiles with a download that fails: the install ends with 1'
    Expect (Same $minePath $short) 'the old file is still there, unchanged'
    Expect ((Has $r.Text 'Run the installer again to retry') -and -not (Has $r.Text 'Left as they are')) 'the last lines say to retry'
    Prime $minePath
    $r = Install $PkgNew $A $Hub @('-ReplaceModelFiles')
    Expect ($r.Code -eq 0 -and (Has $r.Text "fetched  $Cp/$Shard")) 'with a download that works it is replaced'
    Expect ((Same $minePath $data.shard) -and -not (Test-Path -LiteralPath "$minePath.part") -and (Cached $A) -eq (Sha $data.shard)) 'by the pinned version; no .part is left'

    # ---- D: the install folder's own copy: the other version from -Source, a wrong file that is repaired -------------
    Write-Host 'D: the install folder''s own checkpoint'
    $D = Join-Path $Work 'install-d'
    $own = Join-Path $D "models\$Cp\$Shard"
    $r = Install $PkgNew $D $NoHub @('-Source', $SrcNewer)
    Expect ($r.Code -eq 0 -and (Has $r.Text "copied   $Cp/$Shard") -and (Same $own $data.newer) -and (Cached $D) -eq (Sha $data.newer)) 'a copy of the other known version under -Source is taken'
    [IO.File]::WriteAllBytes($own, $wrong)
    (Get-Item -LiteralPath $own).LastWriteTimeUtc = [DateTime]::UtcNow.AddMinutes(-5)
    Prime $own
    $r = Install $PkgNew $D $NoHub
    Expect ($r.Code -eq 1 -and (Has $r.Text "replace  $Cp/$Shard (sha256 differs") -and -not (Has $r.Text 'WRONG    ')) 'a wrong file there is to be replaced (no -ReplaceModelFiles needed); the download fails'
    Expect (Same $own $wrong) 'the old file stays until a new one is complete'
    Prime $own
    $r = Install $PkgNew $D $Hub
    Expect ($r.Code -eq 0 -and (Has $r.Text "fetched  $Cp/$Shard") -and (Same $own $data.shard) -and -not (Test-Path -LiteralPath "$own.part")) 'then it is replaced by the download'

    # ---- E: -Link over a wrong file, and a .part that is a hard link to a file of -Source --------------------------
    Write-Host 'E: hard links'
    $srcShard = Join-Path $SrcAll "nvidia\$Shard"
    [IO.File]::WriteAllBytes($own, $wrong)
    (Get-Item -LiteralPath $own).LastWriteTimeUtc = [DateTime]::UtcNow.AddMinutes(-5)
    $r = Install $PkgNew $D $NoHub @('-Source', $SrcAll, '-Link')
    $links = @(& fsutil.exe hardlink list $own 2>$null).Count
    Expect ($r.Code -eq 0 -and (Has $r.Text "linked   $Cp/$Shard") -and (Same $own $data.shard) -and $links -ge 2) '-Link replaces a wrong file with a hard link to the right one'
    Expect ((Same $srcShard $data.shard) -and -not (Test-Path -LiteralPath "$own.part")) 'the file of -Source is unchanged; no .part is left'
    # a .part an interrupted -Link run left: a hard link to the file of -Source. A copy must not write into it.
    Remove-Item -LiteralPath $own -Force
    New-Item -ItemType HardLink -Path "$own.part" -Value $srcShard | Out-Null
    $r = Install $PkgNew $D $NoHub @('-Source', $SrcAll)
    Expect ($r.Code -eq 0 -and (Has $r.Text "copied   $Cp/$Shard") -and (Same $own $data.shard)) 'with a .part that is a hard link to the file of -Source, the copy is made'
    Expect ((Same $srcShard $data.shard) -and @(& fsutil.exe hardlink list $own 2>$null).Count -eq 1) 'and the file of -Source is unchanged (the .part was unlinked, not written into)'
} finally {
    $listener.Stop(); $server.Dispose()
}

if (-not $Keep) { Remove-Item -LiteralPath $Work -Recurse -Force -ErrorAction SilentlyContinue } else { Write-Host "kept $Work" }
Write-Host ("{0} checks, {1} failed, {2:N0} s" -f $script:checks, $script:fails, $clock.Elapsed.TotalSeconds)
exit $(if ($script:fails) { 1 } else { 0 })
