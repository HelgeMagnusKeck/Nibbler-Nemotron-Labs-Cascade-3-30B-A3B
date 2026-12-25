# wsl-models.ps1 - copies the model files the Linux tests read onto WSL's own disk (~/models): through /mnt a checkpoint
# loads at 0.22 GB/s, from WSL's ext4 at 8 GB/s. These copies are the one exception to "no copies of the model files".
# It copies what is missing or differs in size or time and deletes nothing: a tar stream through wsl.exe (600 MB/s; cp
# through /mnt manages 95).
#   pwsh -File tools\wsl-models.ps1 [-Model <folder>] [-Drafter <folder>] [-DryRun]
# Default: the folders NIBBLER_MODEL_DIR and NIBBLER_DRAFTER_DIR name.
param(
    [string]$Model = $env:NIBBLER_MODEL_DIR,
    [string]$Drafter = $env:NIBBLER_DRAFTER_DIR,
    [switch]$DryRun,
    [string]$Distro = 'Ubuntu-24.04'
)
$ErrorActionPreference = 'Stop'
$sets = @(
    @{ Src = $Model; Dst = 'cascade3-nvfp4' },
    @{ Src = $Drafter; Dst = 'cascade3-dflash2' }
)
# -e runs the program without a shell: its arguments arrive as given (wsl.exe -- would hand them to bash).
$home_ = (& wsl.exe -d $Distro -e sh -c 'echo $HOME').Trim()
if (-not $home_) { throw "WSL ($Distro) gives no home folder" }
$root = "$home_/models"

function Get-LinuxFiles([string]$dir) {
    $map = @{}
    $lines = & wsl.exe -d $Distro -e find $dir -type f -printf '%P\t%s\t%T@\n' 2>$null
    foreach ($l in $lines) {
        $p = $l -split "`t"
        if ($p.Count -eq 3) { $map[$p[0]] = @([int64]$p[1], [int64][math]::Floor([double]$p[2])) }
    }
    return $map
}

$total = 0L; $t0 = Get-Date; $bad = 0
foreach ($s in $sets) {
    if (-not $s.Src) { "skip $($s.Dst): no folder named"; continue }
    if (-not (Test-Path $s.Src)) { "skip $($s.Dst): $($s.Src) not found"; continue }
    $dst = "$root/$($s.Dst)"
    # Python files of a checkpoint folder are reference code: no test reads them.
    $files = @(Get-ChildItem $s.Src -Recurse -File | Where-Object { $_.Extension -ne '.py' -and $_.FullName -notmatch '\\\.cache\\' })
    $have = Get-LinuxFiles $dst
    $todo = @(); $bytes = 0L
    foreach ($f in $files) {
        $rel = $f.FullName.Substring($s.Src.TrimEnd('\').Length + 1).Replace('\', '/')
        $mt = [DateTimeOffset]::new($f.LastWriteTimeUtc).ToUnixTimeSeconds()
        $h = $have[$rel]
        if ($h -and $h[0] -eq $f.Length -and $h[1] -eq $mt) { continue }
        $todo += $rel; $bytes += $f.Length
    }
    "{0}: {1} files, {2} to copy ({3:N1} GB)" -f $s.Dst, $files.Count, $todo.Count, ($bytes / 1e9)
    if (-not $todo -or $DryRun) { continue }
    $list = Join-Path $env:TEMP "wsl-models-$PID.txt"
    [IO.File]::WriteAllText($list, ($todo -join "`n") + "`n")   # LF: tar takes a CR as part of the name
    & wsl.exe -d $Distro -e mkdir -p $dst
    $t = Get-Date
    # cmd's pipe carries the bytes unchanged; tar keeps the times, which the next run compares
    & cmd.exe /c "tar.exe -cf - -C `"$($s.Src)`" -T `"$list`" | wsl.exe -d $Distro -e tar -xf - -C `"$dst`""
    if ($LASTEXITCODE -ne 0) { throw "copy of $($s.Dst) failed (exit $LASTEXITCODE)" }
    Remove-Item $list
    $sec = ((Get-Date) - $t).TotalSeconds
    "  copied in {0:N0} s, {1:N0} MB/s" -f $sec, ($bytes / [math]::Max($sec, 0.001) / 1e6)
    $total += $bytes
    $have = Get-LinuxFiles $dst
    foreach ($f in $files) {
        $rel = $f.FullName.Substring($s.Src.TrimEnd('\').Length + 1).Replace('\', '/')
        $h = $have[$rel]
        if (-not $h -or $h[0] -ne $f.Length) { $bad++; "  WRONG SIZE: $rel" }
    }
}
& wsl.exe -d $Distro -e sync
"done: {0:N1} GB copied in {1:N0} s; {2} files wrong" -f ($total / 1e9), ((Get-Date) - $t0).TotalSeconds, $bad
"Linux tests: NIBBLER_MODEL_DIR=$root/cascade3-nvfp4 NIBBLER_DRAFTER_DIR=$root/cascade3-dflash2"
exit [int]($bad -gt 0)
