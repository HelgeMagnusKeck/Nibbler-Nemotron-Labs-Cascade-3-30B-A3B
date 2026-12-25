# Starts the Nibbler server in its own window and waits until it answers.
# The window shows the server's output and stays open if the server ends (so an error stays
# readable); stop-nibbler.ps1 closes it. Runs in Windows PowerShell 5.1 and pwsh.
#   start-nibbler.ps1                  the newest build under build\, settings below
#   start-nibbler.ps1 -Build int17     the build in build\int17
#   start-nibbler.ps1 -Port 8086       another port (one server per port)
#   start-nibbler.ps1 -PromptK8 off    prompt chunks on the 4-bit weights like decoding (faster writing after short
#                                      prompts, ~6 % slower reading); on: the 8-bit prompt path; empty: the build's default
#   start-nibbler.ps1 -Minimized       the server window starts minimized (the installer's sign-in entry uses it)
#   start-nibbler.ps1 -KvGib 4         memory for the conversation cache in GiB; 0 (default): auto, 4 GiB plus the free
#                                      GPU share above the model and a reserve, at most 16 (64 GB share: 16); less than
#                                      4 when even that does not fit (a 32 GB share with the image support: 3.7)
#   start-nibbler.ps1 -ModelDir <dir>  another checkpoint folder (e.g. NVIDIA's 4 shards); drafter and W4 from the root;
#                                      installed: settings.json "modelDir", the model folder the installer's -ModelDir
#                                      or the Nibbler app's setup chose
#   start-nibbler.ps1 -PrintOnly       prints nibbler.exe's arguments and starts nothing (for tests)
#   start-nibbler.ps1 -W4File <path>   another dense W4 side file (dense-nvfp4.safetensors), e.g. this machine's own
#   start-nibbler.ps1 -NoW4            without the dense W4 side file (--no-w4): the dense matrices in 8-bit, slower
#                                      writing; the file is not read and need not be there. Wins over -W4File;
#                                      installed: settings.json "w4": false
#   start-nibbler.ps1 -PromptChunk 16384  long prompts in 16K chunks (maybe 1-2 % faster reading, ~1.2 GB more GPU memory)
#   start-nibbler.ps1 -NoKv8           the conversation cache in 16-bit (--no-kv8; the server's default since 2026-12-20 is
#                                      8-bit codes: long prompts read faster, 1.86x the tokens, writing about the same)
#   start-nibbler.ps1 -PromptK8Min 0   prompts of this many tokens and more read on the 8-bit path (--prompt-k8-min;
#                                      default 4096, 0: every prompt): short prompts read 10-20 % faster, writing
#                                      about the same
#   start-nibbler.ps1 -CopyWide 0      after a confirmed copy from the prompt, one request's round may verify up to
#                                      this many rows (--copy-wide; 0 off, 64, 128; the server's default since
#                                      2026-12-20 is 128): with 128 rewrites and edits 8-61 % faster, other writing
#                                      unchanged; greedy output the same; 0 saves 0.6 GB of the GPU share
#   start-nibbler.ps1 -SnapStride 0    long reads also keep a snapshot every this many tokens and where a prompt
#                                      leaves the cached prefix (--snap-stride; 0 off; the server's default since
#                                      2026-12-20 is 8192): a new question about the same long document resumes near
#                                      its end instead of reading it again
#   start-nibbler.ps1 -PromptSliceMs 600  while other requests write, a prompt read goes on for up to this many ms
#                                      between two of their rounds (--prompt-slice-ms; 0: one chunk part per round, the
#                                      default): many agents with long prompts get their first tokens sooner
#   start-nibbler.ps1 -HostCacheGib 8  keep conversations the GPU cache evicts in this many GiB of Windows RAM (pinned,
#                                      taken at start; --host-cache-gib; 0 off): a later turn copies them back instead
#                                      of reading the prompt again, the same tokens
#   start-nibbler.ps1 -NoQsaKey16      decode selects the attention's keys from the 32-bit index keys alone
#                                      (--no-qsa-key16; the server's default since 2026-12-20 is a 16-bit copy, +660 B
#                                      per token inside the KV pool: faster writing at long context, the same tokens)
#   start-nibbler.ps1 -TablesGpu       experimental, for 64 GB machines: the lookup tables (embedding, n-gram table, codebooks;
#                                      20.3 GiB) in the GPU share instead of pinned Windows RAM (--tables-gpu), for
#                                      when Windows lets the GPU map too little of its RAM; the share needs ~20 GiB more
#   start-nibbler.ps1 -NgramSsd        for 64 GB machines: the 19 GiB n-gram table stays in the checkpoint files on the
#                                      SSD behind a page cache (--ngram-ssd; -NgramCacheMib N, default 1024): about 18 GB
#                                      less Windows RAM, writing about 9 % and long reads about 15 % slower, the same tokens
#   start-nibbler.ps1 -Snapshots 8     the snapshot pool's entries (--snapshots; resume points of the conversation
#                                      cache, 74.4 MiB of pinned RAM each; 0 none); -1: auto (the default)
#   start-nibbler.ps1 -NoK8Tma         the kernel forms of 2026-12-21 back to the ones before them, for a machine where a
#   start-nibbler.ps1 -NoQfuse         new kernel misbehaves (the same tokens, reads 1-3 % slower each): --no-k8-tma,
#   start-nibbler.ps1 -NoPickParts     --no-qfuse, --no-pick-parts (writing beyond 256K tokens of context); installed:
#                                      settings.json "k8Tma": false, "qfuse": false, "pickParts": false
#   start-nibbler.ps1 -Ultra           Ultra mode (--ultra): speed levers that change the written text a little (lossy
#                                      draft acceptance on greedy requests); default off;
#                                      installed: settings.json "ultra": true
#   start-nibbler.ps1 -CopyCorpusMib 64  earlier requests' new prompt text and replies as lookup drafts for later ones
#                                      (--copy-corpus N MiB, 1..4096; exact; default 0, off: a timing side channel
#                                      between the server's users); installed: settings.json "copyCorpusMib": 64
#   start-nibbler.ps1 -NoSc5           the routed experts' block scales as loaded instead of 5-bit codes (--no-sc5; the
#                                      same tokens, ~4 % more expert bytes per round; the server's default is the
#                                      codes); installed: settings.json "sc5": false
# Installed by installer\install.ps1 (bin\nibbler.exe next to this script): that nibbler.exe, the model files in
# models\, the defaults from settings.json (the options above still win), the log in logs\nibbler-<port>.log.
# settings.json keys, as the Nibbler app's settings page writes them: port, ctx, slots, listen, apiKey, kvGib, w4File,
# w4 (false: --no-w4, no side file; absent or true: the side file is used),
# modelDir (the folder that holds the checkpoint's files when they are not in models\qwen4-nvfp4: --model-dir),
# promptK8 ("on"/"off"), alias, images (false: --no-vision), imageMaxPixels, imageCacheMib, imageFetch (false:
# --no-image-fetch), thinkingLoop, answerRoom, allowedHosts and trustedOrigins (lists),
# promptChunk (16384: long prompts in 16K chunks, ~1.2 GB more GPU memory; absent or 0: the server's 8,192), kv8 (true:
# the conversation cache as 8-bit codes; on by default since 2026-12-20, as qsaKey16), promptK8Min (tokens,
# --prompt-k8-min; absent: the server's 4,096), copyWide (rows, --copy-wide; 0 off; absent: the server's 128), snapStride (tokens,
# --snap-stride; 0 off; absent: the server's 8,192), promptSliceMs (ms, --prompt-slice-ms; absent or 0: the server's default), hostCacheGib (GiB of Windows RAM, --host-cache-gib; absent or 0: off),
# qsaKey16 (false: --no-qsa-key16), tablesGpu (true: --tables-gpu, experimental, for 64 GB machines), ngramSsd (true:
# --ngram-ssd) and ngramCacheMib (MiB, --ngram-cache-mib; with ngramSsd only), gdn16 (true: --gdn16, Ultra mode),
# snapshots (entries, --snapshots; absent: auto); the kernel forms of 2026-12-21, on by default: k8Tma, qfuse and
# pickParts (false: --no-k8-tma, --no-qfuse, --no-pick-parts); ultra (true: --ultra, Ultra mode; absent or false:
# off); copyCorpusMib (MiB, --copy-corpus; absent or 0: off); sc5 (false: --no-sc5; on by default);
# a key that is absent leaves the server default. Keys of options the server no longer has are ignored: promptR16,
# promptHc2, promptGdnc, promptK4x2, promptA16 (those forms are always on), lateSystemAsUser, buildInfo, hc2Level,
# sel8 and blockVerify.
param(
    [string]$Build = '',        # a folder under build\; empty: the newest build that has bin\nibbler.exe
    [int]$Port     = 8085,
    [int]$Ctx      = 196608,    # 192K
    [int]$Slots    = 1,         # requests at once, up to 8 on the N1X: each takes a cache of $Ctx tokens (3 KB a token)
    [double]$KvGib = 0,         # conversation cache (KV pool) in GiB; 0: auto from the free GPU share (4..16)
    [string]$Listen = '127.0.0.1',   # 0.0.0.0 for the LAN (then also set an API key below)
    [string]$ApiKey = '',       # empty: no key
    [ValidateSet('', 'on', 'off')][string]$PromptK8 = '',  # NIBBLER_PROMPT_K8 for this server; empty: the build's default
    [string]$Models = '',       # a models root (qwen4-nvfp4, dflash2, w4) for a repository build, e.g. an installation's
                                # %LOCALAPPDATA%\Nibbler\models; empty: the build's development folders (src/model/paths.h)
    [string]$W4File = '',       # the dense W4 side file (dense-nvfp4.safetensors) instead of the models root's (--w4-file);
                                # installed: settings.json "w4File", as the Nibbler app passes it
    [switch]$NoW4,              # dense_w4 off (--no-w4): the side file is not read; installed: settings.json "w4": false
    [string]$ModelDir = '',     # another checkpoint folder (--model-dir) instead of the models root's qwen4-nvfp4
    [int]$PromptChunk = 0,      # largest prompt chunk (--prompt-chunk): 16384 reads long prompts faster for ~1.2 GB more GPU memory;
                                # 0: the server's default (8,192); installed: settings.json "promptChunk"
    [switch]$Kv8,               # the conversation cache as 8-bit codes (--kv8, the server's default since 2026-12-20):
                                # long prompts read faster, writing about the same; installed: settings.json "kv8": true
    [switch]$NoKv8,             # the conversation cache in 16-bit (--no-kv8); installed: settings.json "kv8": false
    [int]$PromptK8Min = -1,     # prompts of this many tokens and more read on the 8-bit path (--prompt-k8-min; 0: every
                                # prompt); -1: the server's default (4,096); installed: settings.json "promptK8Min"
    [int]$CopyWide = -1,        # wide copy rounds: 0 off, 64 or 128 rows (--copy-wide); -1: the server's default (128);
                                # installed: settings.json "copyWide"
    [int]$SnapStride = -1,      # snapshots along long reads every this many tokens (--snap-stride; 0 off); -1: the
                                # server's default (8,192); installed: settings.json "snapStride"
    [double]$PromptSliceMs = -1,  # prompt work between two decode rounds in ms (--prompt-slice-ms; 0: one chunk part);
                                # -1: the server's default (0); installed: settings.json "promptSliceMs"
    [double]$HostCacheGib = -1, # host tier of the conversation cache in GiB of Windows RAM (--host-cache-gib); 0 off,
                                # -1: the server's default (off); installed: settings.json "hostCacheGib"
    # Key16 is on by default since 2026-12-20: -NoQsaKey16 (settings.json false) turns it off; the plain switch
    # (settings.json true) says on explicitly, as older servers needed
    [switch]$QsaKey16,          # decode selects from a 16-bit copy of the attention index keys (--qsa-key16): faster
                                # writing at long context, same tokens; the server's default
    [switch]$NoQsaKey16,        # no 16-bit copy (--no-qsa-key16): 5 % more tokens in the cache; installed: settings.json
                                # "qsaKey16": false
    [int]$Snapshots = -1,       # snapshot pool entries (--snapshots; 0 none); -1: auto; installed: settings.json "snapshots"
    [switch]$TablesGpu,         # the lookup tables in the GPU share instead of pinned Windows RAM (--tables-gpu):
                                # experimental, for 64 GB machines; installed: settings.json "tablesGpu": true
    [switch]$NgramSsd,          # the n-gram table on the SSD behind a page cache (--ngram-ssd); installed: settings.json
                                # "ngramSsd": true
    [int]$NgramCacheMib = 0,    # its page cache in MiB (--ngram-cache-mib, 64..65536); 0: the server's 1024
    [switch]$Gdn16,             # the GDN state in 16 bits (--gdn16; Ultra mode, lossy); installed: settings.json "gdn16": true
    [switch]$NoGdn16,           # the 32-bit GDN state also under Ultra mode (--no-gdn16); settings.json "gdn16": false
    # The kernel forms of 2026-12-21 are on by default and give the same tokens; the -No switches (settings.json false)
    # go back to the forms before them on a machine where one misbehaves
    [switch]$K8Tma,             # long prompts' 8-bit dense products on TMA-fed tiles (--k8-tma); the server's default
    [switch]$NoK8Tma,           # the tiles before them (--no-k8-tma); installed: settings.json "k8Tma": false
    [switch]$Qfuse,             # the GDN scan and attention write the 8-bit rows themselves (--qfuse); the server's default
    [switch]$NoQfuse,           # a quantization pass reads them back (--no-qfuse); installed: settings.json "qfuse": false
    [switch]$PickParts,         # deep decode windows pick in several blocks per row (--pick-parts); the server's default
    [switch]$NoPickParts,       # one block per row (--no-pick-parts); installed: settings.json "pickParts": false
    [switch]$Ultra,             # Ultra mode (--ultra; lossy speed levers, default off); installed: settings.json "ultra": true
    [switch]$NoUltra,           # Ultra mode off (--no-ultra), over settings.json
    [int]$CopyCorpusMib = -1,   # the copy corpus in MiB (--copy-corpus, 1..4096; 0 off; exact; a timing side channel
                                # between users); -1: settings.json "copyCorpusMib", else the server's (off)
    [switch]$Sc5,               # the routed experts' block scales as 5-bit codes (--sc5); the server's default
    [switch]$NoSc5,             # the scales as loaded (--no-sc5; the same tokens); installed: settings.json "sc5": false
    [switch]$Fake,              # tests only: the fake engine (no GPU, no weights; it still reads the tokenizer)
    [switch]$Minimized,         # the server window starts minimized
    [switch]$PrintOnly          # tests only: print nibbler.exe's arguments, start nothing
)

$Repo = Split-Path -Parent $PSScriptRoot
$WaitSec = 90                   # the model loads in about 10-15 s
$Installed = Test-Path (Join-Path $PSScriptRoot 'bin\nibbler.exe')
function Q([string]$Text) { "'" + $Text.Replace("'", "''") + "'" }   # a PowerShell string literal for the window's command

# ---- Which nibbler.exe ------------------------------------------------------
$more = ''   # settings.json's other options for nibbler.exe (installed only)
if ($Installed) {
    # settings.json holds this installation's defaults; options given on the command line win
    $settingsFile = Join-Path $PSScriptRoot 'settings.json'
    if (Test-Path $settingsFile) {
        try { $s = Get-Content -Raw $settingsFile | ConvertFrom-Json -ErrorAction Stop }
        catch { Write-Host "settings.json is not valid JSON: $($_.Exception.Message)" -ForegroundColor Red; exit 1 }
        if (-not $PSBoundParameters.ContainsKey('Port') -and $s.port) { $Port = [int]$s.port }
        if (-not $PSBoundParameters.ContainsKey('Ctx') -and $s.ctx) { $Ctx = [int]$s.ctx }
        if (-not $PSBoundParameters.ContainsKey('Slots') -and $s.slots) { $Slots = [int]$s.slots }
        if (-not $PSBoundParameters.ContainsKey('KvGib') -and $s.kvGib) { $KvGib = [double]$s.kvGib }
        if (-not $PSBoundParameters.ContainsKey('Listen') -and $s.listen) { $Listen = [string]$s.listen }
        if (-not $PSBoundParameters.ContainsKey('ApiKey') -and $s.apiKey) { $ApiKey = [string]$s.apiKey }
        if (-not $PSBoundParameters.ContainsKey('W4File') -and $s.w4File) { $W4File = [string]$s.w4File }
        if (-not $PSBoundParameters.ContainsKey('NoW4') -and $s.w4 -eq $false) { $NoW4 = $true }
        if (-not $PSBoundParameters.ContainsKey('ModelDir') -and $s.modelDir) { $ModelDir = [string]$s.modelDir }
        if (-not $PSBoundParameters.ContainsKey('PromptK8') -and $s.promptK8 -in 'on', 'off') { $PromptK8 = [string]$s.promptK8 }
        # The rest of nibbler.exe's options, under the names the Nibbler app's settings page writes; a key that is
        # absent leaves the server's default (0 is a value: thinkingLoop 0 and answerRoom 0 turn those off)
        if ($s.alias) { $more += ' --alias ' + (Q ([string]$s.alias)) }
        if ($s.images -eq $false) { $more += ' --no-vision' }
        if ($null -ne $s.imageMaxPixels) { $more += ' --image-max-pixels ' + [long]$s.imageMaxPixels }
        if ($null -ne $s.imageCacheMib) { $more += ' --image-cache-mib ' + [long]$s.imageCacheMib }
        if ($s.imageFetch -eq $false) { $more += ' --no-image-fetch' }
        if ($null -ne $s.thinkingLoop) { $more += ' --thinking-loop ' + [int]$s.thinkingLoop }
        if ($null -ne $s.answerRoom) { $more += ' --answer-room ' + [int]$s.answerRoom }
        foreach ($h in @($s.allowedHosts)) { if ($h) { $more += ' --allowed-host ' + (Q ([string]$h)) } }
        foreach ($o in @($s.trustedOrigins)) { if ($o) { $more += ' --trusted-origin ' + (Q ([string]$o)) } }
        if (-not $PSBoundParameters.ContainsKey('PromptChunk') -and $null -ne $s.promptChunk) { $PromptChunk = [int]$s.promptChunk }
        # on by default since 2026-12-20: true says so, false turns it off, absent leaves the server's default
        $bound = $PSBoundParameters   # the script's: a script block has its own
        $given = { param($a, $b) $bound.ContainsKey($a) -or $bound.ContainsKey($b) }
        if (-not (& $given 'Kv8' 'NoKv8')) { if ($s.kv8 -eq $true) { $Kv8 = $true } elseif ($s.kv8 -eq $false) { $NoKv8 = $true } }
        if (-not $PSBoundParameters.ContainsKey('CopyWide') -and "$($s.copyWide)".Trim() -ne '') { $CopyWide = [int]$s.copyWide }
        if (-not $PSBoundParameters.ContainsKey('SnapStride') -and "$($s.snapStride)".Trim() -ne '') { $SnapStride = [int]$s.snapStride }
        if (-not $PSBoundParameters.ContainsKey('PromptSliceMs') -and "$($s.promptSliceMs)".Trim() -ne '') { $PromptSliceMs = [double]$s.promptSliceMs }
        if (-not (& $given 'QsaKey16' 'NoQsaKey16')) { if ($s.qsaKey16 -eq $true) { $QsaKey16 = $true } elseif ($s.qsaKey16 -eq $false) { $NoQsaKey16 = $true } }
        if (-not $PSBoundParameters.ContainsKey('TablesGpu') -and $s.tablesGpu -eq $true) { $TablesGpu = $true }
        if (-not $PSBoundParameters.ContainsKey('NgramSsd') -and $s.ngramSsd -eq $true) { $NgramSsd = $true }
        if (-not (& $given 'Gdn16' 'NoGdn16')) { if ($s.gdn16 -eq $true) { $Gdn16 = $true } elseif ($s.gdn16 -eq $false) { $NoGdn16 = $true } }
        if (-not $PSBoundParameters.ContainsKey('NgramCacheMib') -and "$($s.ngramCacheMib)".Trim() -ne '') { $NgramCacheMib = [int]$s.ngramCacheMib }
        if (-not $PSBoundParameters.ContainsKey('Snapshots') -and "$($s.snapshots)".Trim() -ne '') { $Snapshots = [int]$s.snapshots }
        if (-not $PSBoundParameters.ContainsKey('PromptK8Min') -and "$($s.promptK8Min)".Trim() -ne '') { $PromptK8Min = [int]$s.promptK8Min }
        if (-not $PSBoundParameters.ContainsKey('HostCacheGib') -and "$($s.hostCacheGib)".Trim() -ne '') { $HostCacheGib = [double]$s.hostCacheGib }
        if (-not (& $given 'K8Tma' 'NoK8Tma')) { if ($s.k8Tma -eq $true) { $K8Tma = $true } elseif ($s.k8Tma -eq $false) { $NoK8Tma = $true } }
        if (-not (& $given 'Qfuse' 'NoQfuse')) { if ($s.qfuse -eq $true) { $Qfuse = $true } elseif ($s.qfuse -eq $false) { $NoQfuse = $true } }
        if (-not (& $given 'PickParts' 'NoPickParts')) { if ($s.pickParts -eq $true) { $PickParts = $true } elseif ($s.pickParts -eq $false) { $NoPickParts = $true } }
        if (-not (& $given 'Ultra' 'NoUltra') -and $s.ultra -eq $true) { $Ultra = $true }
        if (-not $PSBoundParameters.ContainsKey('CopyCorpusMib') -and "$($s.copyCorpusMib)".Trim() -ne '') { $CopyCorpusMib = [int]$s.copyCorpusMib }
        if (-not (& $given 'Sc5' 'NoSc5')) { if ($s.sc5 -eq $true) { $Sc5 = $true } elseif ($s.sc5 -eq $false) { $NoSc5 = $true } }
    }
    if ($Build) { Write-Host "-Build is for the repository; this is an installation ($PSScriptRoot)." -ForegroundColor Red; exit 1 }
    $exe = Join-Path $PSScriptRoot 'bin\nibbler.exe'
    $models = Join-Path $PSScriptRoot 'models'
    $logDir = Join-Path $PSScriptRoot 'logs'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $log = Join-Path $logDir "nibbler-$Port.log"
    $buildName = 'installed'
    $pkg = Join-Path $PSScriptRoot 'package.json'
    if (Test-Path $pkg) { try { $buildName = 'version ' + (Get-Content -Raw $pkg | ConvertFrom-Json).version } catch { } }
} elseif ($Build) {
    $exe = Join-Path $Repo "build\$Build\bin\nibbler.exe"
    if (-not (Test-Path $exe)) { Write-Host "No nibbler.exe in build\$Build\bin." -ForegroundColor Red; exit 1 }
} else {
    $found = Get-ChildItem (Join-Path $Repo 'build') -Directory -ErrorAction SilentlyContinue |
        ForEach-Object { Get-Item (Join-Path $_.FullName 'bin\nibbler.exe') -ErrorAction SilentlyContinue } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $found) { Write-Host "No build with bin\nibbler.exe under $Repo\build." -ForegroundColor Red; exit 1 }
    $exe = $found.FullName
}
if (-not $Installed) {
    $buildDir = Split-Path -Parent (Split-Path -Parent $exe)
    $log = Join-Path $buildDir "nibbler-$Port.log"
    $buildName = 'build ' + (Split-Path -Leaf $buildDir)
}

# The model folder (settings.json "modelDir" or -ModelDir) holds the checkpoint; without it there is nothing to load,
# and the copy in models\ was removed when the folder was chosen: say so instead of starting a server that fails
if ($ModelDir -and -not (Test-Path -LiteralPath $ModelDir -PathType Container)) {
    Write-Host "The model folder $ModelDir was not found." -ForegroundColor Red
    if ($Installed) {
        Write-Host "Connect its drive, or choose the model's folder again: the Nibbler app's setup, or the installer with" -ForegroundColor Yellow
        Write-Host "-ModelDir <folder> (-NoModelDir puts the model back into $(Join-Path $PSScriptRoot 'models'))." -ForegroundColor Yellow
    }
    exit 1
}

# ---- Already running? -------------------------------------------------------
$owner = if ($PrintOnly) { $null } else { Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1 }
if ($owner) {
    $p = Get-Process -Id $owner.OwningProcess -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -eq 'nibbler') {
        Write-Host "Nibbler is already running on port $Port (PID $($p.Id), $($p.Path))." -ForegroundColor Yellow
        exit 0
    }
    Write-Host "Port $Port is in use by $($p.ProcessName) (PID $($owner.OwningProcess))." -ForegroundColor Red
    exit 1
}
# Other LLM servers hold GPU memory that Nibbler needs: say so, the log shows if it failed.
$others = if ($PrintOnly) { @() } else { @(Get-Process llama-server, basalt, nibbler -ErrorAction SilentlyContinue) }
foreach ($o in $others) { Write-Host "Note: $($o.ProcessName) (PID $($o.Id)) is running and uses GPU memory." -ForegroundColor Yellow }

# ---- Start it in its own window -----------------------------------------------
$shell = if (Get-Command pwsh -ErrorAction SilentlyContinue) { 'pwsh' } else { 'powershell' }
$serverArgs = "--port $Port --ctx $Ctx --slots $Slots --host $Listen"
if ($ApiKey) { $serverArgs += " --api-key $(Q $ApiKey)" }
if ($KvGib -gt 0) { $serverArgs += ' --kv-gib ' + $KvGib.ToString([Globalization.CultureInfo]::InvariantCulture) }
if ($PromptChunk -gt 0) { $serverArgs += ' --prompt-chunk ' + $PromptChunk }
if ($NoKv8) { $serverArgs += ' --no-kv8' } elseif ($Kv8) { $serverArgs += ' --kv8' }
if ($CopyWide -ge 0) { $serverArgs += ' --copy-wide ' + $CopyWide }
if ($SnapStride -ge 0) { $serverArgs += ' --snap-stride ' + $SnapStride }
if ($PromptSliceMs -gt 0) { $serverArgs += ' --prompt-slice-ms ' + $PromptSliceMs.ToString([Globalization.CultureInfo]::InvariantCulture) }
if ($NoQsaKey16) { $serverArgs += ' --no-qsa-key16' } elseif ($QsaKey16) { $serverArgs += ' --qsa-key16' }
if ($TablesGpu) { $serverArgs += ' --tables-gpu' }
if ($NgramSsd) { $serverArgs += ' --ngram-ssd'; if ($NgramCacheMib -gt 0) { $serverArgs += ' --ngram-cache-mib ' + $NgramCacheMib } }
if ($NoGdn16) { $serverArgs += ' --no-gdn16' } elseif ($Gdn16) { $serverArgs += ' --gdn16' }
if ($Snapshots -ge 0) { $serverArgs += ' --snapshots ' + $Snapshots }
if ($PromptK8Min -ge 0) { $serverArgs += ' --prompt-k8-min ' + $PromptK8Min }
if ($HostCacheGib -gt 0) { $serverArgs += ' --host-cache-gib ' + $HostCacheGib.ToString([Globalization.CultureInfo]::InvariantCulture) }
if ($NoK8Tma) { $serverArgs += ' --no-k8-tma' } elseif ($K8Tma) { $serverArgs += ' --k8-tma' }
if ($NoQfuse) { $serverArgs += ' --no-qfuse' } elseif ($Qfuse) { $serverArgs += ' --qfuse' }
if ($NoPickParts) { $serverArgs += ' --no-pick-parts' } elseif ($PickParts) { $serverArgs += ' --pick-parts' }
if ($Ultra -and -not $NoUltra) { $serverArgs += ' --ultra' }
# off is the server's default: 0 passes nothing, as the Nibbler app does
if ($CopyCorpusMib -gt 0) { $serverArgs += ' --copy-corpus ' + $CopyCorpusMib }
if ($NoSc5) { $serverArgs += ' --no-sc5' } elseif ($Sc5) { $serverArgs += ' --sc5' }
# the fake engine takes only the tokenizer's folder (the checkpoint's: the model folder when there is one); the real
# one the models root (qwen4-nvfp4, dflash2, w4)
if ($Fake) {
    $serverArgs = '--fake ' + $serverArgs
    if ($ModelDir) { $serverArgs += ' --model-dir ' + (Q $ModelDir) }
    elseif ($Installed) { $serverArgs += ' --model-dir ' + (Q (Join-Path $models 'qwen4-nvfp4')) }
    elseif ($Models) { $serverArgs += ' --model-dir ' + (Q (Join-Path $Models 'qwen4-nvfp4')) }
}
elseif ($Installed) { $serverArgs += ' --models ' + (Q $models) }
elseif ($Models) { $serverArgs += ' --models ' + (Q $Models) }
# Another checkpoint folder with the models root's drafter and side file: the installation's model folder
# (settings.json "modelDir"), or NVIDIA's 4-shard copy for A/B runs
if ($ModelDir -and -not $Fake) { $serverArgs += ' --model-dir ' + (Q $ModelDir) }
# Without the side file on purpose: no --w4-file (--no-w4 would win anyway), and no note about a missing one
if ($NoW4 -and -not $Fake) { $serverArgs += ' --no-w4' }
# A missing side file is not fatal, as in the Nibbler app: the server then reads the models root's own W4 file
if ($W4File -and -not $Fake -and -not $NoW4) {
    if (Test-Path -LiteralPath $W4File -PathType Leaf) { $serverArgs += ' --w4-file ' + (Q $W4File) }
    else { Write-Host "Note: the W4 file $W4File does not exist; the server uses the one in its models folder." -ForegroundColor Yellow }
}
$serverArgs += $more
if ($PrintOnly) { Write-Output "nibbler.exe $serverArgs"; exit 0 }
$title = "Nibbler server :$Port"
# The window's command: its title, the server with its output also in the log
# -PromptK8 sets NIBBLER_PROMPT_K8 in the server's window only; empty leaves whatever this shell has
$envSet = switch ($PromptK8) { 'on' { "`$env:NIBBLER_PROMPT_K8 = '1'; " } 'off' { "`$env:NIBBLER_PROMPT_K8 = '0'; " } default { '' } }
# On top of the window, like a login banner: the word NIBBLER and the tagline (banner.ps1, as the README's), then one
# line about this server. Only on the screen, not in the log; a banner that fails does not stop the server.
$ctxText = if ($Ctx % 1024 -eq 0) { "$($Ctx / 1024)K" } else { "$Ctx" }
$info = "port $Port  |  $ctxText context  |  $Slots slots  |  $buildName  |  $env:COMPUTERNAME"
if ($PromptK8) { $info += "  |  8-bit prompt path $PromptK8" }
if ($Fake) { $info += '  |  FAKE ENGINE' }
$banner = Join-Path $PSScriptRoot 'banner.ps1'
$cmd = $envSet + "`$Host.UI.RawUI.WindowTitle = '$title'; Set-Location $(Q (Split-Path -Parent $exe)); " +
       "try { & $(Q $banner) -Info $(Q $info) } catch { }; " +
       "& $(Q $exe) $serverArgs 2>&1 | ForEach-Object { `"`$_`" } | Tee-Object -FilePath $(Q $log)"
$enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($cmd))
Write-Host "Starting $exe"
Write-Host "  port $Port, context $Ctx, $Slots slots, listening on $Listen; log $log"
if ($PromptK8) { Write-Host "  8-bit prompt path: $PromptK8" }
$style = if ($Minimized) { 'Minimized' } else { 'Normal' }
$proc = Start-Process $shell -ArgumentList '-NoProfile', '-NoExit', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $enc -WindowStyle $style -PassThru

# ---- Wait until it answers ----------------------------------------------------
# The listen address as the host of a URL on this machine: the loopback for the addresses that take every interface
# (0.0.0.0, "::") and for localhost; any other address is the only one the server answers on, so it is asked itself.
$pollHost = if ($Listen -in '', '0.0.0.0', '::', 'localhost') { '127.0.0.1' } elseif ($Listen -like '*:*') { "[$Listen]" } else { $Listen }
# This machine's address for other machines: the first IPv4 address of an adapter that is up and not the loopback,
# one with a default gateway (the network the other machines are on) before virtual ones without. An IP, not the
# computer's name: without an API key the server answers host names only through allowedHosts.
function Get-LanAddress {
    $found = @()
    foreach ($nic in [Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
        if ($nic.OperationalStatus -ne 'Up' -or $nic.NetworkInterfaceType -eq 'Loopback') { continue }
        $ip = $nic.GetIPProperties()
        $gateway = @($ip.GatewayAddresses | Where-Object { $_.Address.AddressFamily -eq 'InterNetwork' -and "$($_.Address)" -ne '0.0.0.0' }).Count -gt 0
        foreach ($u in $ip.UnicastAddresses) {
            if ($u.Address.AddressFamily -eq 'InterNetwork' -and -not "$($u.Address)".StartsWith('169.254.')) {
                $found += [pscustomobject]@{ Address = "$($u.Address)"; Gateway = $gateway }
            }
        }
    }
    $pick = @($found | Where-Object Gateway) + @($found | Where-Object { -not $_.Gateway }) | Select-Object -First 1
    if ($pick) { return $pick.Address }
    return ''
}
$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt $WaitSec) {
    Start-Sleep -Milliseconds 500
    try {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://${pollHost}:$Port/health"
        if ($r.StatusCode -eq 200) {
            Write-Host ("Nibbler is ready on port {0} after {1:N0} s." -f $Port, ((Get-Date) - $t0).TotalSeconds) -ForegroundColor Green
            if ($NoW4 -and -not $Fake) { Write-Host 'Without the dense W4 side file: writing is about 13-20 % slower and long prompts read more slowly. settings.json "w4": true (or install.ps1 -W4) turns it on.' -ForegroundColor Yellow }
            Write-Host "Dashboard: http://${pollHost}:$Port/"
            if ($Listen -in '0.0.0.0', '::') {
                $lan = Get-LanAddress
                if ($lan) { Write-Host "From other machines: http://${lan}:$Port/" }
            }
            $keyed = [bool]$ApiKey -or $serverArgs -match '(^|\s)--api-key\s'
            if (-not $keyed -and $Listen -notin '', 'localhost', '::1' -and -not $Listen.StartsWith('127.')) {
                Write-Host 'No API key is set: anyone on your network can use this server. Set "apiKey" in settings.json.' -ForegroundColor Yellow
            }
            exit 0
        }
    } catch { }
    # the window stays open (-NoExit) when the server ends, so look for the server itself (after 15 s: a new
    # pwsh window can take several seconds to start the server when the machine is busy)
    if (((Get-Date) - $t0).TotalSeconds -gt 15 -and -not (Get-Process nibbler -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe })) {
        Write-Host "Nibbler ended while starting. The last lines of its log:" -ForegroundColor Red
        Get-Content $log -Tail 15 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
        exit 1
    }
    if ($proc.HasExited) { Write-Host "The server window closed." -ForegroundColor Red; exit 1 }
}
Write-Host "Nibbler did not answer within $WaitSec s; see its window and $log." -ForegroundColor Red
exit 1
