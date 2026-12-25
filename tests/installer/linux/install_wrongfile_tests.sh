#!/bin/bash
# install_wrongfile_tests.sh - model files that are not the pinned ones (installer/linux/install.sh): a file with a
# sha256 of the entry's "sha256Also" is kept, a wrong file in the user's model folder is left as it is unless
# --replace-model-files, and a file is only ever replaced by a complete, checked one (a failed download keeps the old
# file). End to end as install_tests.sh does it: the real script installs a stand-in package into folders under /tmp;
# downloads come from fake_hub.py on 127.0.0.1, nvidia-smi and systemctl are stand-ins, HOME is the test's own.
#   bash tests/installer/linux/install_wrongfile_tests.sh [--keep]      (--keep: leave the work folder for a look)
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
TESTS=$REPO/tests/installer/linux
KEEP=0
if [ "${1:-}" = --keep ]; then KEEP=1; fi
WORK=$(mktemp -d "${TMPDIR:-/tmp}/nibbler-wrongfile-XXXXXXXX")
CHECKS=0 FAILS=0 OUT='' CODE=0 HUB_PID='' HUB_LOG='' HUB_N=0
CP=qwen4-nvfp4
SHARD=model-00001-of-00001.safetensors
Q="'"   # an apostrophe inside the conditions of expect

cleanup() {
    if [ -n "$HUB_PID" ]; then kill "$HUB_PID" 2> /dev/null || true; fi
    if [ "$KEEP" = 1 ]; then echo "kept $WORK"; else rm -rf -- "$WORK"; fi
}
trap cleanup EXIT

expect() {   # what, a condition as bash code
    CHECKS=$((CHECKS + 1))
    if eval "$2"; then
        echo "  ok    $1"
    else
        FAILS=$((FAILS + 1))
        echo "  FAIL  $1"
        echo "        the script's output (exit $CODE):"
        printf '%s\n' "$OUT" | sed 's/^/        | /'
    fi
}
has() { [[ $1 == *"$2"* ]]; }
same() { cmp -s -- "$1" "$2"; }
run() { CODE=0; OUT=$("$@" 2>&1) || CODE=$?; }
body() { local i; for ((i = 0; i < $2; i++)); do printf '%s' "$1"; done; }
put() { mkdir -p -- "$(dirname "$1")"; cat > "$1"; }
spoil() { printf 'X' | dd of="$1" bs=1 seek=10 conv=notrunc status=none; }   # one byte changed, the size kept
sha() { sha256sum < "$1" | cut -d ' ' -f 1; }
cached() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], {}).get("sha256", ""))' "$1/models/.verified.json" "$CP/$SHARD"; }
stop_hub() {
    if [ -n "$HUB_PID" ]; then kill "$HUB_PID" 2> /dev/null || true; wait "$HUB_PID" 2> /dev/null || true; HUB_PID=''; fi
    export NIBBLER_HF_BASE=http://127.0.0.1:9   # nothing listens there: a download that is tried fails at once
}
start_hub() {   # root, then fake_hub.py's options
    local root=$1 port_file
    shift
    stop_hub
    HUB_N=$((HUB_N + 1)); HUB_LOG=$WORK/hub-$HUB_N.log; port_file=$WORK/hub-$HUB_N.port
    : > "$HUB_LOG"
    python3 -I "$TESTS/fake_hub.py" "$root" "$HUB_LOG" "$port_file" "$@" &
    HUB_PID=$!
    for _ in $(seq 100); do
        if [ -f "$port_file" ]; then break; fi
        sleep 0.05
    done
    NIBBLER_HF_BASE=http://127.0.0.1:$(cat "$port_file")
    export NIBBLER_HF_BASE
}

echo "model files that are not the pinned ones, bash $BASH_VERSION, $(uname -m)"

# ---- Stand-ins on the PATH, and a HOME of the test's own ------------------------------------------------------------
export HOME=$WORK/home
unset XDG_CONFIG_HOME XDG_DATA_HOME
mkdir -p "$HOME" "$WORK/fakebin"
cat > "$WORK/fakebin/nvidia-smi" <<'EOF'
#!/bin/bash
case "$*" in
    *--query-gpu=*) echo "NVIDIA GB10, 12.1, 580.95.05" ;;
    *) echo "| NVIDIA-SMI 580.95.05    Driver Version: 580.95.05    CUDA Version: 13.0     |" ;;
esac
EOF
printf '#!/bin/bash\nexit 0\n' > "$WORK/fakebin/systemctl"   # no service is touched
printf '#!/bin/bash\necho no\n' > "$WORK/fakebin/loginctl"
chmod +x "$WORK/fakebin"/*
export PATH=$WORK/fakebin:$PATH

# ---- Model files of a few KB; the shard in two known versions of the same size -------------------------------------
HUB=$WORK/hub
NV=$HUB/example/nvidia
body 'drafter config ' 3 | put "$HUB/example/drafter/config.json"
body 'drafter weights ' 400 | put "$HUB/example/drafter/model.safetensors"
body 'side file ' 300 | put "$HUB/example/side/dense-nvfp4.safetensors"
body 'tokenizer ' 50 | put "$NV/tiktoken.model"
body 'nvidia config ' 5 | put "$NV/config.json"
body 'nvidia shard ' 900 | put "$NV/$SHARD"                 # the pinned version
body 'NVIDIA SHARD ' 900 | put "$WORK/newer/$SHARD"          # another known version: same size, another sha256
NEWER=$WORK/newer/$SHARD
cp "$NV/$SHARD" "$WORK/wrong-shard"; spoil "$WORK/wrong-shard"   # neither
WRONG=$WORK/wrong-shard

# ---- Two packages: the repository's scripts with a models.json with "sha256Also", and with one without it ----------
make_package() {   # folder, with-also (1/0)
    mkdir -p "$1/bin"
    cp "$REPO"/installer/linux/{install.sh,uninstall.sh,start-nibbler.sh,stop-nibbler.sh} "$1/"
    cp "$REPO/installer/THIRD-PARTY-NOTICES.md" "$REPO/LICENSE" "$1/"
    echo '{"name": "Nibbler", "version": "0.0.0", "commit": "test", "glibc": "2.17", "cuda": "13.0", "bin": ["nibbler"]}' > "$1/package.json"
    python3 -I - "$HUB" "$NEWER" "$2" > "$1/models.json" <<'EOF'
import hashlib, json, os, sys
hub, newer, with_also = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
def entry(folder, repo, name):
    data = open(os.path.join(hub, 'example', repo, name), 'rb').read()
    return {'dir': folder, 'name': name, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
            'source': {'repo': 'example/' + repo, 'commit': '0000000', 'path': name}}
cp = 'qwen4-nvfp4'
shard = entry(cp, 'nvidia', 'model-00001-of-00001.safetensors')
if with_also:   # as installer/models.json has it; the case of the hex does not matter
    shard = {k: v for k, v in list(shard.items())[:4]} | {
        'sha256Also': [hashlib.sha256(open(newer, 'rb').read()).hexdigest().upper()]} | {'source': shard['source']}
nvidia = [entry(cp, 'nvidia', 'config.json'), entry(cp, 'nvidia', 'tiktoken.model'), shard]
others = [entry('dflash2', 'drafter', 'config.json'), entry('dflash2', 'drafter', 'model.safetensors'),
          entry('w4', 'side', 'dense-nvfp4.safetensors')]
json.dump({'format': 1, 'files': nvidia + others, 'checkpoints': {'dir': cp, 'default': 'nvidia', 'choices': [
    {'id': 'nvidia', 'name': 'NVIDIA', 'repo': 'example/nvidia', 'detail': '', 'files': nvidia}]}}, sys.stdout, indent=1)
EOF
    printf '#!/usr/bin/python3\nimport json\nprint(json.dumps({"format": 1, "ok": True}))\n' > "$1/bin/nibbler"
    chmod +x "$1/bin/nibbler"
}
PKG=$WORK/package
PKG_OLD=$WORK/package-old
make_package "$PKG" 1
make_package "$PKG_OLD" 0
install() {   # package, target, then install.sh's options
    local pkg=$1 target=$2
    shift 2
    run bash "$pkg/install.sh" --target "$target" --unattended --force --min-disk-gb 0.001 --min-ram-gb 1 "$@"
}
# The drafter and the side file always come from --source; the checkpoint from the hub or another --source
SRC=$WORK/source
mkdir -p "$SRC"
cp "$HUB"/example/drafter/* "$HUB/example/side/dense-nvfp4.safetensors" "$SRC/"
SRC_ALL=$WORK/source-all
mkdir -p "$SRC_ALL/nvidia"
cp "$SRC"/* "$SRC_ALL/"; cp "$NV"/* "$SRC_ALL/nvidia/"
SRC_NEWER=$WORK/source-newer
mkdir -p "$SRC_NEWER/nvidia"
cp "$SRC"/* "$SRC_NEWER/"; cp "$NV/config.json" "$NV/tiktoken.model" "$NEWER" "$SRC_NEWER/nvidia/"

# ---- A: the other known version of the shard in the user's model folder ---------------------------------------------
echo 'A: a model folder with the other known version of the shard ("sha256Also")'
stop_hub
MINE="$WORK/My models/qwen"
mkdir -p "$MINE"
cp "$NV/config.json" "$NV/tiktoken.model" "$NEWER" "$MINE/"
STAMP=$(stat -c %.9Y "$MINE/$SHARD")
A=$WORK/install-a
install "$PKG" "$A" --model-dir "$MINE" --source "$SRC"
expect 'it is kept, as another known version of the file' '[ "$CODE" = 0 ] && has "$OUT" "ok       $CP/$SHARD (another known version of this file)"'
expect 'the file is as it was' 'same "$MINE/$SHARD" "$NEWER" && [ "$(stat -c %.9Y "$MINE/$SHARD")" = "$STAMP" ]'
expect 'the checked-files cache holds the sha256 it has' '[ "$(cached "$A")" = "$(sha "$NEWER")" ]'
install "$PKG" "$A"
expect 'a rerun trusts it as checked before' '[ "$CODE" = 0 ] && has "$OUT" "ok       $CP/$SHARD (checked before)" && has "$OUT" "6 model files kept, 0 fetched"'

# ---- B: the same folder with a models.json that does not know "sha256Also" (an older one) ----------------------------
echo 'B: a models.json without "sha256Also"'
start_hub "$HUB"
install "$PKG_OLD" "$A"
expect 'the install reads it; the file is wrong to it, named, and the install ends with 1' '[ "$CODE" = 1 ] && has "$OUT" "WRONG    $CP/$SHARD (sha256 differs from this version${Q}s file): it is in your model folder, so it was left as it is"'
expect 'the lines below give its path and where the right file is' 'has "$OUT" "           $MINE/$SHARD" && has "$OUT" "the right file: $NIBBLER_HF_BASE/example/nvidia/resolve/0000000/$SHARD"'
expect 'the last lines say what to do (no download to retry)' 'has "$OUT" "Left as they are in your model folder $MINE (the installer never deletes or overwrites a file there on its own): $SHARD." && has "$OUT" "run the installer again with --replace-model-files" && ! has "$OUT" "Run the installer again to retry"'
expect 'the file is as it was, and nothing was downloaded or written beside it, though the hub has the pinned one' 'same "$MINE/$SHARD" "$NEWER" && [ "$(stat -c %.9Y "$MINE/$SHARD")" = "$STAMP" ] && [ ! -e "$MINE/$SHARD.part" ] && ! grep -q "$SHARD" "$HUB_LOG"'
expect 'the other files are kept as before' 'has "$OUT" "ok       $CP/config.json" && has "$OUT" "ok       dflash2/model.safetensors"'

# ---- C: a file of another size in the model folder; --replace-model-files with a download that breaks off ------------
echo 'C: a file of another size in the model folder, --replace-model-files'
body 'short ' 10 > "$WORK/short"
cp "$WORK/short" "$MINE/$SHARD"
install "$PKG" "$A"
expect 'it is named with both sizes, and the install ends with 1' '[ "$CODE" = 1 ] && has "$OUT" "WRONG    $CP/$SHARD (60 bytes, this version${Q}s file has 11700): it is in your model folder, so it was left as it is"'
expect 'it is left as it is, nothing downloaded' 'same "$MINE/$SHARD" "$WORK/short" && [ ! -e "$MINE/$SHARD.part" ] && ! grep -q "$SHARD" "$HUB_LOG"'
start_hub "$HUB" --cut "example/nvidia/$SHARD:1000"
install "$PKG" "$A" --replace-model-files
expect '--replace-model-files with a download that breaks off: the install ends with 1' '[ "$CODE" = 1 ] && has "$OUT" "replace  $CP/$SHARD (60 bytes" && has "$OUT" "curl stopped"'
expect 'the old file is still there, unchanged; the part that came waits beside it' 'same "$MINE/$SHARD" "$WORK/short" && [ "$(stat -c %s "$MINE/$SHARD.part")" = 1000 ]'
expect 'the last lines say to retry' 'has "$OUT" "Run the installer again to retry" && ! has "$OUT" "Left as they are"'
install "$PKG" "$A" --replace-model-files
expect 'the next run goes on with the download and replaces it' '[ "$CODE" = 0 ] && has "$OUT" "resume   $CP/$SHARD" && has "$OUT" "fetched  $CP/$SHARD"'
expect 'by the pinned version; no .part is left' 'same "$MINE/$SHARD" "$NV/$SHARD" && [ ! -e "$MINE/$SHARD.part" ] && [ "$(cached "$A")" = "$(sha "$NV/$SHARD")" ]'

# ---- D: the install folder's own copy: the other version from --source, a wrong file that is repaired -----------------
echo 'D: the install folder'"'"'s own checkpoint'
stop_hub
D=$WORK/install-d
OWN=$D/models/$CP/$SHARD
install "$PKG" "$D" --source "$SRC_NEWER"
expect 'a copy of the other known version under --source is taken' '[ "$CODE" = 0 ] && has "$OUT" "copied   $CP/$SHARD" && same "$OWN" "$NEWER" && [ "$(cached "$D")" = "$(sha "$NEWER")" ]'
cp "$WRONG" "$OWN"
install "$PKG" "$D"
expect 'a wrong file there is to be replaced (no --replace-model-files needed); the download fails' '[ "$CODE" = 1 ] && has "$OUT" "replace  $CP/$SHARD (sha256 differs" && ! has "$OUT" "WRONG    "'
expect 'the old file stays until a new one is complete' 'same "$OWN" "$WRONG"'
start_hub "$HUB"
install "$PKG" "$D"
expect 'then it is replaced by the download' '[ "$CODE" = 0 ] && has "$OUT" "fetched  $CP/$SHARD" && same "$OWN" "$NV/$SHARD" && [ ! -e "$OWN.part" ]'

# ---- E: --link over a wrong file, and a .part that is a hard link to a file of --source -------------------------------
echo 'E: hard links'
stop_hub
cp "$WRONG" "$OWN"
install "$PKG" "$D" --source "$SRC_ALL" --link
expect '--link replaces a wrong file with a hard link to the right one' '[ "$CODE" = 0 ] && has "$OUT" "linked   $CP/$SHARD" && [ "$OWN" -ef "$SRC_ALL/nvidia/$SHARD" ] && [ ! -e "$OWN.part" ]'
expect 'the file of --source is unchanged' 'same "$SRC_ALL/nvidia/$SHARD" "$NV/$SHARD"'
# a .part an interrupted --link run left: a hard link to the file of --source. The copy must not write into it.
rm "$OWN"
ln "$SRC_ALL/nvidia/$SHARD" "$OWN.part"
install "$PKG" "$D" --source "$SRC_ALL"
expect 'with a .part that is a hard link to the file of --source, the copy is made' '[ "$CODE" = 0 ] && has "$OUT" "copied   $CP/$SHARD" && same "$OWN" "$NV/$SHARD" && [ ! "$OWN" -ef "$SRC_ALL/nvidia/$SHARD" ]'
expect 'and the file of --source is unchanged (the .part was unlinked, not written into)' 'same "$SRC_ALL/nvidia/$SHARD" "$NV/$SHARD"'

# ---- F: a model folder of links into a cache (as a Hugging Face snapshot has them) -------------------------------------
echo 'F: a model folder of symbolic links'
SNAP=$WORK/hf-cache/snapshots/abc
BLOBS=$WORK/hf-cache/blobs
mkdir -p "$SNAP" "$BLOBS"
cp "$NV/config.json" "$BLOBS/c1"; cp "$NV/tiktoken.model" "$BLOBS/t1"; cp "$WRONG" "$BLOBS/s1"
ln -s ../../blobs/c1 "$SNAP/config.json"; ln -s ../../blobs/t1 "$SNAP/tiktoken.model"; ln -s ../../blobs/s1 "$SNAP/$SHARD"
start_hub "$HUB"
G=$WORK/install-g
install "$PKG" "$G" --model-dir "$SNAP" --source "$SRC"
expect 'a link to a wrong file is named and left as it is, and so is the file it points to' '[ "$CODE" = 1 ] && has "$OUT" "WRONG    $CP/$SHARD" && [ -L "$SNAP/$SHARD" ] && same "$BLOBS/s1" "$WRONG"'
expect 'the links to right files are kept' 'has "$OUT" "ok       $CP/config.json" && [ -L "$SNAP/config.json" ]'
install "$PKG" "$G" --replace-model-files
expect '--replace-model-files puts the right file in the link'"'"'s place; the file it pointed to is unchanged' '[ "$CODE" = 0 ] && [ ! -L "$SNAP/$SHARD" ] && same "$SNAP/$SHARD" "$NV/$SHARD" && same "$BLOBS/s1" "$WRONG"'
stop_hub

echo "$CHECKS checks, $FAILS failed, $SECONDS s"
if [ "$FAILS" -gt 0 ]; then exit 1; fi
exit 0
