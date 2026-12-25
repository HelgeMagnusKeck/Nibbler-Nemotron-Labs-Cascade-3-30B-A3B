#!/bin/bash
# start-nibbler.sh - starts the Nibbler server of this folder (bin/nibbler) for Nemotron Cascade-3: in this terminal
# until Ctrl+C, or with --background, where it goes on when the terminal closes and writes to nibbler-<port>.log.
#   start-nibbler.sh --model-dir <folder>                          the folder with the model's files; read there,
#                                                                  never copied (or set NIBBLER_MODEL_DIR)
#   start-nibbler.sh --model-dir <folder> --drafter-dir <folder>   with the draft model (or NIBBLER_DRAFTER_DIR)
#   start-nibbler.sh --model-dir <folder> --background             waits until the server answers; stop-nibbler.sh ends it
#   start-nibbler.sh --model-dir <folder> --plan                   what a start would take, as one line of JSON
# Every other option goes to the server as it is: --port (8086), --ctx, --slots, --host, --api-key ...
# "bin/nibbler --help" lists them.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXE=$HERE/bin/nibbler
WAIT_SEC=300   # --background: how long a load may take (a slow disk: 21 GB)

die() { printf '%s\n' "$*" >&2; exit 1; }

# GET /health of a server on this machine through bash itself; true when it answers 200
healthy() {   # host, port
    local line=''
    { exec 3<> "/dev/tcp/$1/$2"; } 2> /dev/null || return 1
    printf 'GET /health HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n\r\n' "$1" "$2" >&3 2> /dev/null || true
    IFS= read -r -t 2 line <&3 || true
    exec 3>&- 3<&-
    [[ $line == *' 200 '* ]]
}

main() {
    local model=${NIBBLER_MODEL_DIR:-} drafter=${NIBBLER_DRAFTER_DIR:-} port=8086 host=127.0.0.1 background=0 plan=0 rest=()
    while [ $# -gt 0 ]; do
        case $1 in
            --model-dir | --drafter-dir | --port | --host)
                if [ $# -lt 2 ]; then die "$1 needs a value"; fi
                case $1 in
                    --model-dir) model=$2 ;; --drafter-dir) drafter=$2 ;; --port) port=$2 ;; --host) host=$2 ;;
                esac
                shift 2 ;;
            --background) background=1; shift ;;
            --plan) plan=1; shift ;;
            -h | --help) sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
            *) rest+=("$1"); shift ;;
        esac
    done
    [ -x "$EXE" ] || die "No bin/nibbler next to this script ($HERE)."
    case $port in '' | *[!0-9]*) die "--port: $port is not a port number" ;; esac
    # The system's library the server needs beside glibc; the loader's own message does not say what to install
    if ldd "$EXE" 2> /dev/null | grep -q 'libcurl.*not found'; then
        die 'The server needs libcurl, which is not installed here: sudo apt install libcurl4t64'
    fi
    [ -n "$model" ] || die 'Where are the model'"'"'s files? start-nibbler.sh --model-dir <folder> (INSTALL.txt says which files)'
    [ -d "$model" ] || die "--model-dir: there is no folder $model"
    model=$(cd "$model" && pwd)
    local f
    for f in config.json tokenizer.json; do
        [ -f "$model/$f" ] || die "$model has no $f: the folder needs all files of the model (INSTALL.txt says which)"
    done
    local args=(--model-dir "$model" --port "$port" --host "$host")
    if [ -n "$drafter" ]; then
        [ -f "$drafter/model.safetensors" ] || die "--drafter-dir: $drafter has no model.safetensors"
        args+=(--drafter-dir "$(cd "$drafter" && pwd)")
    fi
    args+=("${rest[@]}")
    if [ "$plan" = 1 ]; then exec "$EXE" --plan "${args[@]}"; fi

    local at=$host
    case $host in 0.0.0.0 | :: | localhost) at=127.0.0.1 ;; esac
    if [ "$background" = 0 ]; then exec "$EXE" "${args[@]}"; fi   # Ctrl+C and signals reach the server itself

    if healthy "$at" "$port"; then die "A server already answers on port $port (stop-nibbler.sh --port $port ends a Nibbler)."; fi
    local log=$HERE/nibbler-$port.log pid t0=$SECONDS
    if ! : 2> /dev/null > "$log"; then
        log=${XDG_STATE_HOME:-$HOME/.local/state}/nibbler/nibbler-$port.log
        mkdir -p "$(dirname "$log")"
    fi
    nohup setsid "$EXE" "${args[@]}" > "$log" 2>&1 < /dev/null &
    pid=$!
    while [ $((SECONDS - t0)) -lt "$WAIT_SEC" ]; do
        if ! kill -0 "$pid" 2> /dev/null; then
            printf 'The server ended while starting. The end of %s:\n' "$log" >&2
            tail -n 12 "$log" | sed 's/^/  /' >&2
            exit 1
        fi
        if healthy "$at" "$port"; then
            printf 'Nibbler answers on http://%s:%s after %s s (PID %s, output in %s).\n' "$at" "$port" $((SECONDS - t0)) "$pid" "$log"
            exit 0
        fi
        sleep 0.5
    done
    die "The server does not answer after $WAIT_SEC s; it goes on loading (PID $pid). See $log"
}

main "$@"
