#!/bin/bash
# stop-nibbler.sh - stops the Nibbler server on a port, which gives its memory back. The server gets SIGTERM, its own
# way to stop: it ends the requests and closes. One that is working on requests is left running unless --force is given.
#   stop-nibbler.sh                    the server on port 8086
#   stop-nibbler.sh --port <port>      on another one
#   stop-nibbler.sh --force            also while it answers a request
#   stop-nibbler.sh --api-key <key>    for a server started with --api-key: only with it the server says whether it works
set -euo pipefail

STOP_SEC=15   # how long a server may take to end after SIGTERM before it is killed

say() { printf '%s\n' "$*"; }
die() { printf '%s\n' "$*" >&2; exit 1; }

# The server's /slots, asked through bash itself on the address it listens on
slots() {   # host, port, key
    { exec 3<> "/dev/tcp/$1/$2"; } 2> /dev/null || return 0
    { printf 'GET /slots HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n' "$1" "$2"
      if [ -n "$3" ]; then printf 'Authorization: Bearer %s\r\n' "$3"; fi
      printf '\r\n'; } >&3 2> /dev/null || true
    timeout 3 cat <&3 2> /dev/null || true
    exec 3>&- 3<&-
}

main() {
    local port=8086 force=0 key=''
    while [ $# -gt 0 ]; do
        case $1 in
            --force) force=1; shift ;;
            --port | --api-key)
                if [ $# -lt 2 ]; then die "$1 needs a value"; fi
                if [ "$1" = --port ]; then port=$2; else key=$2; fi
                shift 2 ;;
            -h | --help) sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
            *) die "stop-nibbler.sh: unknown option $1" ;;
        esac
    done
    case $port in '' | *[!0-9]*) die "--port: $port is not a port number" ;; esac
    command -v ss > /dev/null 2>&1 || die "stop-nibbler.sh needs ss to find the server on port $port (sudo apt install iproute2)."

    # "LISTEN 0 64 127.0.0.1:8086 0.0.0.0:* users:(("nibbler",pid=1234,fd=9))"; no users: another user's program
    local line pid name at
    line=$(ss -ltnpH "sport = :$port" 2> /dev/null | head -n 1) || true
    if [ -z "$line" ]; then say "No server listens on port $port."; exit 0; fi
    if [[ $line =~ users:\(\(\"([^\"]*)\",pid=([0-9]+) ]]; then name=${BASH_REMATCH[1]} pid=${BASH_REMATCH[2]}
    else die "Port $port belongs to another user's program."; fi
    [ "$name" = nibbler ] || die "Port $port belongs to $name (PID $pid), not to Nibbler."
    at=$(awk '{ print $4 }' <<< "$line")
    at=${at%:*} at=${at%%\%*} at=${at#\[} at=${at%\]}
    case $at in 0.0.0.0 | :: | '*') at=127.0.0.1 ;; esac
    if [ "$force" = 0 ] && slots "$at" "$port" "$key" | grep -Eq '"is_processing"[[:space:]]*:[[:space:]]*true'; then
        die "Nibbler is answering a request; it keeps running. --force stops it anyway."
    fi

    say "Stopping Nibbler on port $port (PID $pid) ..."
    kill -TERM "$pid" 2> /dev/null || true
    local t0=$SECONDS
    while kill -0 "$pid" 2> /dev/null; do
        if [ $((SECONDS - t0)) -ge "$STOP_SEC" ]; then
            say "It did not end within $STOP_SEC s of SIGTERM; killing it."
            kill -KILL "$pid" 2> /dev/null || true
            sleep 1
            break
        fi
        sleep 0.2
    done
    if kill -0 "$pid" 2> /dev/null; then die 'Nibbler is still running.'; fi
    say 'Nibbler stopped; its memory is free.'
}

main "$@"
