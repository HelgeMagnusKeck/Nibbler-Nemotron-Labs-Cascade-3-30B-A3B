#!/bin/bash
# build-release.sh - builds nibbler for other machines into the build "relbuild": NIBBLER_RELEASE on (no development
# folders compiled in, src/model/paths.h; no CUDA -lineinfo, whose line tables carry the source files' full paths),
# only the server and what it links. Then tools/release/package.sh makes the archive from it. The processor decides the
# machine, as in build.sh: aarch64 for the DGX Spark, x86_64 for the laptop with the RTX 4070.
# The Linux twin of build-release.ps1.
#   tools/release/build-release.sh [build name]
# NIBBLER_CMAKE_ARGS adds cmake options, for example -DNIBBLER_MCPU=<cores> when the machine that builds has other
# cores than the DGX Spark (the root CMakeLists.txt compiles for the building machine's own).
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
name=${1:-relbuild}
case $name in '' | */* | .*) echo "build-release.sh: not a build name: $name" >&2; exit 2 ;; esac
# The components nibbler needs (the test programs are not built), as build-release.ps1 lists them.
components='src/json+src/net+src/text+src/chat+src/media+src/grammar+src/server+src/model+src/nh/gemm+src/nh/fattn+'
components+='src/nh/sample+src/nh+src/nh/engine'

# Where build.sh puts its builds (its own rule), named here so that both scripts mean the same folder
if [ -n "${NIBBLER_BUILD_ROOT:-}" ]; then
    build_root=$NIBBLER_BUILD_ROOT
elif [[ $root == /mnt/[a-z]/* ]]; then
    build_root=$HOME/nibbler-build/$(basename "$root")
else
    build_root=$root/build
fi
export NIBBLER_BUILD_ROOT=$build_root
b=$build_root/$name
# A build folder made without the option would keep its old cache: start it fresh.
if [ -f "$b/CMakeCache.txt" ]; then rm -rf -- "$b"; fi
if ! NIBBLER_CMAKE_ARGS="-DNIBBLER_RELEASE=ON ${NIBBLER_CMAKE_ARGS:-}" bash "$root/build.sh" "$name" "$components" nibbler; then
    echo 'The release build failed.' >&2
    exit 1
fi
if [ ! -x "$b/bin/nibbler" ]; then
    echo "The release build made no $b/bin/nibbler." >&2
    exit 1
fi
# The Cascade-3 engine made it in (src/nh/engine): one of its error texts says so, a long one (GCC stores
# a short one in pieces). Without it only --fake would run.
if ! grep -q -a -F 'is not the drafter this server knows' "$b/bin/nibbler"; then
    echo 'The release build has no Cascade-3 engine (src/nh/engine): is it in the build?' >&2
    exit 1
fi
echo "Release build: $b/bin/nibbler"
