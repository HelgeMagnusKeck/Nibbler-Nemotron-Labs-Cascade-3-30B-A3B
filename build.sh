#!/bin/bash
# Build for Linux with GCC 14, CUDA 13.0 (driver 580 and newer run it, DGX OS's stock driver too; CUDA_DIR for another)
# and Ninja, Release. The Linux twin of build.cmd. The processor decides the machine: aarch64 is the DGX Spark (or WSL on
# the laptop with the N1X), x86_64 the laptop with the RTX 4070; NIBBLER_MACHINE=n1x or rtx4070 names it.
#
# usage: build.sh <build name> [components] [target ...]
#   build name   a folder under the build root. Use your own name so builds running at the same time do not collide.
#   components   "all" (default) or component folders joined with +, for example src/text+tests/text
#   target       Ninja targets; none builds everything that was configured
# Binaries land in <build root>/<build name>/bin. The build root is build/ in the source folder; when the source
# folder is a Windows drive seen from WSL (/mnt/c/...), it is ~/nibbler-build/<source folder's name>/ instead, since
# compiling into a Windows drive from WSL is several times slower. NIBBLER_BUILD_ROOT names another one.
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "usage: build.sh <build name> [components|all] [target ...]" >&2
    exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
name=$1
comp=${2:-all}
shift
[ $# -gt 0 ] && shift

case "$(uname -m)" in
aarch64) machine=${NIBBLER_MACHINE:-n1x} ;;
x86_64) machine=${NIBBLER_MACHINE:-rtx4070} ;;
*)
    echo "a processor this server does not know: $(uname -m) (aarch64 or x86_64)" >&2
    exit 1
    ;;
esac

cuda=${CUDA_DIR:-/usr/local/cuda-13.0}
if [ ! -x "$cuda/bin/nvcc" ]; then
    echo "CUDA 13.0 not found in $cuda: install cuda-minimal-build-13-0 from NVIDIA's apt repository, or set CUDA_DIR" >&2
    exit 1
fi
cxx=${NIBBLER_CXX:-g++-14}
if ! command -v "$cxx" >/dev/null; then
    echo "$cxx not found: install g++-14 (apt install g++-14), or set NIBBLER_CXX" >&2
    exit 1
fi

if [ -n "${NIBBLER_BUILD_ROOT:-}" ]; then
    build_root=$NIBBLER_BUILD_ROOT
elif [[ $root == /mnt/[a-z]/* ]]; then
    build_root=$HOME/nibbler-build/$(basename "$root")
else
    build_root=$root/build
fi
b=$build_root/$name
mkdir -p "$b"

# WSL appends Windows' PATH; cmake would look for every tool and library through those folders, each a slow round trip
# to Windows (minutes when the drive is busy), and nothing there is of use here.
PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/mnt/[a-z]/' | paste -sd:)
export CUDA_PATH=$cuda CUDAToolkit_ROOT=$cuda CUDACXX=$cuda/bin/nvcc CXX=$cxx PATH=$cuda/bin:$PATH
# NIBBLER_CMAKE_ARGS: more cmake options, e.g. -DNIBBLER_RELEASE=ON
# shellcheck disable=SC2086
if ! cmake -S "$root" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DFP4_COMPONENTS=$comp" "-DNIBBLER_MACHINE=$machine" \
        "-DCMAKE_CUDA_HOST_COMPILER=$cxx" ${NIBBLER_CMAKE_ARGS:-} >"$b/configure.log" 2>&1; then
    cat "$b/configure.log"
    exit 1
fi
if [ $# -gt 0 ]; then
    cmake --build "$b" --target "$@"
else
    cmake --build "$b"
fi
echo "build.sh: binaries in $b/bin"
