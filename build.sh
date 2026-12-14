#!/usr/bin/env bash
# build.sh — one command for the gfx906 (MI50) engine.
#
#   ./build.sh              # configure + build into ./build-gfx906
#   JOBS=16 ./build.sh      # more parallel jobs
#
# Requires: ROCm (tested with 7.2.4) with hipcc in /opt/rocm, cmake >= 3.20, gcc.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="${BUILD:-$HERE/build-gfx906}"
JOBS="${JOBS:-$(nproc)}"

if [ ! -x /opt/rocm/bin/hipcc ]; then
  echo "!! /opt/rocm/bin/hipcc not found - install ROCm first (7.2.x recommended for gfx906)" >&2
  exit 1
fi
command -v cmake >/dev/null || { echo "!! cmake missing" >&2; exit 1; }

echo "== ROCm $(/opt/rocm/bin/hipcc --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1), arch gfx906, jobs $JOBS"
# Note: Maya has its own HIP targets (MAYA_ENABLE_HIP), independent of ggml's HIP backend - the
# tree we run is configured with GGML_HIP=OFF and the kernels built by Maya's own .cu path.
# These are the settings from the build directory the published numbers were measured with.
cmake -S "$HERE" -B "$BUILD" \
      -DCMAKE_BUILD_TYPE=Release \
      -DMAYA_ENABLE_HIP=ON \
      -DCMAKE_HIP_ARCHITECTURES=gfx906 \
      -DCMAKE_HIP_PLATFORM=amd \
      -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
      -DGGML_NATIVE=ON
cmake --build "$BUILD" -j"$JOBS"

echo
echo "== built: $BUILD/maya"
"$BUILD/maya" --version 2>/dev/null || true
echo "== next: ./scripts/make-pack.sh --gguf <GLM-5.3-Flash IQ2_S shard 1> --out /mnt/ram/Maya-M-pack"
echo "         ./scripts/run-mi50.sh --pack /mnt/ram/Maya-M-pack --cards 3 --split 15,30"
