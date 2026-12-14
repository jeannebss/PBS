#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$ROOT/build-cuda-container"
IMAGE="docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04"
CONTAINER_ENGINE="${CONTAINER_ENGINE:-podman}"

if ! command -v "$CONTAINER_ENGINE" >/dev/null 2>&1; then
  echo "Container engine not found: $CONTAINER_ENGINE" >&2
  exit 1
fi

mkdir -p "$OUT"
"$CONTAINER_ENGINE" run --rm \
  --mount "type=bind,source=$ROOT,target=/src,readonly" \
  --mount "type=bind,source=$OUT,target=/out" \
  "$IMAGE" \
  bash -lc '
    set -euo pipefail
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y \
      build-essential cmake git pkg-config \
      libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev \
      libwayland-dev libxkbcommon-dev libgl1-mesa-dev
    cmake -S /src -B /out/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DWATERFALL_BUILD_CUDA=ON \
      -DWATERFALL_CUDA_ARCHITECTURES="60;61"
    cmake --build /out/build --target \
      waterfall_cuda waterfall_cuda_check waterfall_baseline -j
    mkdir -p /out/runtime
    cp -L /usr/local/cuda/lib64/libcudart.so.12 /out/runtime/
  '
