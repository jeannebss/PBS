#!/bin/sh
# Build Waterfall inside the CUDA 12.9 build container (nvidia/cuda:
# 12.9.0-devel-ubuntu22.04 + CMake 3.28 + GLFW/X11/Wayland dev packages).
#
# The host toolchain (bleeding-edge Arch gcc/clang) is newer than what nvcc
# 12.x can consume, so CUDA builds happen in the container; the resulting
# binaries run directly on the host.
#
# Usage:
#   ./build-container.sh              configure (if needed) + build
#   ./build-container.sh --setup      create the cuda12-build:local image
#   ./build-container.sh --setup --build   create image, then build
#
# Run the result:
#   LD_LIBRARY_PATH=$HOME/.local/cuda-12/lib64 ./build/waterfall
set -eu

IMAGE=cuda12-build:local
BASE=docker.io/nvidia/cuda:12.9.0-devel-ubuntu22.04
ROOT=$(cd "$(dirname "$0")" && pwd)

container() {
    if command -v podman >/dev/null 2>&1; then podman "$@"
    else docker "$@"; fi
}

if [ "${1:-}" = "--setup" ]; then
    echo ">> creating $IMAGE (needs ~5 min and network access)"
    container run --name wf-setup "$BASE" bash -c '
        for i in 1 2 3; do apt-get update >/dev/null 2>&1 && break; sleep 3; done
        DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
            cmake git wget \
            libwayland-bin libwayland-dev \
            libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxext-dev \
            libxi-dev libxkbcommon-dev pkg-config libgl-dev \
            >/dev/null 2>&1
        cd /tmp && wget -q \
            https://github.com/Kitware/CMake/releases/download/v3.28.3/cmake-3.28.3-linux-x86_64.tar.gz \
            && tar xzf cmake-3.28.3-linux-x86_64.tar.gz -C /opt \
            && rm cmake-3.28.3-linux-x86_64.tar.gz
        ln -sf /opt/cmake-3.28.3-linux-x86_64/bin/cmake /usr/local/bin/cmake
        cmake --version | head -1
    '
    container commit wf-setup "$IMAGE"
    container rm -f wf-setup
    echo ">> created $IMAGE"
    [ "${2:-}" = "--build" ] || exit 0
fi

# podman lists locally committed images with a "localhost/" prefix.
if ! container images --format '{{.Repository}}:{{.Tag}}' | grep -qx "\(localhost/\)\?$IMAGE"; then
    echo "error: container image $IMAGE not found. Run: $0 --setup" >&2
    exit 1
fi

container run --rm -v "$ROOT":/work -w /work "$IMAGE" bash -c '
    if [ ! -f build/CMakeCache.txt ]; then
        cmake -B build
    fi
    cmake --build build -j"$(nproc)"
'

echo ">> build finished. Run with:"
echo "   LD_LIBRARY_PATH=\$HOME/.local/cuda-12/lib64 ./build/waterfall"
