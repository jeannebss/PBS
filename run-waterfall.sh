#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME="$ROOT/build-cuda-container/runtime"
TARGET="${1:-$ROOT/build-cuda-container/build/waterfall_cuda}"

if [[ $# -gt 0 ]]; then
  shift
fi

if [[ "$TARGET" != /* ]]; then
  TARGET="$ROOT/$TARGET"
fi
if [[ ! -x "$TARGET" ]]; then
  echo "Executable not found: $TARGET" >&2
  exit 1
fi
if [[ ! -f "$RUNTIME/libcudart.so.12" ]]; then
  echo "CUDA 12 runtime not found; run ./build-container.sh first" >&2
  exit 1
fi

export LD_LIBRARY_PATH="$RUNTIME${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$TARGET" "$@"
