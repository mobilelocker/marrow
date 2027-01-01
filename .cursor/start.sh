#!/usr/bin/env bash
# No long-running services. Confirm the prebuilt toolchain is on PATH.
set -euo pipefail
echo "marrow cloud environment ready"
command -v blood
command -v nvcc
command -v clang
echo "MARROW_MODEL_CACHE=${MARROW_MODEL_CACHE:-/opt/marrow/models}"
