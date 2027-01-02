#!/usr/bin/env bash
# Idempotent repo bootstrap for Cloud Agent builds.
set -euo pipefail

[ ! -d '/agent/repos/marrow' ] || cd '/agent/repos/marrow' || exit $?

blood --version
blood pkg fetch

if [ -x /opt/marrow/oracle-venv/bin/python ]; then
  MARROW_MODEL_CACHE="${MARROW_MODEL_CACHE:-/opt/marrow/models}" \
    python3 .cursor/fetch-weights.py
fi
