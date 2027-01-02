#!/usr/bin/env bash
# Print toolchain versions and verify every cached weight checksum.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="${MARROW_MODEL_CACHE:-/opt/marrow/models}"
ORACLE_PY="${MARROW_ORACLE_PYTHON:-/opt/marrow/oracle-venv/bin/python}"

echo "blood: $(blood --version)"
echo "clang: $(clang --version | head -n 1)"
echo "llc: $(llc --version | head -n 1)"
echo "opt: $(opt --version | head -n 1)"
echo "nvcc: $(nvcc --version | tail -n 1)"
echo "python3: $(python3 --version)"
echo "oracle-python: $("$ORACLE_PY" --version)"
echo "uv: $(uv --version)"

"$ORACLE_PY" - <<'PY'
import importlib.metadata as md
pins = [
    "docling-serve",
    "docling",
    "docling-slim",
    "docling-core",
    "docling-ibm-models",
    "docling-parse",
    "onnxruntime",
    "torch",
    "rapidocr",
    "pdfplumber",
    "sentence-transformers",
    "transformers",
]
for name in pins:
    print(f"{name}: {md.version(name)}")
import torch
print(f"torch-cuda-available: {torch.cuda.is_available()}")
PY

python3 - "$ROOT/.cursor/weights.json" "$CACHE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
cache = Path(sys.argv[2])
failed = 0
for item in manifest["files"]:
    path = cache / item["path"]
    if not path.is_file():
        print(f"MISSING {item['name']} {path}")
        failed += 1
        continue
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    status = "ok" if digest == item["sha256"] else "MISMATCH"
    if status != "ok":
        failed += 1
    print(f"{status} {item['name']} {digest}")
if failed:
    raise SystemExit(f"{failed} weight checks failed")
print(f"weights: {len(manifest['files'])} files verified in {cache}")
PY
