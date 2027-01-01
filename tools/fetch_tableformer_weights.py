"""Download the pinned TableFormer accurate weights used by docling-serve 1.43.0."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "docling-project/docling-models"
REVISION = "v2.3.0"
FILES = {
    "model_artifacts/tableformer/accurate/tableformer_accurate.safetensors": (
        "2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9"
    ),
    "model_artifacts/tableformer/accurate/tm_config.json": (
        "984e122ceb8ccf84d84c9d2882f6f2302a44b4f1e577babd6289892c36f3cffd"
    ),
}


def main() -> int:
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "tableformer-weights")
    dest.mkdir(parents=True, exist_ok=True)
    for rel, expected in FILES.items():
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{rel}"
        out = dest / Path(rel).name
        print(f"fetch {url}")
        urllib.request.urlretrieve(url, out)
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
        if digest != expected:
            print(f"checksum mismatch for {out.name}: {digest}")
            return 1
        print(f"ok {out.name} {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
