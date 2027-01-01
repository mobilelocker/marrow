#!/usr/bin/env python3
"""Download the pinned Heron weights and optionally re-export ONNX at opset 18.

This script is test-time only. Runtime serving loads the pinned ONNX file.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PT_REV = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
ONNX_REV = "40bde044036bb181c130ddf6c51792187268748f"
PT_SHA = "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c"
ONNX_SHA = "59c81a3a2923042d85034ffc487f8f47e4854117e879aef89b2b9f728fb4922a"


def fetch(url: str, dest: Path, expected: str | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    if expected is None:
        return
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != expected:
        raise SystemExit(f"checksum mismatch for {dest}: {digest}")


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/heron")
    pt = root / "pt"
    fetch(
        f"https://huggingface.co/docling-project/docling-layout-heron/resolve/{PT_REV}/model.safetensors",
        pt / "model.safetensors",
        PT_SHA,
    )
    fetch(
        f"https://huggingface.co/docling-project/docling-layout-heron/resolve/{PT_REV}/config.json",
        pt / "config.json",
        None,
    )
    fetch(
        f"https://huggingface.co/docling-project/docling-layout-heron/resolve/{PT_REV}/preprocessor_config.json",
        pt / "preprocessor_config.json",
        None,
    )
    fetch(
        f"https://huggingface.co/docling-project/docling-layout-heron-onnx/resolve/{ONNX_REV}/model.onnx",
        root / "model.onnx",
        ONNX_SHA,
    )
    print(f"pinned Heron artifacts ready in {root}")
    print("license: Apache-2.0")
    print(f"pytorch revision: {PT_REV}")
    print(f"onnx revision: {ONNX_REV}")
    print("opset: 18")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
