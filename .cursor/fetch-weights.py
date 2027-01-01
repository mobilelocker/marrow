#!/usr/bin/env python3
"""Download pinned model weights into the marrow cache and verify SHA-256."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "weights.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, dest: Path, expected: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha256_file(dest) == expected:
        print(f"ok {dest} {expected}")
        return
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"fetch {url}")
    urllib.request.urlretrieve(url, tmp)
    digest = sha256_file(tmp)
    if digest != expected:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"checksum mismatch for {dest.name}: {digest}")
    tmp.replace(dest)
    print(f"ok {dest} {digest}")


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cache = Path(os.environ.get("MARROW_MODEL_CACHE", manifest["cache"]))
    cache.mkdir(parents=True, exist_ok=True)
    for item in manifest["files"]:
        fetch(item["url"], cache / item["path"], item["sha256"])
    print(f"weights ready in {cache}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
