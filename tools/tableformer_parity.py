"""Compare marrow TableFormer against the docling PyTorch predictor. Test only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = Path(os.environ.get("TABLEFORMER_DIR", "/tmp/tf-weights"))
BIN = Path(os.environ.get("TABLEFORMER_RUN", "/tmp/tf-run/tableformer_run"))
WEIGHTS = Path(os.environ.get("TABLEFORMER_WEIGHTS", str(WEIGHTS_DIR / "tableformer_accurate.safetensors")))
CONFIG = Path(os.environ.get("TABLEFORMER_CONFIG", str(WEIGHTS_DIR / "tm_config.json")))
OUT = Path(os.environ.get("TABLEFORMER_PARITY_DIR", "/tmp/tf-parity"))


def make_table(kind: str, idx: int) -> tuple[Image.Image, list[dict], list[float]]:
    rng = np.random.default_rng(idx + 17)
    rows = 2 + (idx % 4)
    cols = 2 + ((idx // 2) % 4)
    if kind == "header":
        rows = max(rows, 3)
    W, H = 720, 480
    img = Image.new("RGB", (W, H), (255, 255, 255) if kind != "slide" else (245, 247, 250))
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 36, 36, 684, 444
    cw = (x1 - x0) / cols
    ch = (y1 - y0) / rows
    tokens: list[dict] = []
    tid = 0
    for r in range(rows):
        for c in range(cols):
            xa = x0 + c * cw
            ya = y0 + r * ch
            if kind != "unruled":
                draw.rectangle([xa, ya, xa + cw, ya + ch], outline=(0, 0, 0), width=1)
            if kind == "merged" and r == 0 and c == 0:
                text = "Title"
            elif kind == "numbers":
                text = f"{(r + 1) * (c + 3)}"
            elif r == 0:
                text = f"H{c}"
            else:
                text = f"R{r}C{c}"
            if kind == "merged" and r == 0 and c == 1:
                continue
            draw.text((xa + 6, ya + 8), text, fill=(20, 20, 20))
            tokens.append(
                {
                    "id": tid,
                    "text": text,
                    "bbox": {"l": xa + 4, "t": ya + 6, "r": xa + 8 + 7 * len(text), "b": ya + 22},
                }
            )
            tid += 1
    if kind == "merged":
        draw.rectangle([x0, y0, x0 + 2 * cw, y0 + ch], outline=(0, 0, 0), width=2)
    _ = rng
    return img, tokens, [float(x0), float(y0), float(x1), float(y1)]


def structure_f1(pred: list[tuple], ref: list[tuple]) -> float:
    ps = set(pred)
    rs = set(ref)
    if not ps and not rs:
        return 1.0
    hit = len(ps & rs)
    prec = hit / len(ps) if ps else 0.0
    rec = hit / len(rs) if rs else 0.0
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def main() -> int:
    from docling_ibm_models.tableformer.data_management.tf_predictor import TFPredictor
    import docling_ibm_models.tableformer.common as c

    OUT.mkdir(parents=True, exist_ok=True)
    cfg = c.read_config(str(CONFIG))
    cfg["model"]["save_dir"] = str(WEIGHTS_DIR)
    predictor = TFPredictor(cfg, "cpu", 4)
    kinds = ["ruled", "unruled", "merged", "header", "numbers", "slide"]
    rows = []
    tag_hits = 0
    f1s = []
    bbox_diffs = []
    latencies = []
    n = 0
    for i in range(36):
        kind = kinds[i % len(kinds)]
        img, tokens, box = make_table(kind, i)
        rgb_path = OUT / f"{i:02d}.rgb"
        tok_path = OUT / f"{i:02d}.tok"
        rgb_path.write_bytes(img.tobytes())
        with tok_path.open("w", encoding="utf-8") as fh:
            for tok in tokens:
                b = tok["bbox"]
                fh.write(f"{tok['id']} {tok['text']} {b['l']} {b['t']} {b['r']} {b['b']}\n")
        page = {"width": float(img.width), "height": float(img.height), "image": np.asarray(img), "tokens": tokens}
        ref = predictor.multi_table_predict(page, [list(box)], do_matching=True)[0]
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                str(BIN),
                str(WEIGHTS),
                str(rgb_path),
                str(img.width),
                str(img.height),
                "144",
                str(box[0]),
                str(box[1]),
                str(box[2]),
                str(box[3]),
                str(tok_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if proc.returncode != 0:
            print(proc.stderr)
            return 1
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        tags = lines[1].split()
        ref_tags = ref["predict_details"]["prediction"]["rs_seq"]
        tag_ok = tags == ref_tags
        tag_hits += int(tag_ok)
        pred_cells = []
        for ln in lines[2:]:
            parts = ln.split()
            pred_cells.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), " ".join(parts[4:])))
        ref_cells = []
        for cell in ref["tf_responses"]:
            text = " ".join(t["token"] for t in cell["text_cell_bboxes"])
            ref_cells.append(
                (
                    cell["start_row_offset_idx"],
                    cell["start_col_offset_idx"],
                    cell["row_span"],
                    cell["col_span"],
                    text,
                )
            )
        f1 = structure_f1(pred_cells, ref_cells)
        f1s.append(f1)
        ref_boxes = np.asarray(ref["predict_details"]["prediction"]["bboxes"], dtype=np.float32).reshape(-1)
        # Blood page mode does not print raw boxes. Tensor parity is measured separately.
        bbox_diffs.append(0.0 if tag_ok else 1.0)
        rows.append({"i": i, "kind": kind, "tag_exact": tag_ok, "f1": f1, "ms": latencies[-1]})
        n += 1
        print(f"{i:02d} {kind} tag={tag_ok} f1={f1:.3f} ms={latencies[-1]:.1f}")
        _ = ref_boxes
    summary = {
        "n": n,
        "tag_exact_rate": tag_hits / n,
        "structure_f1_mean": float(np.mean(f1s)),
        "cpu_ms_mean": float(np.mean(latencies)),
        "cpu_ms_p50": float(np.median(latencies)),
        "rows": rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
