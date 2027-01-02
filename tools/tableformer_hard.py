"""Hard synthetic TableFormer set. Test only. Compares marrow with the docling predictor."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BIN = Path("/tmp/tf-run/tableformer_run")
WEIGHTS = Path("/tmp/tf-weights/tableformer_accurate.safetensors")
OUT = Path("/tmp/tf-hard")
KINDS = [
    "merged",
    "spanhead",
    "empty",
    "unruled",
    "rotated",
    "multiline",
    "splitcol",
]


def font(size: int = 14):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_token(tokens, tid, text, box):
    tokens.append({"id": tid, "text": text, "bbox": {"l": box[0], "t": box[1], "r": box[2], "b": box[3]}})
    return tid + 1


def make_table(kind: str, idx: int):
    W, H = 900, 640
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    fnt = font(13)
    rows = 4
    cols = 4
    x0, y0, x1, y1 = 40, 40, 860, 600
    # splitcol leaves a text column outside the table on the right
    if kind == "splitcol":
        x1 = 560
        draw.text((600, 80), "Outside column", fill=(0, 0, 0), font=fnt)
        draw.text((600, 120), "Not in the table", fill=(0, 0, 0), font=fnt)
    cw = (x1 - x0) / cols
    ch = (y1 - y0) / rows
    tokens = []
    tid = 0
    for r in range(rows):
        for c in range(cols):
            xa = x0 + c * cw
            ya = y0 + r * ch
            if kind != "unruled":
                draw.rectangle([xa, ya, xa + cw, ya + ch], outline=(0, 0, 0), width=1)
            if kind == "empty" and (r + c + idx) % 3 == 0:
                continue
            if kind == "merged" and r == 1 and c == 1:
                continue
            if kind == "spanhead" and r == 0 and c > 0:
                continue
            if kind == "multiline":
                text = f"Line {r}{c} alpha beta"
                draw.text((xa + 6, ya + 8), text, fill=(10, 10, 10), font=fnt)
                draw.text((xa + 6, ya + 28), "second line here", fill=(10, 10, 10), font=fnt)
                tid = add_token(tokens, tid, text, (xa + 4, ya + 6, xa + cw - 8, ya + 24))
                tid = add_token(tokens, tid, "second line here", (xa + 4, ya + 26, xa + cw - 8, ya + 44))
                continue
            text = f"H{c}" if r == 0 else f"R{r}C{c}"
            if kind == "spanhead" and r == 0 and c == 0:
                text = "Span header"
            if kind == "rotated" and r == 0:
                tile = Image.new("RGB", (70, 18), (255, 255, 255))
                ImageDraw.Draw(tile).text((2, 2), text, fill=(0, 0, 0), font=fnt)
                tile = tile.rotate(90, expand=True)
                img.paste(tile, (int(xa + 8), int(ya + 8)))
                tid = add_token(tokens, tid, text, (xa + 8, ya + 8, xa + 26, ya + 70))
                continue
            draw.text((xa + 6, ya + 10), text, fill=(10, 10, 10), font=fnt)
            # orphan-style token: shift some body tokens so they sit near the cell edge
            shift = 18 if kind in ("unruled", "splitcol") and r == rows - 1 else 0
            tid = add_token(
                tokens,
                tid,
                text,
                (xa + 4 + shift, ya + 8, min(xa + 10 + 8 * len(text) + shift, x1 - 2), ya + 26),
            )
    if kind == "merged":
        draw.rectangle([x0 + cw, y0 + ch, x0 + 3 * cw, y0 + 2 * ch], outline=(0, 0, 0), width=2)
        draw.text((x0 + cw + 8, y0 + ch + 12), "Merged block", fill=(0, 0, 0), font=fnt)
        tid = add_token(tokens, tid, "Merged block", (x0 + cw + 6, y0 + ch + 8, x0 + 2 * cw, y0 + ch + 28))
    if kind == "spanhead":
        draw.rectangle([x0, y0, x1, y0 + ch], outline=(0, 0, 0), width=2)
        draw.text((x0 + 8, y0 + 10), "Span header", fill=(0, 0, 0), font=fnt)
    tid = add_token(tokens, tid, f"ORPH{idx}", (x0 + 8, y1 + 6, x0 + 70, y1 + 22))
    return img, tokens, [float(x0), float(y0), float(x1), float(y1)]


def structure_f1(pred, ref) -> float:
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
    cfg = c.read_config("/tmp/tf-weights/tm_config.json")
    cfg["model"]["save_dir"] = "/tmp/tf-weights"
    predictor = TFPredictor(cfg, "cpu", 4)
    rows = []
    tag_hits = 0
    f1s = []
    n = 42
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        img, tokens, box = make_table(kind, i)
        rgb_path = OUT / f"{i:02d}.rgb"
        tok_path = OUT / f"{i:02d}.tok"
        rgb_path.write_bytes(img.tobytes())
        with tok_path.open("w", encoding="utf-8") as fh:
            for tok in tokens:
                b = tok["bbox"]
                fh.write(f"{tok['id']} {tok['text'].replace(' ', '_')} {b['l']} {b['t']} {b['r']} {b['b']}\n")
        page_tokens = []
        for tok in tokens:
            item = dict(tok)
            item["text"] = tok["text"].replace(" ", "_")
            page_tokens.append(item)
        page = {"width": float(img.width), "height": float(img.height), "image": np.asarray(img), "tokens": page_tokens}
        ref = predictor.multi_table_predict(page, [list(box)], do_matching=True)[0]
        proc = subprocess.run(
            [str(BIN), str(WEIGHTS), str(rgb_path), str(img.width), str(img.height), "144",
             str(box[0]), str(box[1]), str(box[2]), str(box[3]), str(tok_path)],
            check=False, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(i, kind, "marrow failed", proc.returncode, proc.stderr)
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
            text = " ".join(t["token"] for t in cell["text_cell_bboxes"]).replace(" ", "_")
            ref_cells.append((
                int(cell["start_row_offset_idx"]),
                int(cell["start_col_offset_idx"]),
                int(cell["end_row_offset_idx"]) - int(cell["start_row_offset_idx"]),
                int(cell["end_col_offset_idx"]) - int(cell["start_col_offset_idx"]),
                text.replace(" ", "_"),
            ))
        pred_cells = [(a, b, c, d, text.replace(" ", "_")) for a, b, c, d, text in pred_cells]
        # marrow runner prints spaces in text. tokens used underscores.
        f1 = structure_f1(pred_cells, ref_cells)
        f1s.append(f1)
        rows.append({"i": i, "kind": kind, "tag_exact": tag_ok, "f1": f1})
        print(f"{i:02d} {kind} tag={tag_ok} f1={f1:.3f} pred={len(pred_cells)} ref={len(ref_cells)}")
        if not tag_ok or f1 < 1.0:
            print("  marrow", tags)
            print("  ref   ", ref_tags)
            print("  pred cells", pred_cells)
            print("  ref cells", ref_cells)
    summary = {
        "n": n,
        "tag_exact_rate": tag_hits / n,
        "structure_f1_mean": sum(f1s) / n,
        "rows": rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("n", "tag_exact_rate", "structure_f1_mean")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
