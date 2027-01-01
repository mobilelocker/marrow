#!/usr/bin/env python3
"""Compare marrow Heron layout output with the docling PyTorch reference.

Python is a test-only oracle. Runtime inference stays in Blood.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

ROOT = Path(__file__).resolve().parents[1]
LABELS = [
    "caption", "footnote", "formula", "list_item", "page_footer", "page_header",
    "picture", "section_header", "table", "text", "title", "document_index",
    "code", "checkbox_selected", "checkbox_unselected", "form", "key_value_region",
]


def make_page(kind: str, idx: int) -> Image.Image:
    w, h = 850, 1100
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    if kind == "slide":
        d.rectangle([40, 40, 810, 140], fill=(25, 45, 90))
        d.rectangle([60, 180, 400, 520], fill=(230, 230, 230))
        d.rectangle([440, 180, 790, 520], outline=(0, 0, 0), width=3)
        d.rectangle([60, 560, 790, 980], outline=(40, 40, 40), width=2)
    elif kind == "twocol":
        d.rectangle([40, 30, 810, 80], fill=(0, 0, 0))
        d.rectangle([40, 110, 400, 980], outline=(0, 0, 0), width=2)
        d.rectangle([450, 110, 810, 980], outline=(0, 0, 0), width=2)
        for y in range(140, 940, 36):
            d.rectangle([60, y, 380, y + 16], fill=(40, 40, 40))
            d.rectangle([470, y, 790, y + 16], fill=(40, 40, 40))
    elif kind == "table":
        d.rectangle([50, 40, 800, 90], fill=(20, 20, 20))
        d.rectangle([50, 140, 800, 720], outline=(0, 0, 0), width=3)
        for y in range(180, 700, 50):
            d.line([50, y, 800, y], fill=(0, 0, 0), width=1)
        for x in range(150, 800, 130):
            d.line([x, 140, x, 720], fill=(0, 0, 0), width=1)
        d.rectangle([50, 760, 800, 1040], outline=(80, 80, 80), width=2)
    elif kind == "figure":
        d.rectangle([80, 80, 770, 620], fill=(180, 200, 220))
        d.ellipse([200, 180, 640, 520], fill=(80, 120, 180))
        d.rectangle([80, 650, 770, 720], fill=(30, 30, 30))
        d.rectangle([80, 760, 770, 1000], outline=(0, 0, 0), width=2)
    elif kind == "header":
        d.rectangle([0, 0, 850, 70], fill=(10, 10, 10))
        d.rectangle([0, 1030, 850, 1100], fill=(10, 10, 10))
        d.rectangle([50, 110, 800, 980], outline=(0, 0, 0), width=2)
        for y in range(140, 940, 40):
            d.rectangle([70, y, 780, y + 18], fill=(50, 50, 50))
    else:
        d.rectangle([40, 40, 810, 100], fill=(0, 0, 0))
        for i, y in enumerate(range(140, 980, 70)):
            d.ellipse([50, y, 80, y + 30], fill=(0, 0, 0))
            d.rectangle([100, y, 780, y + 28], fill=(60, 60, 60))
    d.text((60, 20), f"{kind}-{idx}", fill=(90, 90, 90))
    return img


def iou(a, b) -> float:
    l = max(a[0], b[0])
    t = max(a[1], b[1])
    r = min(a[2], b[2])
    bt = min(a[3], b[3])
    inter = max(0.0, r - l) * max(0.0, bt - t)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    uni = area_a + area_b - inter
    return 0.0 if uni <= 0 else inter / uni


def match_counts(ref, hyp):
    used = set()
    tp = 0
    for r in ref:
        best = -1
        best_iou = 0.5
        for i, h in enumerate(hyp):
            if i in used or h["label"] != r["label"]:
                continue
            v = iou(r["box"], h["box"])
            if v >= best_iou:
                best_iou = v
                best = i
        if best >= 0:
            used.add(best)
            tp += 1
    fp = len(hyp) - tp
    fn = len(ref) - tp
    return tp, fp, fn


def parse_heron(text: str):
    dets = []
    clusters = []
    ms = None
    for line in text.splitlines():
        parts = line.split()
        if line.startswith("heron_ms="):
            ms = float(line.split()[0].split("=", 1)[1])
        elif parts and parts[0] == "det":
            dets.append({
                "label": parts[2],
                "score": float(parts[3]),
                "box": [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])],
            })
        elif parts and parts[0] == "cluster":
            clusters.append({
                "label": parts[1],
                "score": float(parts[2]),
                "box": [float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])],
            })
    return ms, dets, clusters


THRESH = {
    "caption": 0.5, "footnote": 0.5, "formula": 0.5, "list_item": 0.5,
    "page_footer": 0.5, "page_header": 0.5, "picture": 0.5, "section_header": 0.45,
    "table": 0.5, "text": 0.5, "title": 0.45, "code": 0.45,
    "checkbox_selected": 0.45, "checkbox_unselected": 0.45, "form": 0.45,
    "key_value_region": 0.45, "document_index": 0.45,
}


def postprocess_ref(dets, width, height):
    page_area = float(width * height)
    regular, pictures, tables, containers = [], [], [], []
    for item in dets:
        raw = item["label"]
        if item["score"] < THRESH.get(raw, 0.5):
            continue
        label = "section_header" if raw == "title" else raw
        cluster = {"label": label, "score": item["score"], "box": item["box"]}
        if label == "picture":
            box = item["box"]
            area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            if page_area > 0 and area / page_area > 0.90:
                continue
            pictures.append(cluster)
        elif label in ("table", "document_index"):
            tables.append(cluster)
        elif label in ("form", "key_value_region"):
            containers.append(cluster)
        else:
            regular.append(cluster)

    def overlaps(a, b):
        box_a, box_b = a["box"], b["box"]
        inter = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])) * max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        iou_v = 0.0 if area_a + area_b - inter <= 0 else inter / (area_a + area_b - inter)
        ios_a = 0.0 if area_a <= 0 else inter / area_a
        ios_b = 0.0 if area_b <= 0 else inter / area_b
        return iou_v > 0.8 or ios_a > 0.8 or ios_b > 0.8

    def merge(items):
        kept = []
        used = [False] * len(items)
        for i, item in enumerate(items):
            if used[i]:
                continue
            group = [item]
            used[i] = True
            for j in range(i + 1, len(items)):
                if not used[j] and overlaps(item, items[j]):
                    group.append(items[j])
                    used[j] = True
            kept.append(max(group, key=lambda c: (c["score"], (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1]))))
        return kept

    regular = merge(regular)
    pictures = merge(pictures)
    tables = merge(tables)
    containers = merge(containers)
    special = pictures + tables + containers
    contained = set()
    for wrap in special:
        if wrap["label"] in ("table", "document_index", "picture"):
            for i, child in enumerate(regular):
                box_c, box_w = child["box"], wrap["box"]
                inter = max(0.0, min(box_c[2], box_w[2]) - max(box_c[0], box_w[0])) * max(0.0, min(box_c[3], box_w[3]) - max(box_c[1], box_w[1]))
                area = max(0.0, box_c[2] - box_c[0]) * max(0.0, box_c[3] - box_c[1])
                if area > 0 and inter / area > 0.8:
                    contained.add(i)
    out = [c for i, c in enumerate(regular) if i not in contained]
    out.extend(special)
    return out


def cluster_agreement(ref, hyp) -> float:
    if not ref and not hyp:
        return 1.0
    tp, fp, fn = match_counts(ref, hyp)
    denom = tp + fp + fn
    return 0.0 if denom == 0 else tp / denom


def main() -> int:
    model_dir = Path(os.environ.get("HERON_PT", "/tmp/heron/pt"))
    onnx_path = Path(os.environ.get("HERON_ONNX", "/tmp/heron/model.onnx"))
    runner = Path(os.environ.get("HERON_RUN", str(ROOT / "heron_run")))
    out_dir = Path(os.environ.get("HERON_PARITY_DIR", "/tmp/heron/parity"))
    out_dir.mkdir(parents=True, exist_ok=True)

    kinds = ["slide", "twocol", "table", "figure", "header", "list"]
    pages = []
    for i in range(24):
        kind = kinds[i % len(kinds)]
        pages.append((f"{kind}-{i:02d}", make_page(kind, i)))

    proc = RTDetrImageProcessor.from_pretrained(model_dir)
    model = RTDetrV2ForObjectDetection.from_pretrained(model_dir)
    model.eval()

    totals = {"tp": 0, "fp": 0, "fn": 0, "cluster_tp": 0, "cluster_fp": 0, "cluster_fn": 0}
    score_max = 0.0
    box_max = 0.0
    latencies = []
    per_class = {name: {"tp": 0, "fp": 0, "fn": 0} for name in LABELS}

    for name, img in pages:
        rgb_path = out_dir / f"{name}.rgb"
        rgb_path.write_bytes(img.tobytes())
        inputs = proc(images=[img], return_tensors="pt")
        with torch.no_grad():
            raw = model(**inputs)
        decoded = proc.post_process_object_detection(
            raw, target_sizes=torch.tensor([img.size[::-1]]), threshold=0.3
        )[0]
        ref = []
        for score, label, box in zip(decoded["scores"], decoded["labels"], decoded["boxes"]):
            ref.append({
                "label": LABELS[int(label)],
                "score": float(score),
                "box": [float(x) for x in box.tolist()],
            })
        t0 = time.time()
        proc_run = subprocess.run(
            [str(runner), str(onnx_path), str(rgb_path), str(img.size[0]), str(img.size[1]), "72"],
            check=True, capture_output=True, text=True,
        )
        latencies.append((time.time() - t0) * 1000.0)
        ms, hyp, clusters = parse_heron(proc_run.stdout)
        if ms is not None:
            latencies[-1] = ms

        used = set()
        for item in ref:
            best = -1
            best_iou = 0.5
            for i, hyp_item in enumerate(hyp):
                if i in used or hyp_item["label"] != item["label"]:
                    continue
                v = iou(item["box"], hyp_item["box"])
                if v >= best_iou:
                    best_iou = v
                    best = i
            if best >= 0:
                used.add(best)
                score_max = max(score_max, abs(item["score"] - hyp[best]["score"]))
                for k in range(4):
                    box_max = max(box_max, abs(item["box"][k] - hyp[best]["box"][k]))

        tp, fp, fn = match_counts(ref, hyp)
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        for label in LABELS:
            ctp, cfp, cfn = match_counts(
                [x for x in ref if x["label"] == label],
                [x for x in hyp if x["label"] == label],
            )
            per_class[label]["tp"] += ctp
            per_class[label]["fp"] += cfp
            per_class[label]["fn"] += cfn

        ref_clusters = postprocess_ref(ref, img.size[0], img.size[1])
        ctp, cfp, cfn = match_counts(ref_clusters, clusters)
        totals["cluster_tp"] += ctp
        totals["cluster_fp"] += cfp
        totals["cluster_fn"] += cfn
        print(f"{name} ref={len(ref)} hyp={len(hyp)} clusters={len(clusters)} ms={latencies[-1]:.1f}")

    def pr(tp, fp, fn):
        p = 0.0 if tp + fp == 0 else tp / (tp + fp)
        r = 0.0 if tp + fn == 0 else tp / (tp + fn)
        return p, r

    precision, recall = pr(totals["tp"], totals["fp"], totals["fn"])
    cprec, crec = pr(totals["cluster_tp"], totals["cluster_fp"], totals["cluster_fn"])
    report = {
        "pages": len(pages),
        "score_max_abs": score_max,
        "box_max_abs": box_max,
        "det_precision": precision,
        "det_recall": recall,
        "cluster_precision": cprec,
        "cluster_recall": crec,
        "cpu_ms_mean": float(np.mean(latencies)),
        "cpu_ms_p50": float(np.median(latencies)),
        "per_class": per_class,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
