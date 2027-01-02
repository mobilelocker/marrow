#!/usr/bin/env python3
"""Fixed PP-OCRv4 CPU benchmark against ONNX Runtime.

Models are downloaded into a cache directory and checked by SHA-256.
They are not stored in the repository. ONNX Runtime is the test-only reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

MODELS = {
    "det": {
        "file": "ch_PP-OCRv4_det_infer.onnx",
        "url": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
        "sha256": "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
        "env": "PPOCR_DET",
    },
    "cls": {
        "file": "ch_ppocr_mobile_v2.0_cls_infer.onnx",
        "url": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv1/ch_ppocr_mobile_v2.0_cls_infer.onnx",
        "sha256": "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
        "env": "PPOCR_CLS",
    },
    "rec": {
        "file": "en_PP-OCRv4_rec_infer.onnx",
        "url": "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/master/onnx/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx",
        "sha256": "e8770c967605983d1570cdf5352041dfb68fa0c21664f49f47b155abd3e0e318",
        "env": "PPOCR_REC",
    },
    "dict": {
        "file": "en_dict.txt",
        "url": "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/master/paddle/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile/en_dict.txt",
        "sha256": "5662df9d2d03f0e8ca0d3b0649d6acbab904b6a14b3d3521463c71c37c668ce3",
        "env": "PPOCR_DICT",
    },
    "heron": {
        "file": "heron_model.onnx",
        "url": "https://huggingface.co/docling-project/docling-layout-heron-onnx/resolve/40bde044036bb181c130ddf6c51792187268748f/model.onnx",
        "sha256": "59c81a3a2923042d85034ffc487f8f47e4854117e879aef89b2b9f728fb4922a",
        "env": "HERON_ONNX",
    },
}

DET_SIZES = ((736, 1888), (736, 1280), (640, 960))
REC_TEXTS = (
    "HELLO",
    "WORLD",
    "MARROW",
    "SPEED",
    "PAGE",
    "TEXT",
    "OCR",
    "BENCH",
    "ALPHA",
    "BRAVO",
    "CHARLIE",
    "DELTA",
    "ECHO",
    "FOXTROT",
    "GOLF",
    "HOTEL",
)
PARITY_ATOL = 1e-3
GUARD_THREADS = 4
GUARD_MIN_RUNS = 5
GUARD_MIN_WARMUP = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_file(cache: Path, spec: dict) -> Path:
    env_path = os.environ.get(spec.get("env", ""), "")
    if env_path:
        pinned = Path(env_path)
        if pinned.is_file() and sha256_file(pinned) == spec["sha256"]:
            return pinned
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / spec["file"]
    if path.is_file() and sha256_file(path) == spec["sha256"]:
        return path
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(spec["url"], tmp)
    got = sha256_file(tmp)
    if got != spec["sha256"]:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"sha256 mismatch for {spec['file']}: {got}")
    tmp.replace(path)
    return path


def write_npy(path: Path, array: np.ndarray) -> None:
    np.save(path, np.ascontiguousarray(array, dtype=np.float32))


def render_line(text: str, height: int, width: int) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8, 8), text, fill=(0, 0, 0), font=font)
    arr = np.asarray(image).astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1))


def render_page(texts: tuple[str, ...], height: int, width: int) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    y = 40
    for text in texts:
        draw.text((48, y), text, fill=(0, 0, 0), font=font)
        y += 56
        if y > height - 48:
            break
    arr = np.asarray(image).astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    chw = np.transpose(arr, (2, 0, 1))
    return chw[None, ...]


def heron_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from PIL import Image, ImageDraw, ImageFont

    page = Image.new("RGB", (850, 1100), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    draw.text((48, 40), "Heron layout page", fill=(0, 0, 0), font=font)
    draw.rectangle((48, 120, 800, 420), outline=(0, 0, 0), width=3)
    draw.text((64, 150), "Section header", fill=(0, 0, 0), font=font)
    resized = page.resize((640, 640), Image.BILINEAR)
    pixels = np.asarray(resized).astype(np.float32)
    images = np.transpose(pixels, (2, 0, 1))[None, ...]
    sizes = np.array([[850.0, 1100.0]], dtype=np.float32)
    return images, sizes, images.astype(np.uint8), sizes.astype(np.int64)


def rec_batch(count: int) -> np.ndarray:
    crops = [render_line(REC_TEXTS[i], 48, 320) for i in range(count)]
    return np.stack(crops, axis=0)


def cls_batch() -> np.ndarray:
    crops = [render_line(REC_TEXTS[i], 48, 192) for i in range(6)]
    return np.stack(crops, axis=0)


def load_charset(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    chars = [line for line in lines if line != ""]
    if lines and lines[-1] == "":
        chars.append(" ")
    elif " " not in chars:
        chars.append(" ")
    return chars


def ctc_decode(logits: np.ndarray, charset: list[str]) -> list[str]:
    # logits: [N, T, C], blank is the last class when C == len(charset) + 1
    blank = logits.shape[-1] - 1
    texts = []
    for row in logits:
        ids = row.argmax(axis=-1).tolist()
        out = []
        prev = None
        for idx in ids:
            if idx != blank and idx != prev and 0 <= idx < len(charset):
                out.append(charset[idx])
            prev = idx
        texts.append("".join(out))
    return texts


def ort_session(model: Path, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])


def ort_run(session, array: np.ndarray) -> np.ndarray:
    name = session.get_inputs()[0].name
    return session.run(None, {name: array})[0]


def time_ort_heron(session, images: np.ndarray, sizes: np.ndarray, warmup: int, runs: int) -> tuple[float, list[np.ndarray]]:
    outs = None
    feed = {"images": images, "orig_target_sizes": sizes}
    for _ in range(warmup):
        outs = session.run(None, feed)
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        outs = session.run(None, feed)
        samples.append((time.perf_counter() - t0) * 1000.0)
    assert outs is not None
    return median_ms(samples), outs


def median_ms(samples: list[float]) -> float:
    return float(statistics.median(samples))


def time_ort(session, array: np.ndarray, warmup: int, runs: int) -> tuple[float, np.ndarray]:
    out = None
    for _ in range(warmup):
        out = ort_run(session, array)
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = ort_run(session, array)
        samples.append((time.perf_counter() - t0) * 1000.0)
    assert out is not None
    return median_ms(samples), out


def time_marrow(binary: Path, threads: int, model: Path, inp: Path, out: Path, warmup: int, runs: int, profile: bool) -> tuple[float, dict]:
    return time_marrow_cmd(
        [str(binary), str(threads), str(model), str(inp), str(out)],
        threads, warmup, runs, profile,
    )


def time_marrow_multi(binary: Path, threads: int, model: Path, out_dir: Path, inputs: list[Path], warmup: int, runs: int, profile: bool) -> tuple[float, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(binary), str(threads), str(model), "--multi", str(out_dir)]
    cmd.extend(str(path) for path in inputs)
    return time_marrow_cmd(cmd, threads, warmup, runs, profile)


def time_marrow_cmd(cmd: list[str], threads: int, warmup: int, runs: int, profile: bool) -> tuple[float, dict]:
    env = os.environ.copy()
    env["BLOOD_THREADS"] = str(threads)
    cmd = list(cmd)
    if profile:
        cmd.append("profile")
    last = ""
    for _ in range(warmup):
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise SystemExit(proc.stdout + proc.stderr)
        last = proc.stdout
    samples = []
    profile_rows = {}
    for _ in range(runs):
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise SystemExit(proc.stdout + proc.stderr)
        last = proc.stdout
        ms = None
        for line in proc.stdout.splitlines():
            if line.startswith("ppocr_cpu_bench "):
                for part in line.split():
                    if part.startswith("ms="):
                        ms = float(part.split("=", 1)[1])
            elif line.startswith("op "):
                parts = line.split()
                bits = dict(item.split("=", 1) for item in parts[2:])
                profile_rows[parts[1]] = {"calls": int(bits["calls"]), "ms": float(bits["ms"])}
        if ms is None:
            raise SystemExit(f"missing timing in:\n{last}")
        samples.append(ms)
    return median_ms(samples), profile_rows


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise SystemExit(f"shape mismatch {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def main() -> int:
    parser = argparse.ArgumentParser()
    default_cache = os.environ.get("PPOCR_CACHE")
    if not default_cache:
        model_cache = os.environ.get("MARROW_MODEL_CACHE")
        default_cache = str(Path(model_cache) / "ppocr") if model_cache else "/tmp/ppocr-models"
    parser.add_argument("--cache", default=default_cache)
    parser.add_argument("--work", default="/tmp/ppocr-bench")
    parser.add_argument("--binary", default="build/ppocr_cpu_bench")
    parser.add_argument("--threads", default="1,4")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--guard-det", action="store_true")
    parser.add_argument("--baseline", default=str(Path(__file__).with_name("ppocr_det_baseline.json")))
    args = parser.parse_args()

    cache = Path(args.cache)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    binary = Path(args.binary)
    if not binary.is_file():
        raise SystemExit(f"missing marrow bench binary {binary}")

    needed = ("det",) if args.guard_det else tuple(MODELS)
    paths = {key: ensure_file(cache, MODELS[key]) for key in needed}
    charset = load_charset(paths["dict"]) if "dict" in paths else []
    thread_list = [int(item) for item in args.threads.split(",") if item]
    if args.guard_det:
        if args.runs < GUARD_MIN_RUNS or args.warmup < GUARD_MIN_WARMUP:
            raise SystemExit(
                f"det guard needs at least {GUARD_MIN_WARMUP} warmup and {GUARD_MIN_RUNS} timed runs"
            )
        thread_list = [GUARD_THREADS]

    cases = []
    det_sizes = ((736, 1888),) if args.guard_det else DET_SIZES
    for height, width in det_sizes:
        page = render_page(REC_TEXTS[:8], height, width)
        cases.append(("det", f"det_{width}x{height}", paths["det"], page))
    if not args.guard_det:
        cases.append(("cls", "cls_6", paths["cls"], cls_batch()))
        cases.append(("rec", "rec_8", paths["rec"], rec_batch(8)))
        cases.append(("rec", "rec_16", paths["rec"], rec_batch(16)))
    heron_images = heron_sizes = heron_images_u8 = heron_sizes_i64 = None
    if not args.guard_det:
        heron_images, heron_sizes, heron_images_u8, heron_sizes_i64 = heron_inputs()

    report = {"cases": [], "parity_atol": PARITY_ATOL}
    failed = False
    for threads in thread_list:
        if args.guard_det:
            sessions = {"det": ort_session(paths["det"], GUARD_THREADS)}
        else:
            sessions = {
                "det": ort_session(paths["det"], threads),
                "cls": ort_session(paths["cls"], threads),
                "rec": ort_session(paths["rec"], threads),
                "heron": ort_session(paths["heron"], threads),
            }
        for kind, name, model, array in cases:
            inp = work / f"{name}.npy"
            out = work / f"{name}_marrow.npy"
            write_npy(inp, array)
            marrow_ms, profile_rows = time_marrow(
                binary, threads, model, inp, out, args.warmup, args.runs, args.profile
            )
            if args.guard_det:
                ort_ms, _ort_out = time_ort(sessions["det"], array, args.warmup, args.runs)
                if ort_ms <= 0.0:
                    raise SystemExit("det guard ORT timing was not positive")
                baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
                ratio = marrow_ms / ort_ms
                baseline_ratio = float(baseline["det_1888x736_t4_ratio"])
                slack = float(baseline.get("limit_ratio", 1.10))
                limit = baseline_ratio * slack
                print(
                    f"det_1888x736 threads={GUARD_THREADS} marrow_ms={marrow_ms:.3f} "
                    f"ort_ms={ort_ms:.3f} ratio={ratio:.3f} baseline_ratio={baseline_ratio:.3f} "
                    f"limit_ratio={limit:.3f}"
                )
                if ratio > limit:
                    print(f"det guard failed: ratio {ratio:.3f} exceeds {limit:.3f}")
                    return 1
                return 0
            ort_ms, ort_out = time_ort(sessions[kind], array, args.warmup, args.runs)
            marrow_out = np.load(out)
            diff = max_abs(marrow_out, ort_out)
            row = {
                "name": name,
                "kind": kind,
                "threads": threads,
                "marrow_ms": marrow_ms,
                "ort_ms": ort_ms,
                "ratio": marrow_ms / ort_ms if ort_ms else None,
                "max_abs": diff,
                "parity": diff <= PARITY_ATOL,
            }
            if kind == "rec":
                marrow_text = ctc_decode(marrow_out, charset)
                ort_text = ctc_decode(ort_out, charset)
                row["marrow_text"] = marrow_text
                row["ort_text"] = ort_text
                row["text_match"] = marrow_text == ort_text
                if not row["text_match"]:
                    failed = True
            if not row["parity"]:
                failed = True
            if args.profile:
                row["profile"] = profile_rows
            report["cases"].append(row)
            text_note = ""
            if kind == "rec":
                text_note = f" text_match={row['text_match']}"
            print(
                f"{name} threads={threads} marrow_ms={marrow_ms:.3f} ort_ms={ort_ms:.3f} "
                f"ratio={row['ratio']:.3f} max_abs={diff:.6g} parity={row['parity']}{text_note}"
            )
            if args.profile:
                for op, info in sorted(profile_rows.items(), key=lambda item: -item[1]["ms"]):
                    print(f"  op {op} calls={info['calls']} ms={info['ms']:.3f}")

        if args.guard_det:
            continue
        heron_dir = work / f"heron_t{threads}"
        write_npy(work / "heron_images.npy", heron_images)
        write_npy(work / "heron_sizes.npy", heron_sizes)
        ort_ms, ort_outs = time_ort_heron(sessions["heron"], heron_images_u8, heron_sizes_i64, args.warmup, args.runs)
        marrow_ms, profile_rows = time_marrow_multi(
            binary, threads, paths["heron"], heron_dir,
            [work / "heron_images.npy", work / "heron_sizes.npy"],
            args.warmup, args.runs, args.profile,
        )
        marrow_scores = np.load(heron_dir / "out_2.npy")
        marrow_boxes = np.load(heron_dir / "out_1.npy")
        marrow_labels = np.load(heron_dir / "out_0.npy")
        score_diff = max_abs(marrow_scores, ort_outs[2])
        marrow_score_flat = marrow_scores.reshape(-1)
        ort_score_flat = ort_outs[2].reshape(-1)
        keep = (marrow_score_flat >= 0.3) | (ort_score_flat >= 0.3)
        box_diff = max_abs(marrow_boxes.reshape(-1, 4)[keep], ort_outs[1].reshape(-1, 4)[keep]) if np.any(keep) else 0.0
        label_match = bool(np.array_equal(
            np.rint(marrow_labels.reshape(-1)[keep]).astype(np.int64),
            ort_outs[0].reshape(-1)[keep].astype(np.int64),
        )) if np.any(keep) else True
        diff = max(score_diff, box_diff)
        row = {
            "name": "heron_640",
            "kind": "heron",
            "threads": threads,
            "marrow_ms": marrow_ms,
            "ort_ms": ort_ms,
            "ratio": marrow_ms / ort_ms if ort_ms else None,
            "max_abs": diff,
            "score_max_abs": score_diff,
            "box_max_abs": box_diff,
            "label_match": bool(label_match),
            "parity": diff <= PARITY_ATOL and bool(label_match),
        }
        if not row["parity"]:
            failed = True
        if args.profile:
            row["profile"] = profile_rows
        report["cases"].append(row)
        print(
            f"heron_640 threads={threads} marrow_ms={marrow_ms:.3f} ort_ms={ort_ms:.3f} "
            f"ratio={row['ratio']:.3f} max_abs={diff:.6g} parity={row['parity']} labels={label_match}"
        )
        if args.profile:
            for op, info in sorted(profile_rows.items(), key=lambda item: -item[1]["ms"]):
                print(f"  op {op} calls={info['calls']} ms={info['ms']:.3f}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
