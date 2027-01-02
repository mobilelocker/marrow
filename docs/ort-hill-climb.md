# ORT hill climb

This log tracks CPU inference of the real PP-OCRv4 graphs and the Heron layout graph against ONNX Runtime.
Each kept change is one pull request. A change stays only when the fixed benchmark is faster and the parity gate passes.

## Fixed benchmark

`tools/ppocr_ort_bench.py` downloads the pinned models, builds the inputs, and records 5-run medians.

| Model | File | SHA-256 |
| --- | --- | --- |
| Detection | `ch_PP-OCRv4_det_infer.onnx` | `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9` |
| Classification | `ch_ppocr_mobile_v2.0_cls_infer.onnx` | `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c` |
| Recognition | `en_PP-OCRv4_rec_infer.onnx` | `e8770c967605983d1570cdf5352041dfb68fa0c21664f49f47b155abd3e0e318` |
| Heron layout | `docling-layout-heron-onnx` rev `40bde044036bb181c130ddf6c51792187268748f` | `59c81a3a2923042d85034ffc487f8f47e4854117e879aef89b2b9f728fb4922a` |

Detection runs on three synthetic text pages at `1888x736`, `1280x736` and `960x640`.
Classification runs a batch of 6 crops at `48x192`.
Recognition runs batches of 8 and 16 crops at `48x320`.
Heron runs one synthetic `850x1100` page resized to `640x640`.
Each case is timed at `threads=1` and `threads=4`.
ONNX Runtime CPU uses the same inputs, thread count, and `ORT_ENABLE_ALL`.

Parity gate: detection maps, classification scores and recognition logits must stay within max abs `1e-3` of ONNX Runtime, and CTC decoded text on the recognition crops must match.
Heron scores must stay within max abs `1e-3`. Boxes and labels must match for every query whose score is at least `0.3` on either runtime.

## Results

| Change | det 1888x736 t4 ms | rec 8 t4 ms | heron t4 ms | det ratio to ORT | rec ratio to ORT | heron ratio to ORT | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 3997.096 | 2158.886 |  | 25.461 | 15.653 |  | kept |
| fold Conv BatchNormalization and constant affine Mul/Add | 3203.199 | 1346.193 |  | 19.493 | 10.203 |  | kept |
| SIMD and threaded scalar and channel broadcast | 2204.012 | 768.879 | 6119.132 | 16.184 | 5.403 | 14.836 | kept |
| direct 3x3 for large maps with at most 64 output channels | 1859.062 | 784.497 | 6071.996 | 12.157 | 5.630 | 14.598 | kept |

Baseline parity passed on all cases. Detection max abs stayed under `4e-4`. Recognition logits stayed under `6e-6`, and decoded text matched ONNX Runtime.

The direct 3x3 path runs only when the output map has at least `16384` pixels, at most `128` input channels, and at most `64` output channels. That covers the detection `24x96x3x3` maps and leaves recognition and Heron on the existing im2col path. A same-session check put detection about `19%` faster. Recognition and Heron stayed within measurement noise. Parity passed on every case.

At 4 threads the remaining detection time is Conv `883.387 ms`, Add `256.877 ms`, and Clip `115.727 ms`. Recognition batch 8 is Conv `482.536 ms` and HardSwish `132.533 ms`. Heron is Conv `3751.740 ms` and MatMul `586.183 ms`.
