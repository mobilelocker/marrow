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
| direct 3x3 for large maps with at most 64 output channels | 3274.395 | 1660.975 | 5526.759 | 21.680 | 11.982 | 13.155 | kept |
| resident Add, Mul, and Clip use the SIMD broadcast kernels | 1701.587 | 882.289 | 5475.015 | 12.606 | 6.344 | 13.114 | kept |
| blocked GEMM for NN products with K at least 256 | 1674.015 | 782.601 | 3971.316 | 11.172 | 5.670 | 9.514 | kept |
| SIMD row copies in stride-1 im2col | 1708.729 | 797.993 | 3862.207 | 11.788 | 5.787 | 9.462 | kept |
| fuse Conv with Relu, HardSwish, or HardSigmoid | 1588.250 | 709.466 | 3980.449 | 14.528 | 5.334 | 9.559 | kept |
| send wide small-K GEMM through the blocked kernel | 1922.597 | 757.043 | 4028.771 | 16.995 | 5.482 | 9.670 | reverted |
| packed 1x1 convolution with cached weight panels | 1520.510 | 603.905 | 3535.245 | 10.784 | 4.397 | 8.523 | kept |
| Winograd F(2x2, 3x3) for stride-1 3x3 with at least 32 channels | 1538.016 | 602.181 | 4328.752 | 9.573 | 4.310 | 10.486 | reverted |
| fuse Add with a following Relu | 1488.442 | 561.940 | 3865.297 | 13.726 | 4.250 | 9.363 | reverted |
| SIMD spatial mean for GlobalAveragePool | 1426.629 | 602.905 | 3705.346 | 9.760 | 4.313 | 8.836 | kept |
| split packed 1x1 panels across threads without tile copies | 1427.742 | 602.062 | 3751.607 | 8.978 | 4.318 | 9.113 | kept |
| write depthwise planes straight into the output | 1357.427 | 590.772 | 3699.549 |  |  |  | reverted |
| walk strided copies with an odometer | 1383.521 | 609.694 | 3616.060 |  |  |  | reverted |

Baseline parity passed on all cases. Detection max abs stayed under `4e-4`. Recognition logits stayed under `6e-6`, and decoded text matched ONNX Runtime.

The direct 3x3 path runs only when the output map has at least `16384` pixels, at most `128` input channels, and at most `64` output channels. That covers the detection `24x96x3x3` maps and leaves recognition and Heron on the existing im2col path.

This row was measured on main `da250d0`. The same host still runs the previous broadcast binary at detection `2252 ms`, so the absolute times above are not comparable with the earlier rows. On that main, the same-session medians were detection `3668.409 ms`, recognition `1664.907 ms`, and Heron `5534.089 ms`. The direct kernel cut detection by about `11%`. Recognition and Heron stayed flat. Parity passed on every case.

The resident CPU path now sends Add, Mul, and Clip through `Context` and skips the SIMD broadcast kernels. That is the largest remaining gap. At 4 threads detection is Conv `913.711 ms`, Add `749.074 ms`, and Clip `438.819 ms`. Recognition batch 8 is Conv `575.925 ms` and Mul `526.183 ms`. Heron is Conv `3705.879 ms` and MatMul `721.904 ms`.

Same-session medians before this change were detection `3374.926 ms`, recognition `1647.755 ms`, and Heron `5598.674 ms`. After the change, on main with the direct 3x3 kernel, they are detection `1701.587 ms`, recognition `882.289 ms`, and Heron `5475.015 ms`. Parity passed. `tools/ppocr_ort_bench.py --guard-det` times marrow and ONNX Runtime on detection `1888x736` at 4 threads and fails when the marrow/ORT ratio is more than 10 percent worse than the recorded ratio baseline.

NN GEMM with `K` below `256` stays on the row kernel. Larger `K`, including Heron 3x3 im2col, uses the blocked 6x16 kernel. At 4 threads that cut Heron from `5475.015 ms` to `3971.316 ms` and recognition batch 8 from `882.289 ms` to `782.601 ms`. Detection stayed flat. Parity passed.

Stride-1 im2col copies each interior output row with SIMD loads. A same-session check cut Heron from `5797.9 ms` to `4169.2 ms`. Detection was slightly faster and recognition stayed flat. The fixed benchmark medians are detection `1708.729 ms`, recognition `797.993 ms`, and Heron `3862.207 ms`. Parity passed.

BatchNormalization and constant affine folding were already in the load optimizer. One detection BatchNormalization remains because it follows an Add, not a Conv. The next change fuses a following Relu, HardSwish, or HardSigmoid into Conv and runs HardSwish and HardSigmoid with SIMD. A same-session check moved detection from `1784.6 ms` to `1745.5 ms` and recognition batch 8 from `860.3 ms` to `795.8 ms`. Heron stayed within noise because its Relu nodes follow Add. The fixed benchmark medians are detection `1588.250 ms`, recognition `709.466 ms`, and Heron `3980.449 ms`. Parity passed.

The CI detection guard now times marrow and ONNX Runtime on the same `1888x736` graph at 4 threads. Each side uses the median of 5 warm runs. The recorded ratio baseline is `11.487`. The guard fails when a later ratio is more than 10 percent worse than that baseline.

Sending wide GEMM products with `K` below `256` through the blocked kernel made detection slower, from `1672.047 ms` to `1922.597 ms` at 4 threads. That trial was reverted. It counts as one iteration under 3 percent.

The dedicated 1x1 kernel packs each weight into 6-row panels, caches those panels with the resident weight, and splits the spatial axis across threads. No im2col buffer is built. At 4 threads the fixed benchmark medians are detection `1520.510 ms`, recognition `603.905 ms`, and Heron `3535.245 ms`. Parity passed.

Writing depthwise planes straight into the output did not hold a gain across repeats. Walking strided copies with an odometer was also flat. Both trials were reverted. Those two trials, plus the panel-parallel 1x1 change whose detection gain stayed under 3 percent, are three consecutive iterations under 3 percent. The climb stops on main `fc88d81`.

## Final table

Five-run medians on main `fc88d81`. Parity passed on every case.

| Case | threads | marrow ms | ORT ms | ratio |
| --- | ---: | ---: | ---: | ---: |
| det 1888x736 | 1 | 2389.459 | 341.402 | 6.999 |
| det 1888x736 | 4 | 1246.775 | 117.056 | 10.651 |
| rec 8 | 1 | 776.389 | 524.650 | 1.480 |
| rec 8 | 4 | 565.451 | 138.297 | 4.089 |
| heron 640 | 1 | 8471.810 | 1185.218 | 7.148 |
| heron 640 | 4 | 3673.483 | 419.639 | 8.754 |
