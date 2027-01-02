# Heron layout integration

This note tells bloodling-serve how to call the Heron layout path in marrow.
The runtime is Blood only. Python is used for weight download, the parity oracle, and tests.

## Model pin

docling-serve v1.43.0 ships docling 2.159.0. That release defaults layout to preset `layout_heron_default`.

| Item | Value |
| --- | --- |
| Transformers repo | `docling-project/docling-layout-heron` |
| Transformers revision | `8f39ad3c0b4c58e9c2d2c84a38465abf757272d8` |
| Safetensors SHA-256 | `00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c` |
| ONNX repo | `docling-project/docling-layout-heron-onnx` |
| ONNX revision | `40bde044036bb181c130ddf6c51792187268748f` |
| ONNX SHA-256 | `59c81a3a2923042d85034ffc487f8f47e4854117e879aef89b2b9f728fb4922a` |
| License | Apache-2.0 |
| Architecture | RT-DETRv2, ResNet-50-vd, 300 queries, 17 classes |
| ONNX opset | 18 |

Download at build or test time with `python3 tools/export_heron_onnx.py /path/outside/the/repo`. Do not commit the weight files.

## Why ONNX

The official Heron ONNX graph already includes decode, keeps one resident weight set, and matches the transformers detections on the synthetic pages used here. Loading safetensors into `marrow_nn` would require a full RT-DETRv2 implementation: ResNet-vd stem, hybrid encoder, and six deformable decoder layers. The ONNX path needed fewer new operators and keeps activations on the existing `OnnxDeviceSession` route.

The graph needs these operators that marrow did not previously run: `GridSample`, `GatherElements`, `Tile`, `Log`, `Sign`, `And`, and `Not`. Integer `Div` now truncates toward zero so label decode stays exact.

## Call sequence

1. Decode the page to packed RGB. Width and height are pixels. Pass DPI through for the serve contract. Heron itself does not use DPI.
2. Load `model.onnx` with `marrow_io.load_onnx_bytes`.
3. Call `marrow_vision.heron_run_page` for a one-shot CPU page. For serving on CPU or CUDA, call `heron_prepare_device` once, then `heron_run_page_session` for each page, then `OnnxDeviceSession.close`. The session packs 1x1 weights once. `load_onnx_bytes` folds BatchNormalization and constant affine Mul/Add once at load. `heron_run_page_device` is the one-shot GPU path.
4. Read `HeronPageResult.detections` for score-thresholded boxes and `HeronPageResult.clusters` for docling-style clusters.

CLI form:

```sh
heron_run /path/model.onnx /path/page.rgb WIDTH HEIGHT 72
```

`page.rgb` is packed RGB with `WIDTH * HEIGHT * 3` bytes.

## Preprocessing

Docling transformers preprocessing, from the pinned `preprocessor_config.json`:

- Convert to RGB
- Resize to 640 by 640 with bilinear resampling
- Rescale by `1/255`
- Do not apply ImageNet mean and std (`do_normalize` is false)
- Do not pad

The official ONNX graph accepts `images` as uint8 NCHW and `orig_target_sizes` as int64 `[width, height]`. The graph casts to float and divides by 255. marrow stores the resized pixels as float values in `0..255`.

`heron_preprocess` resizes with a triangle filter whose support grows on downsample, then rounds to the uint8 range. That matches Pillow bilinear resize within one gray level on the synthetic pages used here.

## Decode thresholds

The object detection engine default `score_threshold` is `0.3`. marrow uses the same default in `HERON_SCORE_THRESHOLD`.

Each kept query becomes a detection:

- `label_id` from the ONNX `labels` tensor
- `score` from the ONNX `scores` tensor
- box `l,t,r,b` in page pixels, clipped to the page

Label ids:

| Id | Name |
| --- | --- |
| 0 | caption |
| 1 | footnote |
| 2 | formula |
| 3 | list_item |
| 4 | page_footer |
| 5 | page_header |
| 6 | picture |
| 7 | section_header |
| 8 | table |
| 9 | text |
| 10 | title |
| 11 | document_index |
| 12 | code |
| 13 | checkbox_selected |
| 14 | checkbox_unselected |
| 15 | form |
| 16 | key_value_region |

## Cluster post-processing

`heron_postprocess` follows docling `LayoutPostprocessor` with `skip_cell_assignment=true`, which is the image-only path. Cell assignment, empty-cluster dropping, orphan clusters, and bbox adjustment from text cells stay in bloodling-serve if it has parsed cells.

Rules implemented here:

- Drop detections below the per-label confidence threshold. Most labels use `0.5`. `section_header`, `title`, `code`, checkboxes, `form`, `key_value_region`, and `document_index` use `0.45`.
- Remap `title` to `section_header`.
- Drop pictures that cover more than 90 percent of the page.
- Merge overlapping clusters when IoU or either containment ratio is above `0.8`. Regular clusters use area ratio `1.3` and confidence gap `0.05`. Pictures use `2.0` and `0.3`. Wrappers use `2.0` and `0.2`.
- Prefer `list_item` over `text` when areas are within 20 percent. Prefer `code` when the other box is 80 percent contained.
- Resolve near-identical cross-type pairs: table yields to document index, picture yields to table or document index, form or key-value region yields to a structured element, when IoU is above `0.8` and the score gap is below `0.1`.
- Attach regular children to a table, document index, or picture when the child is more than 80 percent contained. Drop those children from the top-level list.

`layout_score` is the mean cluster confidence, or `0` when no cluster remains.

## GPU notes

`heron_prepare_device` builds an `OnnxDeviceSession`, uploads every initializer once, and keeps those device copies until `close`. Later pages upload only `images` and `orig_target_sizes`. The same session cache covers PP-OCR detection, classification, and recognition graphs. TableFormer already pins its weights when the model moves to the device. `heron_prepare_device_with_budget` rejects a weight set larger than the caller budget. marrow does not read `BLOODLING_GPU_MEMORY_MB`. Pass the byte cap from the serve process.

`GridSample` has a CUDA kernel and a CPU kernel. This development VM has no GPU, so CUDA numerics and residency are unverified. Integer label decode must stay on the integer path. The session already keeps int64 metadata on the host when both operands are host tensors.

`ReduceMax`, `ReduceSum`, `TopK`, `MaxPool`, `AveragePool`, `Expand`, `Tile`, `Gather`, `GatherElements`, `Equal`, `Not`, `Mod`, `And` and integer `Cast` have device routes. `AveragePool` accepts ONNX `ceil_mode`, `count_include_pad`, dilation, and asymmetric pads. `Shape` stays on the host by design. Device `GatherElements` indices that arrive as float32 are cast to int64 on device. This VM has no GPU, so those device routes are compile-checked and CPU-tested only. The mock CUDA test checks that the second session forward uploads only the input bytes.

One 640 by 640 Heron forward moves these host bytes.

| Transfer | Forward 1 | Forward 2 and later |
| --- | --- | --- |
| `images` upload | 4915200 | 4915200 |
| `orig_target_sizes` upload | 8 | 8 |
| Initializers upload | 168572800 | 0 |
| `GatherElements` index cast | 0 host bytes | 0 host bytes |
| `labels` download | 1200 | 1200 |
| `boxes` download | 4800 | 4800 |
| `scores` download | 1200 | 1200 |

`Shape` reads dimensions only. The previous host index hop for `repeat`, `repeat_2`, and `repeat_4` is gone because the float32 index tensors stay on device and the int64 cast runs there.

## bloodling-serve handoff

Keep the ONNX file and checksum beside the service image. Call the Blood API once per page image. Feed `clusters` into the existing reading-order and table stages. If the serve path still has text cells, run the remaining cell-assignment half of `LayoutPostprocessor` after this API returns.
