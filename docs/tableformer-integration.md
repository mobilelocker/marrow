# TableFormer accurate integration

This note is the bloodling-serve contract for docling-serve 1.43.0 table structure.

## What production runs

docling-serve 1.43.0 pins `docling-slim` 2.159.0 and `docling-ibm-models` 4.0.5. Table structure uses `TableFormerMode.ACCURATE`.

- Weights repo: `docling-project/docling-models`
- Revision: `v2.3.0`
- Files: `model_artifacts/tableformer/accurate/tableformer_accurate.safetensors` and `tm_config.json`
- Safetensors SHA-256: `2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9`
- Config SHA-256: `984e122ceb8ccf84d84c9d2882f6f2302a44b4f1e577babd6289892c36f3cffd`
- License: CDLA-Permissive-2.0
- Fetch: `python3 tools/fetch_tableformer_weights.py /path/outside/the/repo`

The fast checkpoint is a different file and is not used by the production accurate mode.

## Model

`TableModel04_rs` with a truncated ResNet-18, a 6-layer transformer encoder, a 6-layer tag decoder, and a bbox head. Input is 448 by 448. Normalization uses the means and stds in `tm_config.json`. Docling then applies `transpose(2, 1, 0)`, so the network sees channel, width, height. The published `beam_size` of 5 is unused. Decode is greedy, stops at `<end>`, and caps at 1024 steps. OTSL tags are `ecel`, `fcel`, `lcel`, `ucel`, `xcel`, `nl`, `ched`, `rhed`, and `srow`.

Load path: safetensors into `marrow_vision`. The decode loop is autoregressive and keeps weights on the selected device. An ONNX export would need a loop and a custom decoder cache, so it is the worse residency path.

## Call from bloodling-serve

1. Render the page as packed RGB with a known DPI.
2. Scale boxes into that image pixel grid.
3. Load weights once with `TableFormer.load_bytes` and keep that `TableFormer` for the process.
4. Call `TableFormer.predict_page` with the page, DPI, table boxes, and text cells. The tag decoder caches self-attention keys and values, and it caches encoder-memory keys and values for the table. Per-call tensors are released before the next call.
5. Read `TableResult.cells`. Each cell has text, box, row and column offsets, spans, and header flags.

`predict_page` scales the page to 144 DPI, resizes page height to 1024 when needed, crops each table, runs TableFormer, matches text cells, and scales boxes back to the input image. Both page resizes use OpenCV `INTER_AREA`. Downscale uses the area kernel. Upscale uses the bilinear coefficients OpenCV selects for `INTER_AREA`. The 448 crop resize stays the bilinear path used by docling `T.Resize`.

Text cells use top-left boxes in the input image. Empty strings are dropped. Matching uses intersection over the text-cell area, then the docling post-processor, including column alignment, pdf-box alignment, and orphan recovery into the row and column bands.

CLI for a smoke check:

```sh
blood build marrow_tableformer_run.main --release --frozen -o /tmp/tableformer_run
/tmp/tableformer_run WEIGHTS.safetensors PAGE.rgb WIDTH HEIGHT DPI L T R B TOKENS.txt
BLOOD_THREADS=4 /tmp/tableformer_run --threads 4 --bench 5 WEIGHTS.safetensors PAGE.rgb WIDTH HEIGHT DPI L T R B TOKENS.txt
```

`--bench` loads the weights once, warms one call, and prints the median page time of the remaining calls. Set `BLOOD_THREADS` before the process starts. `--threads 1` uses `CpuSimd`. `--threads` above 1 uses `marrow_cpu_mt`.

`TOKENS.txt` has one cell per line: `id text l t r b`.

## Device

The package uses `marrow_core.Backend`. Provide `CpuSimd` on CPU. On a CUDA host, provide the CUDA backend and load with `Device.Cuda`. This tree was verified on CPU only. CUDA residency is implemented by moving weights and activations through the existing device ops, and it is GPU-unverified here.

## Thresholds

- `pdf_cell_iou_thres` is 0.05 in the config. The matcher used by `TFPredictor.match_cells` is intersection over the PDF cell, not IoU.
- `do_cell_matching` defaults to true in docling.
- Page scale is `144 / dpi`.
