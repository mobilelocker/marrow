# TableFormer CUDA path

This note lists the TableFormer accurate ops and whether a CUDA tensor stays on the device.

This VM has no NVIDIA GPU. The device branches below were read from the op implementations. They were not executed on an L4.

## Network ops

These calls in `tableformer_model.blood` have a CUDA branch. With `strict_device` left at its default, a missing device kernel fails instead of running the CPU kernel.

| Op | Device path |
| --- | --- |
| `conv2d` | `dev_conv2d_fwd` |
| `native_batch_norm` eval | device batch-norm kernel |
| `relu`, `sigmoid`, `add`, `mul` | `dev_unary` or `dev_binary` |
| `max_pool2d_with_indices` | `dev_pool2d_fwd` |
| `adaptive_avg_pool2d` | `dev_pool2d_fwd` |
| `linear` | `dev_linear` |
| `layer_norm` | `dev_layernorm` |
| `sdpa` | `dev_sdpa` |
| `softmax` | `dev_softmax` |
| `mean_dim`, `sum_dim` | `dev_reduce_axis` |
| `embedding` | `dev_embedding` |
| `cat` | `dev_cat_checked` |
| `contiguous` | `dev_ensure_contiguous` |

`permute`, `view`, `slice_dim`, `squeeze`, and `unsqueeze` rewrite metadata and keep the tensor on its current device.

No TableFormer network op copies a GPU tensor to the CPU and runs the CPU kernel.

## Host reads for CUDA decode

`Context.to_f32_vec` reads `CpuF32` storage only. A CUDA tensor raises `DeviceMismatch`.

`Context.to_host` copies one device tensor to the CPU. `Context.to_f32_vec_host` does that copy, then reads the host values. The decoder uses `to_f32_vec_host` on the tag logits after every step. The box head uses it on the box tensor and the class tensor. Those copies cover the small tensors decode needs. Encoder activations stay on the device.

PP-OCR decode reads `OnnxTensor` values after the ONNX session copies each graph output to the host. A caller that still holds a device output can use `to_f32_vec_host`. Heron decode host reads are left to the Heron CUDA decode change.

Token ids are created on the CPU. `maybe_dev` uploads them before `embedding`.

## Host stages

Page resize, table crop, normalize, OTSL cell building, and text-cell matching run on the host. They do not use CUDA ops.

## What remains GPU-unverified

Weight upload, device forward, and the host copies above have not been run on a GPU in this environment.
