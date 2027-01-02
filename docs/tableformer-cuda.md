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

## Host reads that block CUDA decode

`Context.to_f32_vec` reads `CpuF32` storage only. A CUDA tensor raises `DeviceMismatch`.

The decoder calls `to_f32_vec` on the tag logits after every step. The box head calls it on the box tensor and the class tensor. Those reads are required for greedy argmax and for the host matcher. They are not CPU fallbacks of the network ops. The current CUDA load path does not copy those tensors to the CPU first, so a CUDA run fails at the first logit read.

Token ids are created on the CPU. `maybe_dev` uploads them before `embedding`.

## Host stages

Page resize, table crop, normalize, OTSL cell building, and text-cell matching run on the host. They do not use CUDA ops.

## What remains GPU-unverified

Weight upload, device forward, and the host copies above have not been run on a GPU in this environment.
