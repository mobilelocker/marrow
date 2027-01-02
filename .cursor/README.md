# Cloud Agent environment

This directory holds the fork-specific Cloud Agent image for marrow.

`environment.json` builds `.cursor/Dockerfile`, then runs `install.sh` after checkout. `start.sh` only confirms the toolchain is present. There is no service to keep alive.

The image installs Blood 0.0.30, Clang 18, LLVM 18 `llc` and `opt`, and the CUDA 12.8 compiler. The VM has no GPU, so CUDA tests skip and fatbin compiles stay compile-only.

Python oracles live in `/opt/marrow/oracle-venv`. Use `MARROW_ORACLE_PYTHON`. The runtime path stays Blood only.

Pinned weights live in `/opt/marrow/models`. Tests read `HERON_PT`, `HERON_ONNX`, `TABLEFORMER_WEIGHTS`, `TABLEFORMER_CONFIG`, `PPOCR_DET`, `PPOCR_CLS`, `PPOCR_REC`, `PPOCR_DICT`, and `MINILM_MODEL`.

Run `make env-check` to print tool versions and verify every weight checksum.
