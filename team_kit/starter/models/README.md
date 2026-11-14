Put the model files that your solution loads in this folder. The harness
mounts this folder read-only at `/data/models`. `tools/freeze.py` freezes
it with `code/` and `preprocess/` before the evaluation.

This folder is optional. Weights can also be in `code/` or in your team image.

The starter image sets `HF_HOME=/data/models/hf` and
`TORCH_HOME=/data/models/torch`. As a result, you can copy the cache
folders that you download during development into this folder without
changes.

Do not download files at run time. The evaluation runs with
`--network none`.
