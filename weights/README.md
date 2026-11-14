# Model Weights Directory (`weights/`)

This directory is the designated local storage location for deep learning model checkpoint weights (`.pth`, `.pt`, `.onnx`).

---

## Why is this folder initially empty?

1. **Repository Size & Best Practices**:
   Deep learning weight checkpoints for vision transformers and feature matchers (Swin-Tiny, ConvNeXt, SAMF, XoFTR) typically range from **100 MB to 2 GB+** per file. Following standard software engineering and machine learning practices, large binary weight files are **never committed into version control** (Git) to keep the repository lightweight and cloneable.

2. **Self-Contained Default Initialization**:
   - The embedders (`SwinTinyEmbedder`, `ConvNeXtEmbedder`) use `timm` backbones with ImageNet initialization by default when `weights_path: null`.
   - The candidate filters (`XoFTRFilter`, `MinimaXoFTRFilter`, `XoFTRPlusPlusFilter`) implement a built-in fallback scorer (ORB + SSIM) when `weights_path: null`.
   - This ensures the **entire pipeline runs end-to-end immediately** on any machine without requiring pre-downloaded checkpoints.

---

## Supported Model Checkpoints

When fine-tuned weights are available, place them in this directory and reference them in `configs/pipeline_config.yaml`:

| Model / Component | Expected Filename | Configuration Path in `pipeline_config.yaml` |
|---|---|---|
| **SAMF (Fine-tuned Swin)** | `samf_finetuned.pth` | `offline.embedder.params.weights_path: "weights/samf_finetuned.pth"`<br>`online.embedder.params.weights_path: "weights/samf_finetuned.pth"` |
| **ConvNeXt Backbone** | `convnext_tiny.pth` | `offline.embedder.params.weights_path: "weights/convnext_tiny.pth"` |
| **XoFTR Matcher** | `xoftr.pth` | `online.candidate_filter.params.weights_path: "weights/xoftr.pth"` |
| **MinimaXoFTR (Edge)** | `minima_xoftr.pth` | `online.candidate_filter.params.weights_path: "weights/minima_xoftr.pth"` |

---

## Loading State Dict Convention

All embedders and filters in `src/components/` automatically handle common PyTorch checkpoint wrappers (e.g. stripping `module.` prefixes from DistributedDataParallel checkpoints and loading either the direct `state_dict` or `{ 'state_dict': ... }` dictionaries).

