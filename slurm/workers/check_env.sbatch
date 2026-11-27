#!/bin/bash
#SBATCH --job-name=hp3_check_env
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=shell_outputs/out/%x_%j.out
#SBATCH --error=shell_outputs/err/%x_%j.err
# Checks that the env, the GPU and every weight file work. Submit from ~/nikhil_hp3:
#   cd ~/nikhil_hp3 && sbatch code/slurm/workers/check_env.sbatch
source "$HOME/nikhil_hp3/code/slurm/workers/_common.sh"

python - <<'EOF'
import hashlib, pathlib, torch
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
x = torch.randn(2048, 2048, device="cuda"); torch.fft.fft2(x); torch.cuda.synchronize()
print("GPU FFT ok")
for p in sorted(pathlib.Path("weights").rglob("*")):
    if p.suffix in (".pth", ".safetensors"):
        print(f"  {p}  {p.stat().st_size/1e6:.1f} MB  sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}")
from src.geoloc.swin_retriever import SwinRetriever
SwinRetriever(device="cuda", weights_path="weights/swin_tiny_patch4_window7_224.pth")
print("Swin-Tiny weights load OK (no missing tensors)")
from src.geoloc.desc_retriever import DescriptorRetriever
DescriptorRetriever("vit_small_patch14_dinov2", "weights/dinov2_vits14.pth", 224, device="cuda")
print("DINOv2 weights load OK")
EOF

echo "--- unit tests (CPU) ---"
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests 2>&1 | tail -5
echo "CHECK_ENV FINISHED"
