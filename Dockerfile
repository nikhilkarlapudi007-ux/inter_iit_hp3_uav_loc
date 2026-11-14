# Jetson Orin NX (JetPack 6 / L4T r36) submission image.
# The organisers will specify the base image; override with --build-arg BASE_IMAGE=...
# An L4T PyTorch image gives CUDA-enabled torch, which the matcher uses for GPU FFTs
# automatically (src/geoloc/matcher.py); without it the scipy CPU path is used.
ARG BASE_IMAGE=nvcr.io/nvidia/l4t-pytorch:r36.2.0-pth2.1-py3
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GEOLOC_FFT_BACKEND=auto
WORKDIR /app

# Run-time deps. torch/torchvision come from the L4T base image; LightGlue is vendored
# (third_party/lightglue, cvg/LightGlue @ 5a650c4) so it is not pip-installed.
RUN pip3 install --no-cache-dir "numpy<2.3" scipy opencv-python-headless rasterio pyproj pandas pyyaml         affine "kornia>=0.7,<1" "timm>=0.9,<1.1"

COPY src/ src/
COPY scripts/ scripts/
COPY configs/ configs/
COPY third_party/ third_party/
# camera calibration, gates, MINIMA-LightGlue, Swin-Tiny, SuperPoint/LightGlue base (torch_cache)
COPY weights/ weights/
ENV TORCH_HOME=/app/weights/torch_cache HF_HUB_OFFLINE=1

# Usage (single entry point):
#   docker run --runtime nvidia -v /ref:/data/reference -v /in:/data/input -v /out:/out -v /art:/artefacts IMAGE \
#       run --reference-dir /data/reference --input-dir /data/input --output /out/predictions.csv --work-dir /artefacts
ENTRYPOINT ["python3", "scripts/geolocate.py"]
