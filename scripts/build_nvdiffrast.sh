#!/bin/bash
# Build NVIDIA nvdiffrast for Blackwell (sm_120) against the mounted PyTorch CUDA 13.0 runtime and
# cache the wheel in /models/cache/wheels. Run inside the backend container as root:
#   docker compose exec -u 0 backend bash scripts/build_nvdiffrast.sh
set -euo pipefail
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential git ninja-build
pip install -q "setuptools<82" wheel ninja "nvidia-cuda-nvcc==13.0.*" "nvidia-cuda-cccl==13.0.*" \
  "nvidia-cuda-runtime==13.0.*" "nvidia-nvvm==13.0.*" "nvidia-cuda-crt==13.0.*"
NV=$(python -c "import site;print(site.getsitepackages()[0])")/nvidia/cu13
ln -sf "$NV/lib/libcudart.so.13" "$NV/lib/libcudart.so"
export CUDA_HOME=$NV PATH=$NV/bin:$PATH TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=4
export CPATH=/opt/torch_cu130/nvidia/cu13/include LIBRARY_PATH=$NV/lib:/opt/torch_cu130/nvidia/cu13/lib
rm -rf /tmp/nvdiffrast && git clone -q --depth 1 https://github.com/NVlabs/nvdiffrast.git /tmp/nvdiffrast
mkdir -p /models/cache/wheels
pip wheel --no-build-isolation --no-deps /tmp/nvdiffrast -w /models/cache/wheels
pip install --no-deps /models/cache/wheels/nvdiffrast-*.whl
python -c "import nvdiffrast.torch as dr; dr.RasterizeCudaContext(); print('nvdiffrast OK')"
