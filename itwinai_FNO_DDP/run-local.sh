#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p artifacts
test "$(git -C .upstream rev-parse HEAD)" = fc5b2a53e2f6a03b611ea0abf0a0176ee6b8042f
{
    date --iso-8601=seconds
    python --version
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
    lscpu | grep 'Model name'
    echo "OMP_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OPENBLAS_NUM_THREADS MKL_NUM_THREADS=$MKL_NUM_THREADS"
} > artifacts/hardware.txt
python -c 'import torch; print(torch.cuda.get_device_name(), torch.__version__)'
python .upstream/tutorials/claude-skill/fno-darcy/train.py --epochs 1 --checkpoint artifacts/upstream.pt | tee artifacts/upstream.log
python local_train.py --parity 2>&1 | tee artifacts/parity.log
CUDA_VISIBLE_DEVICES="" torchrun --standalone --nproc-per-node=2 ddp_smoke.py 2>&1 | tee artifacts/ddp-smoke.log
python darcy.py | tee artifacts/data.log
python local_train.py 2>&1 | tee artifacts/train.log
python evaluate.py 2>&1 | tee artifacts/evaluate.log
python summarize.py | tee artifacts/summary.log
