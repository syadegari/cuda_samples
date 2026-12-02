#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH" CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p artifacts/ddp
out=$(mktemp -d "$PWD/artifacts/ddp/run-XXXXXXXX")
echo "Writing verification evidence to $out"
phase=serial
trap 'tail -n 40 "$out/$phase.log" >&2' ERR
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python verify_ddp.py serial "$out" > "$out/serial.log" 2>&1
for phase in step full first resume; do
    echo "Running $phase"
    torchrun --standalone --nproc-per-node=2 verify_ddp.py "$phase" "$out" > "$out/$phase.log" 2>&1
done
trap - ERR
python verify_ddp.py compare "$out"
