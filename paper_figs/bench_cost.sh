#!/bin/bash
# Controlled training-cost benchmark (WSL, desktop CPU, nothing else running):
# seconds per optimizer update for each model at the first and last curriculum
# horizons, matched 50k parameters, the study's batch sizes. Weights are random;
# only the timing is kept. Output: paper_figs/figdata/bench_cost.jsonl
cd /mnt/c/Users/super/Downloads/Molecular_LGNN_Models
PY=/home/lnn/training/gpu-venv7/bin/python
OUT=paper_figs/figdata/bench_cost.jsonl
: > $OUT
[ -f /home/lnn/data/md22_Ac-Ala3-NHMe.npz ] || cp runs/md22_kaggle/output_v8/md22_Ac-Ala3-NHMe.npz /home/lnn/data/
export JAX_PLATFORMS=cpu
$PY benchmark.py /home/lnn/data/md17_aspirin.npz --family MD17 --params 50000 --batch 16 --horizons 1 16 \
    --repeats 5 --models M1 M2 M3 M6 2>/dev/null | sed 's/^{/{"system": "aspirin", /' >> $OUT
$PY benchmark.py /home/lnn/data/md22_Ac-Ala3-NHMe.npz --family MD22 --params 50000 --batch 8 --horizons 1 16 \
    --repeats 5 --models M2 M3 M6 2>/dev/null | sed 's/^{/{"system": "ac-ala3", /' >> $OUT
echo done
