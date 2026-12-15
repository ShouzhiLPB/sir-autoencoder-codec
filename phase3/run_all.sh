#!/bin/bash
# Experiment 3 (v2): every step one after the other, stops at the first error.
#   nohup bash phase3/run_all.sh > results/v2/logs/run_all.log 2>&1 &     (from the repository root)
# Models already saved are skipped, so the script can simply be started again after a stop.
#   1. train_float.py               float models                        -> results/v2/models/*_float.pt
#   2. calibrate.py                 range of each latent channel        -> results/v2/models/*_calib.pt
#   3. finetune_qat.py --control    QAT models (+ control models)       -> results/v2/models/*_qat<bits>.pt, *_floatft.pt
#   4. evaluate.py                  PSNR on the test set, plots         -> results/v2/eval/
#   5. filesize.py                  real file size, ptq_calib and qat   -> results/v2/filesize/
#   6. compare.py (repo root)       best curve of conv and vit          -> results/v2/eval/rd_compare.png
#   7. latent.py (repo root)        latent images and histograms        -> results/v2/latent/
set -e
# work from the repository root (the folder above phase3/)
cd "$(dirname "$0")/.."
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python; fi

step() {
    echo "===== start $* : $(date '+%Y-%m-%d %H:%M:%S')"
    $PY -u "$@"
    echo "===== end   $* : $(date '+%Y-%m-%d %H:%M:%S')"
}

mkdir -p results/v2/logs

# training and evaluation
step phase3/train_float.py
step phase3/calibrate.py
step phase3/finetune_qat.py --control
step phase3/evaluate.py

# no training: file size, comparison, latent pictures (seed 0)
step phase3/filesize.py --method ptq_calib
step phase3/filesize.py --method qat
step compare.py
for arch in conv vit; do
    for c in 3 6 12 24; do
        step latent.py --arch $arch --c $c --seed 0
    done
done

echo "===== all done : $(date '+%Y-%m-%d %H:%M:%S')"
