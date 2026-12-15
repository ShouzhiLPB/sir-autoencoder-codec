## Experiment 3 (v2): fair PTQ vs QAT

Why a v2: in `grid.py` every QAT model is a different training from scratch (one seed), so the PTQ / QAT
difference is mixed with the luck of training (for example ViT C = 12: QAT 8 bits 29.23 dB but the float
model itself only 26.50 dB, while PTQ 8 bits loses almost nothing). PTQ also rounds on the fixed range
[0, 1] for every channel, the most naive choice, which favours QAT.
`grid.py` and `autoencoder.py` are kept unchanged as the first experiments.

The code is in `phase3/` and uses `models/`, `data/` and `results/` of the repository root.
Run the commands from the repository root (they also work from inside `phase3/`).
Steps (results in `results/v2/`):

1. `train_float.py`: float models (no rounding), 40 epochs with a cosine learning rate, seeds 0, 1, 2, validation set = last 5000 train images.
   Check `results/v2/logs/val_curve_<arch>.png`: the curves must be flat at the end.
2. `calibrate.py`: range of each latent channel (quantiles 0.1 % and 99.9 % on 5000 train images).
3. `finetune_qat.py`: starts from the float model and trains 5 more epochs with the rounding on
   (same calibration range), one model per number of bits. `--control`: the same without rounding.
4. `evaluate.py`: PSNR on the test set, mean +- std over the seeds. PTQ = float model + calibration,
   QAT = fine-tuned model + the same calibration: only the weights differ.
5. `filesize.py`: writes the latent of test images to real `.bin` files, reads them back and decodes them.

```
python phase3/tests/check_compat.py
python phase3/train_float.py
python phase3/calibrate.py
python phase3/finetune_qat.py          # add --control to also train the control models
python phase3/evaluate.py
python phase3/filesize.py --arch conv --c 12 --method qat
python compare.py                      # compare.py and latent.py are in the repository root
```

`phase3/run_all.sh` runs everything in this order (`nohup bash phase3/run_all.sh > results/v2/logs/run_all.log 2>&1 &`): `train_float.py`, `calibrate.py`, `finetune_qat.py --control`, `evaluate.py`, `filesize.py` (ptq_calib and qat), `compare.py`, `latent.py` (every arch and C, seed 0).
