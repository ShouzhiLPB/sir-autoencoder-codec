# sir-autoencoder-codec

Projet SIR 4TC, INSA Lyon. Image codec made with an autoencoder (PyTorch).

## Where to look first

1. `results/food101/phase4/rd_food101.png`: our models against JPEG on Food-101 (200 x 200 photos).
2. `results/v2/eval/rd_best.png`: conv against ViT on CIFAR-10, best PSNR at each bpp.
3. `phase3/rapport_phase_3.md`: full report on the quantization (in French).

## Results

CIFAR-10 (32 x 32), mean of 3 seeds:

- float32 to 8 bits: almost no loss. 8 bits is enough.
- Rounding on the real range of each channel (calibration) instead of [0, 1] is better at 4 bits and less. Example, conv C = 12, 4 bits: 27.2 dB on [0, 1], 28.3 dB calibrated.
- Training with the rounding (QAT) helps a lot at 2 and 1 bits, a little at 4 bits (+0.1 dB conv, +1 dB ViT).
- At the same bpp, ViT is better than conv. But ViT has about 20 times more parameters.
- Chosen setting for the next steps: C = 12, 4 bits, calibrated range, QAT (3 bpp).

Food-101 (200 x 200), 10 epochs, one seed, compared with JPEG on the same 2000 test images:

- Below 0.5 bpp our ViT is better than JPEG: 25.7 dB at 0.375 bpp, JPEG 23.3 dB.
- Around 0.75 bpp it is the same as JPEG (28.7 dB, JPEG about 29 dB).
- Above 1 bpp JPEG is clearly better: at 3 bpp we have 32.5 dB, JPEG has 36.7 dB already at 2.6 bpp. We have no entropy coding yet, JPEG has one.
- Same results as on CIFAR-10: 8 bits costs nothing, calibration and QAT help at 4 and 2 bits.
  Example, ViT C = 12, 2 bits: 17.2 dB on [0, 1], 21.2 dB calibrated, 29.0 dB with QAT.

## Code

- `models/`: the two models (`conv.py`, `vit.py`) and the rounding (`quantize.py`). Everything else uses them.
- `data.py`: loads Food-101 or CIFAR-10.
- `phase4/food101.py`: last experiment, Food-101 and JPEG.
- `phase3/`: quantization study on CIFAR-10 (calibration, PTQ / QAT, real file size).
- `autoencoder.py`, `grid.py`: first tries on CIFAR-10, kept for history. Their results are in `results/baseline/` and `results/quantization/`.

Run from the repository root:

```
python phase4/food101.py --quick
python phase4/food101.py
bash phase3/run_all.sh
```

## Folder structure: to do

The structure is not clean yet. The names of the code folders and of the result folders do not match
(`phase3/` writes to `results/v2/`, experiment 1 is in `results/baseline/`, experiment 2 in `results/quantization/`).
We do not change it now because the Food-101 run is still writing its results.

Plan, to agree in the team first:

- one folder per experiment, with the same name for the code and for the results,
  for example `exp3_quantization/` and `results/exp3/`, `exp4_food101/` and `results/exp4/`
- `autoencoder.py`, `grid.py` and their results go to `archive/`
- `compare.py` and `latent.py` go into the experiment folder they belong to
- test runs (`--quick`) are not committed
