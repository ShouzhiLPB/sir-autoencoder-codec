# sir-autoencoder-codec
Projet SIR 4TC – codec d'image à partir d'un autoencodeur (INSA Lyon)

## Files

- `models/quantize.py`: the quantization of the latent (shared by all models)
- `models/conv.py`: convolutional autoencoder
- `models/vit.py`: Vision Transformer autoencoder (4 x 4 patches on CIFAR-10, 8 x 8 patches on Food-101, 2 transformer layers in the encoder and 2 in the decoder)
- `data.py`: data loading, Food-101 (200 x 200) or CIFAR-10
- `autoencoder.py`: experiment 1, we change the number of latent channels C (float32 latent)
- `grid.py`: experiment 2, we change C and the number of bits (post-training quantization and quantization-aware training), for one model
- `phase3/`: experiment 3 (v2), see `phase3/experiment_phase3.md`. All its code, `run_all.sh`, the compatibility check and the report `phase3/rapport_phase_3.md`
  - `phase3/tests/check_compat.py`: checks that the new quantization code gives exactly the same results as the old one
- `phase4/food101.py`: experiment 4, Food-101 200 x 200 with the quantization of phase 3 (calibrated range, PTQ and QAT), compared with JPEG
- `compare.py`: best PSNR of each model at each bitrate (reads the results of phase 3, `results/v2/eval/`)
- `latent.py`: shows the 8 x 8 latent channels of a few test images, and the histogram of each channel with the calibration range

Both models turn a 3 x 32 x 32 image into a c x 8 x 8 latent, so the bitrate is the same:
bpp = c x 8 x 8 x bits / (32 x 32).

## Run

```
python autoencoder.py
python grid.py conv
python grid.py vit
python latent.py vit 12
```

`latent.py vit 12` needs the model saved by `grid.py` (`results/quantization/<model>_c<c>.pt`).

## Results

- `results/baseline/`: experiment 1 (8 December), no sigmoid at the end of the encoder
- `results/quantization/`: experiment 2, one table and one plot per model (`grid_conv.csv`, `rd_grid_conv.png`, ...), and `rd_compare.png`
- `results/latent/`: latent images

CIFAR-10, 5 epochs, Adam, lr = 1e-3, batch size 64. PSNR on the test set.

## Experiment 4: Food-101

```
python phase4/food101.py --quick     # a few hundred images, checks that everything runs
python phase4/food101.py             # the whole run, several hours; can be stopped and started again
```

The first run downloads Food-101 (about 5 GB) into `data/`.
On 200 x 200 images the latent is c x 50 x 50, so the bitrate is still bpp = c x bits / 16.
Results in `results/food101/phase4/`: `results.csv`, `jpeg.csv`, `rd_food101.png` (our models against JPEG), `recon_<model>_c<c>.png`
(rows: original, float, PTQ calibrated 4 bits, QAT 4 bits).
