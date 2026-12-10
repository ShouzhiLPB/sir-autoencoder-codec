# sir-autoencoder-codec
Projet SIR 4TC – codec d'image à partir d'un autoencodeur (INSA Lyon)

## Files

- `model.py`: the autoencoder and the quantization function
- `autoencoder.py`: experiment 1, we change the number of latent channels C (float32 latent)
- `grid.py`: experiment 2, we change C and the number of bits (post-training quantization and quantization-aware training)

## Results

- `results/baseline/`: experiment 1 (8 December), no sigmoid at the end of the encoder
- `results/quantization/`: experiment 2 (10 December), with sigmoid

CIFAR-10, 5 epochs, Adam, lr = 1e-3, batch size 64. PSNR on the test set.

## Run

```
python autoencoder.py
python grid.py
```
