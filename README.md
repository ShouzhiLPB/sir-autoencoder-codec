# sir-autoencoder-codec
Projet SIR 4TC – codec d'image à partir d'un autoencodeur (INSA Lyon)


## Fichiers

- `model.py` : l'autoencodeur et la fonction de quantification
- `autoencoder.py` : expérience 1, on change le nombre de canaux C (latent en float32)
- `grid.py` : expérience 2, on change C et le nombre de bits (quantification après entraînement et entraînement avec quantification)

## Résultats

- `results/baseline/` : expérience 1 (8 décembre), sans sigmoïde à la fin de l'encodeur
- `results/quantization/` : expérience 2 (10 décembre), avec sigmoïde

CIFAR-10, 5 époques, Adam, lr = 1e-3, batch de 64. PSNR sur le jeu de test.

## Lancer

```
python autoencoder.py
python grid.py
```
