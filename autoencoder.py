# Experiment 1: autoencoder without quantization (float32 latent).
# One model for each C = 3, 6, 12, 24, then PSNR against bitrate.
#   python autoencoder.py            Food-101, images 200 x 200 (default)
#   python autoencoder.py cifar10    CIFAR-10, images 32 x 32
# Results go to results/<dataset>/baseline/

import os
import sys
import math
import torch
import matplotlib.pyplot as plt
from torch import nn
from torchvision.utils import save_image
from models.conv import ConvAutoencoder
from data import get_loaders

# data: pixels between 0 and 1 (see data.py)
dataset = sys.argv[1] if len(sys.argv) > 1 else "food101"
if dataset == "cifar10":
    train_loader, val_loader, test_loader = get_loaders("cifar10", taille = None, patch = None, n_test = 10000, batch_size = 64)
else:
    # for a quicker test: get_loaders(dataset, batch_size = 64, n_train = 20000)
    train_loader, val_loader, test_loader = get_loaders(dataset, batch_size = 64)

out = "results/" + dataset + "/baseline/"
os.makedirs(out, exist_ok = True)

device = "cuda" if torch.cuda.is_available() else "cpu"
loss_fn = nn.MSELoss()

bpps = []
psnrs = []

# one model per value of C, same seed every time
for c in [3, 6, 12, 24]:
    torch.manual_seed(0)
    model = ConvAutoencoder(c).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)

    # training: 5 epochs, MSE between the image and its reconstruction
    for epoch in range(5):
        for x, label in train_loader:
            x = x.to(device)
            x_hat = model(x)
            loss = loss_fn(x_hat, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print("  epoch", epoch, "loss", loss.item())

    # 8 test images and their reconstruction, always the same ones
    x, labels = next(iter(test_loader))
    x = x.to(device)
    with torch.no_grad():
        x_hat = model(x)

    save_image(torch.cat([x[:8], x_hat[:8]]), out + "reconstruction_c" + str(c) + ".png", nrow = 8)
    torch.save(model.state_dict(), out + "autoencoder_c" + str(c) + ".pt")

    # mean MSE over the whole test set
    total = 0.0
    with torch.no_grad():
        for x, labels in test_loader:
            x = x.to(device)
            total += loss_fn(model(x), x).item() * len(x)

    mse = total / len(test_loader.dataset)
    psnr = 10 * math.log10(1 / mse)
    # bitrate: the encoder divides height and width by 4, so there are c x (H / 4) x (W / 4)
    # values of 32 bits for H x W pixels, that is c x 32 / 16 whatever the image size
    bpp = c * 32 / 16
    print("C", c, "bpp", bpp, "test MSE", mse, "PSNR", psnr)
    bpps.append(bpp)
    psnrs.append(psnr)

# rate-distortion curve
plt.plot(bpps, psnrs, marker = "o")
plt.xlabel("bpp")
plt.ylabel("PSNR (dB)")
plt.savefig(out + "rd_curve.png")