# Experiment 1: autoencoder without quantization (float32 latent).
# One model for each C = 3, 6, 12, 24, then PSNR against bitrate.
# Results go to results/baseline/

import math
import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from models.conv import ConvAutoencoder

# data: CIFAR-10, pixels between 0 and 1
train_set = datasets.CIFAR10("data", train = True, download = True, transform=transforms.ToTensor())
test_set = datasets.CIFAR10("data", train = False, download = True, transform=transforms.ToTensor())

device = "cuda" if torch.cuda.is_available() else "cpu"
loss_fn = nn.MSELoss()
train_loader = DataLoader(train_set, batch_size = 64, shuffle = True)
test_loader = DataLoader(test_set, batch_size = 64, shuffle = False)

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

    # 8 test images and their reconstruction, always the same ones
    x, labels = next(iter(test_loader))
    x = x.to(device)
    with torch.no_grad():
        x_hat = model(x)

    save_image(torch.cat([x[:8], x_hat[:8]]), "results/baseline/reconstruction_c" + str(c) + ".png", nrow = 8)
    torch.save(model.state_dict(), "results/baseline/autoencoder_c" + str(c) + ".pt")

    # mean MSE over the whole test set
    total = 0.0
    with torch.no_grad():
        for x, labels in test_loader:
            x = x.to(device)
            total += loss_fn(model(x), x).item() * len(x)

    mse = total / len(test_set)
    psnr = 10 * math.log10(1 / mse)
    # bitrate: c x 8 x 8 values of 32 bits, for 32 x 32 pixels
    bpp = c * 8 * 8 * 32 / (32 * 32)
    print("C", c, "bpp", bpp, "test MSE", mse, "PSNR", psnr)
    bpps.append(bpp)
    psnrs.append(psnr)

# rate-distortion curve
plt.plot(bpps, psnrs, marker = "o")
plt.xlabel("bpp")
plt.ylabel("PSNR (dB)")
plt.savefig("results/baseline/rd_curve.png")
