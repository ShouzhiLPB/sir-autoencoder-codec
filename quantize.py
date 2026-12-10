import csv
import math
import os
import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from model import Autoencoder

train_set = datasets.CIFAR10("data", train = True, download = True, transform=transforms.ToTensor())
test_set = datasets.CIFAR10("data", train = False, download = True, transform=transforms.ToTensor())

device = "cuda" if torch.cuda.is_available() else "cpu"
loss_fn = nn.MSELoss()
train_loader = DataLoader(train_set, batch_size = 64, shuffle = True)
test_loader = DataLoader(test_set, batch_size = 64, shuffle = False)

c = 12
ptq_bpps = []
ptq_psnrs = []
qat_bpps = []
qat_psnrs = []

for train_bits in [None, 8, 4]:
    torch.manual_seed(0)
    model = Autoencoder(c, train_bits).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)

    for epoch in range(5):
        for x, label in train_loader:
            x = x.to(device)
            x_hat = model(x)
            loss = loss_fn(x_hat, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    if train_bits is None:
        test_list = [None, 16, 8, 4]
        name = "ptq"
    else:
        test_list = [train_bits]
        name = "qat"

    for test_bits in test_list:
        model.bits = test_bits

        x, labels = next(iter(test_loader))
        x = x.to(device)
        with torch.no_grad():
            x_hat = model(x)
        save_image(torch.cat([x[:8], x_hat[:8]]), "results/" + name + "_" + str(test_bits) + ".png", nrow = 8)

        total = 0.0
        with torch.no_grad():
            for x, labels in test_loader:
                x = x.to(device)
                total += loss_fn(model(x), x).item() * len(x)

        mse = total / len(test_set)
        psnr = 10 * math.log10(1 / mse)
        if test_bits is None:
            bpp = c * 8 * 8 * 32 / (32 * 32)
        else:
            bpp = c * 8 * 8 * test_bits / (32 * 32)
        print(name, "bits", test_bits, "bpp", bpp, "test MSE", mse, "PSNR", psnr)

        if name == "ptq":
            ptq_bpps.append(bpp)
            ptq_psnrs.append(psnr)
        else:
            qat_bpps.append(bpp)
            qat_psnrs.append(psnr)

plt.plot(ptq_bpps, ptq_psnrs, marker = "o", label = "quantification apres entrainement (C=12)")
plt.plot(qat_bpps, qat_psnrs, marker = "s", label = "entrainement avec quantification (C=12)")

if os.path.exists("results/results.csv"):
    old_bpps = []
    old_psnrs = []
    with open("results/results.csv") as f:
        for row in csv.DictReader(f):
            old_bpps.append(float(row["bpp_float32"]))
            old_psnrs.append(float(row["psnr_test_dB"]))
    plt.plot(old_bpps, old_psnrs, marker = "x", linestyle = "--", label = "float32, C = 3, 6, 12, 24")

plt.xlabel("bpp")
plt.ylabel("PSNR (dB)")
plt.legend()
plt.grid(alpha = 0.3)
plt.savefig("results/rd_curve_quant.png")
