# Experiment 2: quantization of the latent, for one model.
#   python grid.py conv              convolutional autoencoder, Food-101 (200 x 200)
#   python grid.py vit               Vision Transformer autoencoder, Food-101 (200 x 200)
#   python grid.py conv cifar10      same, on CIFAR-10 (32 x 32)
# For C = 3, 6, 12, 24 we compare:
#   ptq = post-training quantization (one model, tested at 32, 16, 8, 4, 2, 1 bits)
#   qat = quantization-aware training (one model per number of bits)
# Results go to results/<dataset>/quantization/

import os
import sys
import time
import math
import csv
import torch
import matplotlib.pyplot as plt
from torch import nn
from models.conv import ConvAutoencoder
from models.vit import ViTAutoencoder
from data import get_loaders

arch = sys.argv[1] if len(sys.argv) > 1 else "conv"
dataset = sys.argv[2] if len(sys.argv) > 2 else "food101"
models = {"conv": ConvAutoencoder, "vit": ViTAutoencoder}

# data: pixels between 0 and 1 (see data.py)
if dataset == "cifar10":
    train_loader, val_loader, test_loader = get_loaders("cifar10", taille = None, patch = None, n_test = 10000, batch_size = 64)
else:
    # for a quicker test: get_loaders(dataset, batch_size = 64, n_train = 20000)
    train_loader, val_loader, test_loader = get_loaders(dataset, batch_size = 64)

out = "results/" + dataset + "/quantization/"
os.makedirs(out, exist_ok = True)

device = "cuda" if torch.cuda.is_available() else "cpu"
loss_fn = nn.MSELoss()

rows = []

# 4 values of C x 5 ways of training = 20 models
for c in [3, 6, 12, 24]:
    for train_bits in [None, 8, 4, 2, 1]:
        start = time.time()
        torch.manual_seed(0)
        model = models[arch](c, train_bits).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)
        n_params = sum(p.numel() for p in model.parameters())
        print(arch, "C", c, "train bits", train_bits, "params", n_params)

        # training: 5 epochs, batches of 64 random images
        for epoch in range(5):
            for x, label in train_loader:
                x = x.to(device)
                x_hat = model(x)
                loss = loss_fn(x_hat, x)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            print("  epoch", epoch, "loss", loss.item())

        # the model trained without quantization is tested at all precisions and saved, the others at their own
        if train_bits is None:
            test_list = [None, 16, 8, 4, 2, 1]
            name = "ptq"
            torch.save(model.state_dict(), out + arch + "_c" + str(c) + ".pt")
        else:
            test_list = [train_bits]
            name = "qat"

        for test_bits in test_list:
            # turn quantization on at test time
            model.bits = test_bits

            total = 0
            with torch.no_grad():
                for x, label in test_loader:
                    x = x.to(device)
                    total += loss_fn(model(x), x).item() * len(x)

            mse = total / len(test_loader.dataset)
            psnr = 10 * math.log10(1 / mse)
            if test_bits is None:
                bits = 32
            else:
                bits = test_bits
            # bitrate: the encoder divides height and width by 4, so c x (H / 4) x (W / 4)
            # values of "bits" bits for H x W pixels, that is c x bits / 16 whatever the image size
            bpp = c * bits / 16
            print(" ", name, bits, "bits", bpp, "bpp", "PSNR", round(psnr, 2))
            rows.append([c, name, bits, bpp, mse, psnr])
        print("  time", round(time.time() - start), "s")

# results table
with open(out + "grid_" + arch + ".csv", "w", newline = "") as f:
    writer = csv.writer(f)
    writer.writerow(["c", "method", "bits", "bpp", "mse", "psnr"])
    writer.writerows(rows)

# one color per C, solid line = ptq, dashed = qat
colors = {3: "tab:blue", 6: "tab:orange", 12: "tab:green", 24: "tab:red"}
for c in [3, 6, 12, 24]:
    ptq = [r for r in rows if r[0] == c and r[1] == "ptq"]
    qat = [r for r in rows if r[0] == c and r[1] == "qat"]
    plt.plot([r[3] for r in ptq], [r[5] for r in ptq], marker = "o", color = colors[c], label = "C=" + str(c) + " PTQ")
    plt.plot([r[3] for r in qat], [r[5] for r in qat], marker = "s", linestyle = "--", color = colors[c], label = "C=" + str(c) + " QAT")
plt.xscale("log", base = 2)
plt.xlabel("bpp")
plt.ylabel("PSNR (dB)")
plt.title(arch + " " + dataset)
plt.legend()
plt.grid(alpha = 0.3)
plt.savefig(out + "rd_grid_" + arch + ".png")
