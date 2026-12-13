# Experiment 2: quantization of the latent, for one model.
#   python grid.py conv    convolutional autoencoder
#   python grid.py vit     Vision Transformer autoencoder
# For C = 3, 6, 12, 24 we compare:
#   ptq = post-training quantization (one model, tested at 32, 16, 8, 4, 2, 1 bits)
#   qat = quantization-aware training (one model per number of bits)
# Results go to results/quantization/

import sys
import time
import math
import csv
import torch
import matplotlib.pyplot as plt
from torch import nn
from torchvision import datasets
from models.conv import ConvAutoencoder
from models.vit import ViTAutoencoder

arch = sys.argv[1] if len(sys.argv) > 1 else "conv"
models = {"conv": ConvAutoencoder, "vit": ViTAutoencoder}

# data: CIFAR-10, the whole set is loaded on the GPU to go faster
train_set = datasets.CIFAR10(root = "data", train = True, download = True)
test_set = datasets.CIFAR10(root = "data", train = False, download = True)

device = "cuda" if torch.cuda.is_available() else "cpu"
loss_fn = nn.MSELoss()
train_x = torch.tensor(train_set.data).permute(0, 3, 1, 2).float().div(255).to(device)
test_x = torch.tensor(test_set.data).permute(0, 3, 1, 2).float().div(255).to(device)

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
            order = torch.randperm(len(train_x), device = device)
            for i in range(0, len(train_x), 64):
                x = train_x[order[i:i + 64]]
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
            torch.save(model.state_dict(), "results/quantization/" + arch + "_c" + str(c) + ".pt")
        else:
            test_list = [train_bits]
            name = "qat"

        for test_bits in test_list:
            # turn quantization on at test time
            model.bits = test_bits

            total = 0
            with torch.no_grad():
                for i in range(0, len(test_x), 1000):
                    x = test_x[i:i + 1000]
                    total += loss_fn(model(x), x).item() * len(x)

            mse = total / len(test_x)
            psnr = 10 * math.log10(1 / mse)
            if test_bits is None:
                bits = 32
            else:
                bits = test_bits
            # bitrate: c x 8 x 8 values of "bits" bits, for 32 x 32 pixels
            bpp = c * 8 * 8 * bits / (32 * 32)
            print(" ", name, bits, "bits", bpp, "bpp", "PSNR", round(psnr, 2))
            rows.append([c, name, bits, bpp, mse, psnr])
        print("  time", round(time.time() - start), "s")

# results table
#with open("results/quantization/grid_" + arch + ".csv", "w", newline = "") as f:
with open("runs/grid_" + arch + ".csv", "w", newline = "") as f:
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
plt.title(arch)
plt.legend()
plt.grid(alpha = 0.3)
#plt.savefig("results/quantization/rd_grid_" + arch + ".png")
plt.savefig("runs/rd_grid_" + arch + ".png")
