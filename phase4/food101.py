# Experiment 4: Food-101 (200 x 200 images), with the quantization chosen in phase 3.
#   python phase4/food101.py            the whole run (several hours, results saved after each model)
#   python phase4/food101.py --quick    a few hundred images and 1 epoch, to check that everything runs
# Run from the repository root. If stopped (Ctrl+C), start it again: finished models are skipped.
#
# For each model (conv, vit) and each C (12 first, then 3, 24, 6):
#   1. float training (no rounding), cosine learning rate
#   2. calibration: range of each latent channel = quantiles 0.1 % and 99.9 % (as in phase 3)
#   3. PTQ: the float model, rounded on [0, 1] (naive) and on the calibrated range, 8 / 4 / 2 bits
#   4. QAT: the float model fine-tuned with the rounding on (calibrated range), 4 and 2 bits
# and JPEG on the same test images, to compare with a real codec.
# The latent is c x 50 x 50 for a 200 x 200 image: bpp = c x bits / 16 (same formula as on CIFAR-10).
# Results: results/food101/phase4/

import os
import io
import sys
import csv
import math
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
import torch
from torch import nn
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.utils import save_image
from data import get_loaders
from models.conv import ConvAutoencoder
from models.vit import ViTAutoencoder

# ---- settings (easy to change) ----
QUICK = "--quick" in sys.argv
ARCHS = ["conv", "vit"]
CS = [12] if QUICK else [12, 3, 24, 6]   # in order of priority
SIZE = 200
FLOAT_EPOCHS = 1 if QUICK else 10
QAT_EPOCHS = 1 if QUICK else 2
QAT_BITS = [4, 2]
PTQ_BITS = [8, 4, 2]
LR = 1e-3
QAT_LR = 1e-4
BATCH = 32
WORKERS = 6
N_TRAIN = 512 if QUICK else None   # None = all the training images (about 74 000)
N_TEST = 200 if QUICK else 2000
PERCENTILE = 0.001
JPEG_QUALITIES = [5, 10, 20, 30, 50, 70, 90]
OUT = "results/food101/phase4" + ("_quick" if QUICK else "")

device = "cuda" if torch.cuda.is_available() else "cpu"
loss_fn = nn.MSELoss()

def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush = True)

def build(arch, c):
    if arch == "conv":
        return ConvAutoencoder(c).to(device)
    return ViTAutoencoder(c, size = SIZE, p = 8).to(device)

def bpp(c, bits):
    return c * bits / 16

def psnr(mse):
    return 10 * math.log10(1 / mse)

# mean MSE of the model (with its current bits and range) on the test images (uint8, kept on the CPU)
def mse_on(model, test_u8):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(test_u8), 50):
            x = test_u8[i:i + 50].to(device).float().div(255)
            total += loss_fn(model(x), x).item() * len(x)
    return total / len(test_u8)

def train(model, loader, epochs, lr, name):
    optimizer = torch.optim.Adam(model.parameters(), lr = lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = epochs * len(loader))
    for epoch in range(epochs):
        model.train()
        start = time.time()
        total, n = 0.0, 0
        for x, _ in loader:
            x = x.to(device, non_blocking = True)
            loss = loss_fn(model(x), x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(x)
            n += len(x)
        log("  ", name, "epoch", epoch + 1, "/", epochs, "train PSNR", round(psnr(total / n), 2), "time", round(time.time() - start), "s")

# range of each channel on the calibration images: quantiles PERCENTILE and 1 - PERCENTILE
def calibrate(model, loader, c):
    model.eval()
    zs = []
    with torch.no_grad():
        for x, _ in loader:
            zs.append(model.encode(x.to(device)).transpose(0, 1).reshape(c, -1).cpu())
    values = torch.cat(zs, dim = 1)
    # torch.quantile is limited to 16 million values: keep a random part if there are more
    if values.shape[1] > 4_000_000:
        values = values[:, torch.randperm(values.shape[1])[:4_000_000]]
    z_min = torch.quantile(values, PERCENTILE, dim = 1)
    z_max = torch.quantile(values, 1 - PERCENTILE, dim = 1)
    return z_min.to(device), z_max.to(device)

def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))

def write_rows(path, rows, fields):
    with open(path, "w", newline = "") as f:
        writer = csv.DictWriter(f, fieldnames = fields)
        writer.writeheader()
        writer.writerows(rows)

# JPEG on the same test images: real file size, PSNR on the decoded image
def jpeg_curve(test_u8):
    rows = []
    for q in JPEG_QUALITIES:
        total_mse, total_bits = 0.0, 0
        for img in test_u8:
            arr = img.permute(1, 2, 0).numpy()
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format = "JPEG", quality = q)
            total_bits += 8 * buf.tell()
            buf.seek(0)
            dec = np.asarray(Image.open(buf).convert("RGB")).astype(np.float32) / 255
            total_mse += float(((dec - arr.astype(np.float32) / 255) ** 2).mean())
        n = len(test_u8)
        rows.append({"quality": q, "bpp": total_bits / (n * SIZE * SIZE), "psnr": psnr(total_mse / n)})
        log("  JPEG quality", q, "bpp", round(rows[-1]["bpp"], 3), "PSNR", round(rows[-1]["psnr"], 2))
    return rows

# best PSNR of each model at each bitrate, all points in light colour, and JPEG
def plot(rows, jpeg_rows):
    plt.figure(figsize = (7, 4.5))
    for arch in ARCHS:
        points = [(float(r["bpp"]), float(r["psnr"])) for r in rows if r["arch"] == arch and r["method"] != "float32"]
        if not points:
            continue
        top = {}
        for b, p in points:
            top[b] = max(p, top.get(b, -1))
        best = []
        for b in sorted(top):
            if not best or top[b] > best[-1][1]:
                best.append((b, top[b]))
        line = plt.plot([p[0] for p in best], [p[1] for p in best], marker = "o", label = arch + " (best)")
        plt.scatter([p[0] for p in points], [p[1] for p in points], color = line[0].get_color(), alpha = 0.25, s = 12)
    if jpeg_rows:
        plt.plot([float(r["bpp"]) for r in jpeg_rows], [float(r["psnr"]) for r in jpeg_rows], marker = "s", color = "black", label = "JPEG")
    plt.xscale("log", base = 2)
    plt.xlabel("bpp")
    plt.ylabel("test PSNR (dB)")
    plt.title("Food-101, 200 x 200")
    plt.legend()
    plt.grid(alpha = 0.3)
    plt.tight_layout()
    plt.savefig(OUT + "/rd_food101.png", dpi = 110)
    plt.close()

def main():
    os.makedirs(OUT + "/models", exist_ok = True)
    log("device", device, "| quick" if QUICK else "")

    # val images (no augmentation) are used for the calibration
    train_loader, val_loader, test_loader = get_loaders("food101", taille = SIZE, n_train = N_TRAIN,
                                                        n_test = N_TEST, batch_size = BATCH, workers = WORKERS)
    log("train", len(train_loader.dataset), "| calibration", len(val_loader.dataset), "| test", len(test_loader.dataset))

    # test images kept once in memory as uint8 (N x 3 x 200 x 200), so every evaluation reads the same images quickly
    test_u8 = torch.cat([(x * 255).round().to(torch.uint8) for x, _ in test_loader])
    log("test images loaded", tuple(test_u8.shape))

    jpeg_path = OUT + "/jpeg.csv"
    jpeg_rows = read_rows(jpeg_path)
    if not jpeg_rows:
        jpeg_rows = jpeg_curve(test_u8)
        write_rows(jpeg_path, jpeg_rows, ["quality", "bpp", "psnr"])

    res_path = OUT + "/results.csv"
    fields = ["arch", "c", "method", "bits", "bpp", "psnr"]
    rows = read_rows(res_path)

    for c in CS:
        for arch in ARCHS:
            if any(r["arch"] == arch and int(r["c"]) == c for r in rows):
                log(arch, "C", c, "already done, skipped")
                continue
            log("=====", arch, "C", c)
            start = time.time()
            new = []

            # 1. float model
            torch.manual_seed(0)
            model = build(arch, c)
            log("  params", sum(p.numel() for p in model.parameters()))
            float_path = OUT + "/models/" + arch + "_c" + str(c) + "_float.pt"
            if os.path.exists(float_path):
                model.load_state_dict(torch.load(float_path, map_location = device))
                log("  float model loaded from", float_path)
            else:
                train(model, train_loader, FLOAT_EPOCHS, LR, "float")
                torch.save(model.state_dict(), float_path)
            model.bits = None
            new.append({"arch": arch, "c": c, "method": "float32", "bits": 32, "bpp": bpp(c, 32), "psnr": psnr(mse_on(model, test_u8))})

            # 2. calibration
            z_min, z_max = calibrate(model, val_loader, c)
            torch.save({"z_min": z_min.cpu(), "z_max": z_max.cpu()}, OUT + "/models/" + arch + "_c" + str(c) + "_calib.pt")
            log("  calibration: mean width of the range", round(float((z_max - z_min).mean()), 3), "(1 = whole [0, 1])")

            # 3. PTQ, naive range [0, 1] and calibrated range
            for bits in PTQ_BITS:
                model.bits = bits
                model.set_range(None, None)
                new.append({"arch": arch, "c": c, "method": "ptq_naive", "bits": bits, "bpp": bpp(c, bits), "psnr": psnr(mse_on(model, test_u8))})
                model.set_range(z_min, z_max)
                new.append({"arch": arch, "c": c, "method": "ptq_calib", "bits": bits, "bpp": bpp(c, bits), "psnr": psnr(mse_on(model, test_u8))})

            # pictures: original / float / PTQ calibrated 4 bits / QAT 4 bits (filled below)
            x_show = test_u8[:6].to(device).float().div(255)
            with torch.no_grad():
                model.eval()
                model.bits = None
                show = [x_show, model(x_show)]
                model.bits = 4
                model.set_range(z_min, z_max)
                show.append(model(x_show))

            # 4. QAT: fine-tune a copy of the float model with the rounding on
            for bits in QAT_BITS:
                torch.manual_seed(0)
                qat = build(arch, c)
                qat.load_state_dict(torch.load(float_path, map_location = device))
                qat.bits = bits
                qat.set_range(z_min, z_max)
                train(qat, train_loader, QAT_EPOCHS, QAT_LR, "QAT " + str(bits) + " bits")
                torch.save(qat.state_dict(), OUT + "/models/" + arch + "_c" + str(c) + "_qat" + str(bits) + ".pt")
                new.append({"arch": arch, "c": c, "method": "qat", "bits": bits, "bpp": bpp(c, bits), "psnr": psnr(mse_on(qat, test_u8))})
                if bits == 4:
                    with torch.no_grad():
                        show.append(qat(x_show))

            save_image(torch.cat(show), OUT + "/recon_" + arch + "_c" + str(c) + ".png", nrow = 6)

            for r in new:
                log("  ", r["method"], r["bits"], "bits", r["bpp"], "bpp", "PSNR", round(r["psnr"], 2))
            rows += new
            write_rows(res_path, rows, fields)
            plot(rows, jpeg_rows)
            log("  done in", round((time.time() - start) / 60, 1), "min, results in", OUT)

    plot(rows, jpeg_rows)
    log("all done")

# needed on Windows: the data loader workers start this file again, and must not run the experiment
if __name__ == "__main__":
    main()
