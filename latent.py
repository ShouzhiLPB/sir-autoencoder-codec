import os
import argparse
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import datasets
from torchvision.utils import save_image
from phase3 import common   # paths of the phase 3 models and calibration (results/v2/)
from models.conv import ConvAutoencoder
from models.vit import ViTAutoencoder

parser = argparse.ArgumentParser()
parser.add_argument("old", nargs = "*", help = "old way: arch c (model of grid.py)")
parser.add_argument("--arch", default = "conv", choices = ["conv", "vit"])
parser.add_argument("--c", type = int, default = 12)
parser.add_argument("--seed", type = int, default = 0)
args = parser.parse_args()

# one row per image: the image, then its c channels as gray images
def save_latent_images(x, z, c, path):
    # 8 x 8 -> 32 x 32 so it has the size of the image, gray -> 3 identical channels
    z_big = F.interpolate(z, scale_factor = 4, mode = "nearest")
    tiles = []
    for k in range(len(x)):
        tiles.append(x[k])
        for j in range(c):
            tiles.append(z_big[k, j].unsqueeze(0).repeat(3, 1, 1))
    save_image(torch.stack(tiles), path, nrow = c + 1, padding = 1, pad_value = 1)
    print("saved", path)

if args.old:
    # old way, same as before
    arch = args.old[0]
    c = int(args.old[1]) if len(args.old) > 1 else 12
    models = {"conv": ConvAutoencoder, "vit": ViTAutoencoder}

    test_set = datasets.CIFAR10(root = common.DATA, train = False, download = True)
    x = torch.tensor(test_set.data[:8]).permute(0, 3, 1, 2).float().div(255)

    model = models[arch](c)
    model.load_state_dict(torch.load(common.REPO + "/results/quantization/" + arch + "_c" + str(c) + ".pt", map_location = "cpu"))
    model.eval()
    with torch.no_grad():
        z = model.encode(x)

    os.makedirs(common.REPO + "/results/latent", exist_ok = True)
    save_latent_images(x, z, c, common.REPO + "/results/latent/" + arch + "_c" + str(c) + ".png")
else:
    arch, c, seed = args.arch, args.c, args.seed

    train_x, val_x, test_x = common.load_cifar()
    model = common.load_model(arch, c, seed, "float")
    z_min, z_max = common.load_calib(arch, c, seed)
    out = common.folder("latent")
    name = out + "/" + arch + "_c" + str(c) + "_s" + str(seed)

    x = test_x[:8]
    with torch.no_grad():
        z = model.encode(x)
    save_latent_images(x.cpu(), z.cpu(), c, name + ".png")

    # values of each channel on the calibration images
    calib_x = train_x[:common.N_CALIB]
    with torch.no_grad():
        z = torch.cat([model.encode(calib_x[i:i + 1000]) for i in range(0, len(calib_x), 1000)])
    values = z.transpose(0, 1).reshape(c, -1).cpu()
    z_min = z_min.cpu()
    z_max = z_max.cpu()

    cols = min(c, 6)
    rows = (c + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize = (3 * cols, 2.4 * rows), squeeze = False)
    for k in range(rows * cols):
        ax = axes[k // cols][k % cols]
        if k >= c:
            ax.axis("off")
            continue
        ax.hist(values[k].numpy(), bins = 60, range = (0, 1), color = "tab:blue", alpha = 0.7)
        # the 4 levels of 2 bits: on [0, 1], and on the calibration range
        for j in range(4):
            ax.axvline(j / 3, color = "gray", linestyle = ":", linewidth = 1)
            ax.axvline(z_min[k] + j / 3 * (z_max[k] - z_min[k]), color = "tab:green", linestyle = "--", linewidth = 1)
        ax.axvline(z_min[k], color = "tab:red", linewidth = 1.5)
        ax.axvline(z_max[k], color = "tab:red", linewidth = 1.5)
        ax.set_title("channel " + str(k), fontsize = 9)
        ax.set_yticks([])
        ax.set_xlim(0, 1)
    handles = [
        plt.Line2D([], [], color = "tab:red", linewidth = 1.5, label = "calibration z_min / z_max"),
        plt.Line2D([], [], color = "gray", linestyle = ":", label = "2 bit levels on [0, 1]"),
        plt.Line2D([], [], color = "tab:green", linestyle = "--", label = "2 bit levels on the calibration range"),
    ]
    fig.legend(handles = handles, loc = "lower center", ncol = 3, fontsize = 9)
    fig.suptitle(arch + ", C = " + str(c) + ", seed " + str(seed) + ": latent values on " + str(len(calib_x)) + " calibration images")
    plt.tight_layout(rect = (0, 0.06, 1, 0.95))
    plt.savefig(name + "_hist.png", dpi = 110)
    plt.close()
    print("saved", name + "_hist.png")
