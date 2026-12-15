import os
import sys
import math

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
from torch import nn
from torchvision import datasets
from models.conv import ConvAutoencoder
from models.vit import ViTAutoencoder

# ---- constants (easy to change) ----
ARCHS = ["conv", "vit"]
CS = [3, 6, 12, 24]
SEEDS = [0, 1, 2]
QAT_BITS = [8, 4, 2, 1]

FLOAT_EPOCHS = 40
QAT_EPOCHS = 5
BATCH = 64
LR = 1e-3
QAT_LR = 1e-4

N_VAL = 5000          # validation images, taken from the end of the CIFAR-10 train set
N_CALIB = 5000        # calibration images, taken from the start of train_x
PERCENTILE = 0.001    # calibration range = quantiles 0.1 % and 99.9 % of each channel

GRID_IMAGES = list(range(8))   # test images shown in the comparison picture

DATA = REPO + "/data"
ROOT = REPO + "/results/v2"

device = "cuda" if torch.cuda.is_available() else "cpu"
loss_fn = nn.MSELoss()
models = {"conv": ConvAutoencoder, "vit": ViTAutoencoder}

# "conv", "vit" or "all" -> list of architectures
def arch_list(arch):
    if arch == "all":
        return ARCHS
    return [arch]

# ---- data ----

# CIFAR-10 as tensors N x 3 x 32 x 32 between 0 and 1, already on the device
# val_x = last N_VAL images of the train set, train_x = the rest, test_x = the test set
def load_cifar():
    train_set = datasets.CIFAR10(root = DATA, train = True, download = True)
    test_set = datasets.CIFAR10(root = DATA, train = False, download = True)
    all_x = torch.tensor(train_set.data).permute(0, 3, 1, 2).float().div(255)
    test_x = torch.tensor(test_set.data).permute(0, 3, 1, 2).float().div(255)
    train_x = all_x[:len(all_x) - N_VAL]
    val_x = all_x[len(all_x) - N_VAL:]
    return train_x.to(device), val_x.to(device), test_x.to(device)

# ---- models ----

def build_model(arch, c, bits = None):
    return models[arch](c, bits).to(device)

# one epoch over train_x in a random order (the order comes from the torch seed), returns the mean MSE
def train_one_epoch(model, optimizer, train_x):
    model.train()
    order = torch.randperm(len(train_x), device = device)
    total = 0.0
    for i in range(0, len(train_x), BATCH):
        x = train_x[order[i:i + BATCH]]
        x_hat = model(x)
        loss = loss_fn(x_hat, x)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x)
    return total / len(train_x)

# mean MSE of the model (with its own bits and range) on x, by blocks of 1000 images
def mse_on(model, x):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(x), 1000):
            xb = x[i:i + 1000]
            total += loss_fn(model(xb), xb).item() * len(xb)
    return total / len(x)

def psnr_from_mse(mse):
    return 10 * math.log10(1 / mse)

# bitrate: c x 8 x 8 values of "bits" bits, for 32 x 32 pixels (bits = 32 for float32, 16 for float16)
def bpp(c, bits):
    return c * 8 * 8 * bits / (32 * 32)

# ---- file names ----

# kind = "float", "calib", "qat8", "qat4", "qat2", "qat1" or "floatft"
def model_path(arch, c, seed, kind):
    return ROOT + "/models/" + arch + "_c" + str(c) + "_s" + str(seed) + "_" + kind + ".pt"

def log_path(arch, c, seed, kind):
    return ROOT + "/logs/" + arch + "_c" + str(c) + "_s" + str(seed) + "_" + kind + ".csv"

def folder(name):
    path = ROOT + "/" + name
    os.makedirs(path, exist_ok = True)
    return path

# loads a saved model (kind = "float", "qat8", ..., "floatft") on the right architecture, bits = None
def load_model(arch, c, seed, kind):
    model = build_model(arch, c)
    model.load_state_dict(torch.load(model_path(arch, c, seed, kind), map_location = device))
    model.eval()
    return model

# calibration range of each channel -> (z_min, z_max), tensors of size c on the device
def load_calib(arch, c, seed):
    calib = torch.load(model_path(arch, c, seed, "calib"), map_location = device)
    return calib["z_min"].to(device), calib["z_max"].to(device)

def apply_calib(model, z_min, z_max):
    model.set_range(z_min, z_max)
