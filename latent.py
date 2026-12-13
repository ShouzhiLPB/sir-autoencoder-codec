# Look at the 8 x 8 latent.
#   python latent.py conv 12    (model trained by grid.py, saved in results/quantization/)
# Each row: one test image, then its c latent channels as gray 8 x 8 images (enlarged).
# Result: results/latent/<arch>_c<c>.png

import os
import sys
import torch
import torch.nn.functional as F
from torchvision import datasets
from torchvision.utils import save_image
from models.conv import ConvAutoencoder
from models.vit import ViTAutoencoder

arch = sys.argv[1] if len(sys.argv) > 1 else "conv"
c = int(sys.argv[2]) if len(sys.argv) > 2 else 12
models = {"conv": ConvAutoencoder, "vit": ViTAutoencoder}

test_set = datasets.CIFAR10(root = "data", train = False, download = True)
x = torch.tensor(test_set.data[:8]).permute(0, 3, 1, 2).float().div(255)

model = models[arch](c)
model.load_state_dict(torch.load("results/quantization/" + arch + "_c" + str(c) + ".pt", map_location = "cpu"))
model.eval()

with torch.no_grad():
    z = model.encode(x)

# 8 x 8 -> 32 x 32 so it has the size of the image, gray -> 3 identical channels
z_big = F.interpolate(z, scale_factor = 4, mode = "nearest")
tiles = []
for k in range(len(x)):
    tiles.append(x[k])
    for j in range(c):
        tiles.append(z_big[k, j].unsqueeze(0).repeat(3, 1, 1))

os.makedirs("results/latent", exist_ok = True)
save_image(torch.stack(tiles), "results/latent/" + arch + "_c" + str(c) + ".png", nrow = c + 1, padding = 1, pad_value = 1)
print("saved results/latent/" + arch + "_c" + str(c) + ".png")
