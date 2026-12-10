# The model: a convolutional autoencoder and the quantization function.
# This file runs nothing, it is imported by autoencoder.py and grid.py.

import torch
from torch import nn

# rounds z (between 0 and 1) to 2^bits levels, bits = 16 means float16
def quantize(z, bits):
    if bits == 16:
        return z.half().float()
    levels = 2 ** bits - 1
    z_q = torch.round(z * levels) / levels
    # straight-through: rounded in the forward pass, gradient passes as if nothing happened
    return z + (z_q - z).detach()

# c = number of latent channels, bits = quantization during training (None = no quantization)
class Autoencoder(nn.Module):
    def __init__(self, c, bits = None):
        super().__init__()
        self.bits = bits
        # 3 x 32 x 32 -> 32 x 16 x 16 -> c x 8 x 8, the sigmoid keeps the latent between 0 and 1
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size = 4, stride = 2, padding = 1),
            nn.ReLU(),
            nn.Conv2d(32, c, kernel_size = 4, stride = 2, padding = 1),
            nn.Sigmoid(),
        )
        # c x 8 x 8 -> 32 x 16 x 16 -> 3 x 32 x 32
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c, 32, kernel_size = 4, stride = 2, padding = 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size = 4, stride = 2, padding = 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        if self.bits is not None:
            z = quantize(z, self.bits)
        x_hat = self.decoder(z)
        return x_hat
