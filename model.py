import torch
from torch import nn

def quantize(z, bits):
    if bits == 16:
        return z.half().float()
    levels = 2 ** bits - 1
    z_q = torch.round(z * levels) / levels
    return z + (z_q - z).detach()

class Autoencoder(nn.Module):
    def __init__(self, c, bits = None):
        super().__init__()
        self.bits = bits
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size = 4, stride = 2, padding = 1),
            nn.ReLU(),
            nn.Conv2d(32, c, kernel_size = 4, stride = 2, padding = 1),
            nn.Sigmoid(),
        )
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
