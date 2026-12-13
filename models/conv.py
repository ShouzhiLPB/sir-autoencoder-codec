# Convolutional autoencoder.
# 3 x 32 x 32 image -> c x 8 x 8 latent -> 3 x 32 x 32 image

from torch import nn
from models.quantize import quantize

# c = number of latent channels, bits = quantization during training (None = no quantization)
class ConvAutoencoder(nn.Module):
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

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        if self.bits is not None:
            z = quantize(z, self.bits)
        x_hat = self.decode(z)
        return x_hat
