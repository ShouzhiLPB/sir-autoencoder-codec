# Vision Transformer autoencoder.
# The image is cut into p x p patches, each patch is one token:
#   CIFAR-10, p = 4:  3 x 32 x 32 image -> 64 tokens -> c numbers per token -> c x 8 x 8 latent
#   Food-101, p = 8:  3 x 200 x 200 image -> 625 tokens -> c x 2 x 2 numbers per token -> c x 50 x 50 latent
# In both cases the latent is c x (H / 4) x (W / 4), the same shape as in the convolutional model,
# so the bitrate is the same. (p = 4 on 200 x 200 images would give 2500 tokens: too big for the GPU.)

import torch
from torch import nn
from models.quantize import quantize

def transformer(dim, depth, heads):
    layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout = 0.0, batch_first = True, norm_first = True)
    return nn.TransformerEncoder(layer, depth, norm = nn.LayerNorm(dim), enable_nested_tensor = False)

# c = number of latent channels, bits = quantization during training (None = no quantization)
# size = image size, p = patch size (multiple of 4), dim = size of a token inside the transformer, depth = number of layers
class ViTAutoencoder(nn.Module):
    def __init__(self, c, bits = None, size = 32, p = 4, dim = 64, depth = 2, heads = 4):
        super().__init__()
        self.bits = bits
        # calibration range of each latent channel (plain attributes, not saved in the state_dict)
        # None = range [0, 1] for every channel
        self.z_min = None
        self.z_max = None
        self.p = p
        self.n = size // self.p
        # each token gives an r x r block of the latent
        self.r = p // 4
        self.c = c
        tokens = self.n * self.n
        pixels = 3 * self.p * self.p

        # encoder: patch -> token, add position, transformer, token -> c x r x r numbers
        self.embed = nn.Linear(pixels, dim)
        self.pos_enc = nn.Parameter(torch.randn(1, tokens, dim) * 0.02)
        self.encoder = transformer(dim, depth, heads)
        self.to_latent = nn.Linear(dim, c * self.r * self.r)

        # decoder: the same thing in the other direction
        self.from_latent = nn.Linear(c * self.r * self.r, dim)
        self.pos_dec = nn.Parameter(torch.randn(1, tokens, dim) * 0.02)
        self.decoder = transformer(dim, depth, heads)
        self.to_pixels = nn.Linear(dim, pixels)

    # B x 3 x 32 x 32 -> B x 64 x 48 (one row per patch)
    def patchify(self, x):
        b = x.shape[0]
        x = x.reshape(b, 3, self.n, self.p, self.n, self.p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(b, self.n * self.n, 3 * self.p * self.p)

    # B x 64 x 48 -> B x 3 x 32 x 32
    def unpatchify(self, t):
        b = t.shape[0]
        t = t.reshape(b, self.n, self.n, 3, self.p, self.p)
        t = t.permute(0, 3, 1, 4, 2, 5)
        return t.reshape(b, 3, self.n * self.p, self.n * self.p)

    # image -> latent B x c x (H / 4) x (W / 4), between 0 and 1
    def encode(self, x):
        b = x.shape[0]
        t = self.embed(self.patchify(x)) + self.pos_enc
        t = self.encoder(t)
        z = torch.sigmoid(self.to_latent(t))
        # B x tokens x (c r r) -> B x c x (n r) x (n r)
        z = z.reshape(b, self.n, self.n, self.c, self.r, self.r)
        z = z.permute(0, 3, 1, 4, 2, 5)
        return z.reshape(b, self.c, self.n * self.r, self.n * self.r)

    # latent B x c x (H / 4) x (W / 4) -> image
    def decode(self, z):
        b = z.shape[0]
        t = z.reshape(b, self.c, self.n, self.r, self.n, self.r)
        t = t.permute(0, 2, 4, 1, 3, 5)
        t = t.reshape(b, self.n * self.n, self.c * self.r * self.r)
        t = self.from_latent(t) + self.pos_dec
        t = self.decoder(t)
        return torch.sigmoid(self.unpatchify(self.to_pixels(t)))

    # z_min, z_max: tensors of size c (from calibrate.py), moved to the device of z in quantize()
    def set_range(self, z_min, z_max):
        self.z_min = z_min
        self.z_max = z_max

    def forward(self, x):
        z = self.encode(x)
        if self.bits is not None:
            z = quantize(z, self.bits, self.z_min, self.z_max)
        x_hat = self.decode(z)
        return x_hat
