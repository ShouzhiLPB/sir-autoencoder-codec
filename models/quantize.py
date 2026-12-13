# Quantization of the latent, shared by all models.

import torch

# rounds z (between 0 and 1) to 2^bits levels, bits = 16 means float16
def quantize(z, bits):
    if bits == 16:
        return z.half().float()
    levels = 2 ** bits - 1
    z_q = torch.round(z * levels) / levels
    # straight-through: rounded in the forward pass, gradient passes as if nothing happened
    return z + (z_q - z).detach()
