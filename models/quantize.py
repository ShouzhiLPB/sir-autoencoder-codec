# Quantization of the latent, shared by all models.

import numpy as np
import torch

# rounds z (between 0 and 1) to 2^bits levels, bits = 16 means float16
def quantize(z, bits):
    if bits == 16:
        return z.half().float()
    levels = 2 ** bits - 1
    z_q = torch.round(z * levels) / levels
    # straight-through: rounded in the forward pass, gradient passes as if nothing happened
    return z + (z_q - z).detach()

# latent of one image (c x 8 x 8, between 0 and 1) -> bytes to write in a file
#   bits = 32: float32, 4 bytes per value
#   bits = 16: float16, 2 bytes per value
#   bits = 1 to 8: integer index between 0 and 2^bits - 1, written with exactly "bits" bits
def to_bytes(z, bits):
    z = z.detach().cpu().flatten().numpy()
    if bits == 32:
        return z.astype(np.float32).tobytes()
    if bits == 16:
        return z.astype(np.float16).tobytes()
    levels = 2 ** bits - 1
    q = np.round(z * levels).astype(np.uint8)
    # each index as 8 bits, keep only the last "bits" bits, then 8 bits are put in each byte
    all_bits = np.unpackbits(q[:, None], axis = 1)[:, 8 - bits:]
    return np.packbits(all_bits.flatten()).tobytes()

# bytes read from a file -> latent of shape "shape", the opposite of to_bytes
def from_bytes(data, bits, shape):
    n = int(np.prod(shape))
    if bits == 32:
        z = np.frombuffer(data, dtype = np.float32)
    elif bits == 16:
        z = np.frombuffer(data, dtype = np.float16).astype(np.float32)
    else:
        levels = 2 ** bits - 1
        all_bits = np.unpackbits(np.frombuffer(data, dtype = np.uint8))[:n * bits].reshape(n, bits)
        # put back the missing zeros in front to get 8 bits per index
        all_bits = np.concatenate([np.zeros((n, 8 - bits), dtype = np.uint8), all_bits], axis = 1)
        q = np.packbits(all_bits, axis = 1).flatten()
        z = q.astype(np.float32) / levels
    return torch.from_numpy(z.copy()).reshape(shape)    