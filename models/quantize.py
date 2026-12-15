# Quantization of the latent, shared by all models.
# Each channel k is rounded to 2^bits levels between z_min[k] and z_max[k].
# Without z_min / z_max, the range is [0, 1] for every channel (old behaviour, used by grid.py).

import numpy as np
import torch

# z_min / z_max: None, or a tensor with one value per channel (size C)
# returns them as tensors that broadcast with a latent C x 8 x 8 or B x C x 8 x 8
def channel_range(z, z_min, z_max):
    if z_min is None or z_max is None:
        return 0.0, 1.0
    z_min = torch.as_tensor(z_min).to(z.device, z.dtype).reshape(-1, 1, 1)
    z_max = torch.as_tensor(z_max).to(z.device, z.dtype).reshape(-1, 1, 1)
    return z_min, z_max

# integer index q between 0 and 2^bits - 1 (as a float tensor), and the rounded latent z_q
# (z - z_min) / (z_max - z_min) * levels is the same as (z - z_min) / delta with delta = (z_max - z_min) / levels,
# written this way so that the range [0, 1] gives exactly the old formula round(z * levels) / levels
def round_latent(z, bits, z_min = None, z_max = None):
    levels = 2 ** bits - 1
    z_min, z_max = channel_range(z, z_min, z_max)
    if torch.is_tensor(z_min):
        zc = torch.clamp(z, z_min, z_max)
    else:
        # range [0, 1]: the sigmoid already keeps z inside, no clamp (exactly the old code)
        zc = z
    q = torch.round((zc - z_min) / (z_max - z_min) * levels)
    z_q = z_min + q / levels * (z_max - z_min)
    return q, z_q

# rounds z to 2^bits levels on [z_min, z_max] (per channel), bits = 16 means float16
def quantize(z, bits, z_min = None, z_max = None):
    if bits == 16:
        return z.half().float()
    q, z_q = round_latent(z, bits, z_min, z_max)
    # straight-through: rounded in the forward pass, gradient passes as if nothing happened
    return z + (z_q - z).detach()

# latent of one image (c x 8 x 8) -> integer indices (numpy uint8, same shape), bits = 1 to 8
# (will be used later to measure the entropy and to compress the indices)
def to_indices(z, bits, z_min = None, z_max = None):
    with torch.no_grad():
        q, z_q = round_latent(z.detach().float(), bits, z_min, z_max)
    return q.cpu().numpy().astype(np.uint8)

# latent of one image (c x 8 x 8) -> bytes to write in a file
#   bits = 32: float32, 4 bytes per value
#   bits = 16: float16, 2 bytes per value
#   bits = 1 to 8: integer index between 0 and 2^bits - 1, written with exactly "bits" bits
def to_bytes(z, bits, z_min = None, z_max = None):
    if bits == 32:
        return z.detach().cpu().flatten().numpy().astype(np.float32).tobytes()
    if bits == 16:
        return z.detach().cpu().flatten().numpy().astype(np.float16).tobytes()
    q = to_indices(z, bits, z_min, z_max).flatten()
    # each index as 8 bits, keep only the last "bits" bits, then 8 bits are put in each byte
    all_bits = np.unpackbits(q[:, None], axis = 1)[:, 8 - bits:]
    return np.packbits(all_bits.flatten()).tobytes()

# bytes read from a file -> latent of shape "shape", the opposite of to_bytes
# z_min / z_max must be the same as the ones given to to_bytes
def from_bytes(data, bits, shape, z_min = None, z_max = None):
    n = int(np.prod(shape))
    if bits == 32:
        z = np.frombuffer(data, dtype = np.float32)
        return torch.from_numpy(z.copy()).reshape(shape)
    if bits == 16:
        z = np.frombuffer(data, dtype = np.float16).astype(np.float32)
        return torch.from_numpy(z.copy()).reshape(shape)
    levels = 2 ** bits - 1
    all_bits = np.unpackbits(np.frombuffer(data, dtype = np.uint8))[:n * bits].reshape(n, bits)
    # put back the missing zeros in front to get 8 bits per index
    all_bits = np.concatenate([np.zeros((n, 8 - bits), dtype = np.uint8), all_bits], axis = 1)
    q = np.packbits(all_bits, axis = 1).flatten()
    q = torch.from_numpy(q.astype(np.float32)).reshape(shape)
    # same formula as in round_latent
    z_min, z_max = channel_range(q, z_min, z_max)
    return z_min + q / levels * (z_max - z_min)
