# Checks that the new quantization code is compatible with the old one (used by grid.py and autoencoder.py).
#   python phase3/tests/check_compat.py
# The old code is read from git (commit 06d5534, before experiment 3 v2). Random latents only, no CIFAR-10.
# Prints OK for each check, stops with an AssertionError if a check fails.

import os
import sys
import math
import subprocess
import types
import numpy as np
import torch

# repository root = two folders above phase3/tests/
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from models.quantize import quantize, to_bytes, from_bytes, to_indices
from models.conv import ConvAutoencoder
from models.vit import ViTAutoencoder

OLD_COMMIT = "06d5534"

# loads an old file of the repo as a module (its imports of models.* use the new files)
def old_module(path):
    source = subprocess.run(["git", "show", OLD_COMMIT + ":" + path], capture_output = True, text = True, check = True, cwd = REPO).stdout
    module = types.ModuleType("old_" + path.replace("/", "_"))
    exec(source, module.__dict__)
    return module

old_q = old_module("models/quantize.py")
old_conv = old_module("models/conv.py")
old_vit = old_module("models/vit.py")

torch.manual_seed(0)
c = 12
# a batch of latents in [0, 1] like after the sigmoid, with a few exact 0, 1 and half-way values
z = torch.sigmoid(torch.randn(16, c, 8, 8) * 3)
z[0, 0, 0, :4] = torch.tensor([0.0, 1.0, 0.5, 0.25])
zeros = torch.zeros(c)
ones = torch.ones(c)

# 1. quantize without range = old formula round(z * levels) / levels, and = range [0, 1] given as tensors
for b in [8, 4, 2, 1]:
    levels = 2 ** b - 1
    new = quantize(z, b)
    assert torch.equal(new, old_q.quantize(z, b)), "quantize differs from old quantize, bits " + str(b)
    assert torch.equal(new, z + (torch.round(z * levels) / levels - z)), "quantize differs from the formula, bits " + str(b)
    with_range = quantize(z, b, zeros, ones)
    assert torch.allclose(new, with_range, atol = 1e-6), "range [0, 1] as tensors differs, bits " + str(b)
    print("OK quantize", b, "bits: same as old, max diff with explicit [0, 1] range", (new - with_range).abs().max().item())
assert torch.equal(quantize(z, 16), old_q.quantize(z, 16))
print("OK quantize 16 bits")

# straight-through: the gradient is 1 everywhere
zg = z.clone().requires_grad_(True)
quantize(zg, 2, torch.rand(c) * 0.3, 0.7 + torch.rand(c) * 0.3).sum().backward()
assert torch.equal(zg.grad, torch.ones_like(z))
print("OK straight-through gradient")

# 2. to_bytes / from_bytes: same as quantize, right number of bytes, with and without range
z_min = torch.rand(c) * 0.3
z_max = 0.6 + torch.rand(c) * 0.4
one = z[0]
for b in range(1, 9):
    n_bytes = math.ceil(c * 64 * b / 8)
    for rng in [(None, None), (z_min, z_max)]:
        data = to_bytes(one, b, rng[0], rng[1])
        assert len(data) == n_bytes, "wrong size " + str(len(data)) + " " + str(n_bytes)
        back = from_bytes(data, b, one.shape, rng[0], rng[1])
        assert torch.allclose(back, quantize(one, b, rng[0], rng[1]), atol = 1e-6), "file differs from quantize, bits " + str(b)
        # batch of one image, like file_size.py does
        back4 = from_bytes(data, b, (1,) + tuple(one.shape), rng[0], rng[1])
        assert torch.allclose(back4, quantize(one.unsqueeze(0), b, rng[0], rng[1]), atol = 1e-6)
        q = to_indices(one, b, rng[0], rng[1])
        assert q.dtype == np.uint8 and q.shape == tuple(one.shape) and q.max() <= 2 ** b - 1
    # without range, the bytes are exactly the old ones
    assert to_bytes(one, b) == old_q.to_bytes(one, b)
    assert torch.equal(from_bytes(to_bytes(one, b), b, one.shape), old_q.from_bytes(to_bytes(one, b), b, one.shape))
    print("OK to_bytes / from_bytes", b, "bits:", n_bytes, "bytes, same bytes as old code")
for b in [32, 16]:
    assert to_bytes(one, b) == old_q.to_bytes(one, b)
    assert len(to_bytes(one, b)) == c * 64 * b // 8
    assert torch.equal(from_bytes(to_bytes(one, b), b, one.shape), old_q.from_bytes(to_bytes(one, b), b, one.shape))
print("OK to_bytes / from_bytes 32 and 16 bits")

# 3. state_dict: same keys and shapes as the old models, old weights load, same outputs
for name, new_class, old_class in [("conv", ConvAutoencoder, old_conv.ConvAutoencoder), ("vit", ViTAutoencoder, old_vit.ViTAutoencoder)]:
    for cc in [3, 24]:
        torch.manual_seed(0)
        old_model = old_class(cc)
        torch.manual_seed(0)
        new_model = new_class(cc)
        old_sd = old_model.state_dict()
        new_sd = new_model.state_dict()
        assert list(old_sd.keys()) == list(new_sd.keys()), name + " keys differ"
        assert all(old_sd[k].shape == new_sd[k].shape for k in old_sd)
        # same seed -> same initial weights (the new attributes do not use the random generator)
        assert all(torch.equal(old_sd[k], new_sd[k]) for k in old_sd)
        new_model = new_class(cc)
        new_model.load_state_dict(old_sd)
        old_model.eval()
        new_model.eval()
        x = torch.rand(4, 3, 32, 32)
        with torch.no_grad():
            for b in [None, 16, 8, 4, 2, 1]:
                old_model.bits = b
                new_model.bits = b
                assert torch.equal(old_model(x), new_model(x)), name + " output differs, bits " + str(b)
        # a range does not change the state_dict
        new_model.set_range(z_min[:cc], z_max[:cc])
        assert list(new_model.state_dict().keys()) == list(old_sd.keys())
        print("OK", name, "C", cc, ": same keys, same init, old state_dict loads, same outputs for 32/16/8/4/2/1 bits")

# old .pt file written by the old code, loaded with torch.load like grid.py / latent.py
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "old_conv_c12_tmp.pt")
torch.save(old_conv.ConvAutoencoder(12).state_dict(), path)
ConvAutoencoder(12).load_state_dict(torch.load(path, map_location = "cpu"))
os.remove(path)
print("OK old .pt file loads")

print("all checks passed")
