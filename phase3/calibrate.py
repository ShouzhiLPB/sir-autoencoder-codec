import os
import argparse
import torch
import common

parser = argparse.ArgumentParser()
parser.add_argument("--arch", default = "all", choices = ["conv", "vit", "all"])
parser.add_argument("--c", type = int, nargs = "+", default = common.CS)
parser.add_argument("--seeds", type = int, nargs = "+", default = common.SEEDS)
args = parser.parse_args()

train_x, val_x, test_x = common.load_cifar()
calib_x = train_x[:common.N_CALIB]
print("calibration on", len(calib_x), "images, percentile", common.PERCENTILE)

for arch in common.arch_list(args.arch):
    for c in args.c:
        for seed in args.seeds:
            if not os.path.exists(common.model_path(arch, c, seed, "float")):
                print("WARNING missing", common.model_path(arch, c, seed, "float"), "(run train_float.py first)")
                continue
            model = common.load_model(arch, c, seed, "float")

            # latent without rounding of all calibration images, by blocks of 1000
            with torch.no_grad():
                z = torch.cat([model.encode(calib_x[i:i + 1000]) for i in range(0, len(calib_x), 1000)])
            # one row per channel, all its values (images x 8 x 8)
            values = z.transpose(0, 1).reshape(c, -1)
            z_min = torch.quantile(values, common.PERCENTILE, dim = 1)
            z_max = torch.quantile(values, 1 - common.PERCENTILE, dim = 1)

            # channel almost constant: widen the range a little so that delta is not 0
            flat = (z_max - z_min) < 1e-6
            z_min[flat] = torch.clamp(z_min[flat] - 1e-3, 0, 1)
            z_max[flat] = torch.clamp(z_max[flat] + 1e-3, 0, 1)

            path = common.model_path(arch, c, seed, "calib")
            torch.save({"z_min": z_min.cpu(), "z_max": z_max.cpu(), "percentile": common.PERCENTILE,
                        "n_images": len(calib_x)}, path)

            print(arch, "C", c, "seed", seed, "->", path)
            print("  channel   z_min   z_max   width")
            for k in range(c):
                note = "  (almost constant, widened)" if flat[k] else ""
                print("  %7d  %6.3f  %6.3f  %6.3f%s" % (k, z_min[k], z_max[k], z_max[k] - z_min[k], note))
            print("  mean width", round((z_max - z_min).mean().item(), 3), "(the range [0, 1] has width 1)")
