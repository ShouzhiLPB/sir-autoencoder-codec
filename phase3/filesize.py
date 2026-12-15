import os
import csv
import argparse
import torch
import common
from models.quantize import quantize, to_bytes, from_bytes

parser = argparse.ArgumentParser()
parser.add_argument("--arch", default = "all", choices = ["conv", "vit", "all"])
parser.add_argument("--c", type = int, nargs = "+", default = common.CS)
parser.add_argument("--seed", type = int, default = 0)
parser.add_argument("--method", default = "qat", choices = ["ptq_calib", "qat"])
parser.add_argument("--n-images", dest = "n_images", type = int, default = 100)
args = parser.parse_args()

train_x, val_x, test_x = common.load_cifar()
x_all = test_x[:args.n_images]
out = common.folder("filesize")
# size of one original image: 32 x 32 pixels x 3 colors x 8 bits = 3072 bytes
image_bytes = 32 * 32 * 3
seed = args.seed

for arch in common.arch_list(args.arch):
    rows = []
    for c in args.c:
        needed = [common.model_path(arch, c, seed, "float"), common.model_path(arch, c, seed, "calib")]
        missing = [p for p in needed if not os.path.exists(p)]
        if missing:
            print("WARNING missing", missing, "(skipped)")
            continue
        z_min, z_max = common.load_calib(arch, c, seed)

        for bits in [32, 16] + common.QAT_BITS:
            # which weights: the float model, or the QAT model of this number of bits
            kind = "float"
            if args.method == "qat" and bits <= 8:
                kind = "qat" + str(bits)
            if not os.path.exists(common.model_path(arch, c, seed, kind)):
                print("WARNING missing", common.model_path(arch, c, seed, kind), "(skipped)")
                continue
            model = common.load_model(arch, c, seed, kind)
            # the range is only used for 8 bits or less
            lo, hi = (z_min, z_max) if bits <= 8 else (None, None)

            folder = out + "/" + arch + "_c" + str(c) + "_s" + str(seed) + "_" + args.method + "/" + str(bits) + "bits"
            os.makedirs(folder, exist_ok = True)
            total_size = 0
            total_mse = 0.0
            for i in range(len(x_all)):
                x = x_all[i:i + 1]
                with torch.no_grad():
                    z = model.encode(x)

                # encoder side: latent -> file
                file_name = folder + "/img" + str(i) + ".bin"
                with open(file_name, "wb") as f:
                    f.write(to_bytes(z[0], bits, lo, hi))
                total_size += os.path.getsize(file_name)

                # decoder side: file -> latent -> image
                with open(file_name, "rb") as f:
                    z_file = from_bytes(f.read(), bits, z.shape, lo, hi).to(common.device)
                with torch.no_grad():
                    x_hat = model.decode(z_file)
                total_mse += torch.mean((x_hat - x) ** 2).item()

                # check: the latent read from the file is the one used by evaluate.py
                if bits <= 8:
                    diff = (z_file - quantize(z, bits, lo, hi)).abs().max().item()
                    assert diff <= 1e-6, "file and quantize() differ by " + str(diff)

            size = total_size / len(x_all)
            bpp_formula = common.bpp(c, bits)
            bpp_real = size * 8 / (32 * 32)
            psnr = common.psnr_from_mse(total_mse / len(x_all))
            print(arch, "C", c, "seed", seed, args.method, bits, "bits:", size, "bytes per image, bpp formula", bpp_formula,
                  "bpp real", bpp_real, "ratio", round(image_bytes / size, 1), "PSNR", round(psnr, 2), flush = True)
            rows.append([c, bits, size, bpp_formula, bpp_real, image_bytes / size, psnr])

    if not rows:
        continue
    path = out + "/filesize_" + arch + "_" + args.method + ".csv"
    with open(path, "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["c", "bits", "bytes_per_image", "bpp_formula", "bpp_real", "compression_ratio", "psnr"])
        writer.writerows(rows)
    print("saved", path)
