import os
import sys
import csv
import math
import torch
from torchvision import datasets
from models.conv import ConvAutoencoder
from models.vit import ViTAutoencoder
from models.quantize import quantize, to_bytes, from_bytes

arch = sys.argv[1] if len(sys.argv) > 1 else "conv"
models = {"conv": ConvAutoencoder, "vit": ViTAutoencoder}
n_images = 100

test_set = datasets.CIFAR10(root = "data", train = False, download = True)
x_all = torch.tensor(test_set.data[:n_images]).permute(0, 3, 1, 2).float().div(255)
# size of one original image: 32 x 32 pixels x 3 colors x 8 bits = 3072 bytes
image_bytes = 32 * 32 * 3

rows = []
for c in [3, 6, 12, 24]:
    path = "results/quantization/" + arch + "_c" + str(c) + ".pt"
    if not os.path.exists(path):
        print("missing", path, "(run grid.py first)")
        continue
    model = models[arch](c)
    model.load_state_dict(torch.load(path, map_location = "cpu"))
    model.eval()

    for bits in [32, 16, 8, 4, 2, 1]:
        folder = "results/filesize/" + arch + "_c" + str(c) + "/" + str(bits) + "bits"
        os.makedirs(folder, exist_ok = True)
        total_size = 0
        total_mse = 0.0
        for i in range(n_images):
            x = x_all[i:i + 1]
            with torch.no_grad():
                z = model.encode(x)

            # encoder side: latent -> file
            file_name = folder + "/img" + str(i) + ".bin"
            with open(file_name, "wb") as f:
                f.write(to_bytes(z[0], bits))
            total_size += os.path.getsize(file_name)

            # decoder side: file -> latent -> image
            with open(file_name, "rb") as f:
                z_file = from_bytes(f.read(), bits, z.shape)
            with torch.no_grad():
                x_hat = model.decode(z_file)
            total_mse += torch.mean((x_hat - x) ** 2).item()

            # check: the latent read from the file is the same as the one used in grid.py
            if bits < 32:
                assert torch.allclose(z_file, quantize(z, bits), atol = 1e-6), "file and quantize() differ"

        size = total_size / n_images
        bpp_formula = c * 8 * 8 * bits / (32 * 32)
        bpp_real = size * 8 / (32 * 32)
        psnr = 10 * math.log10(1 / (total_mse / n_images))
        print(arch, "C", c, bits, "bits:", size, "bytes per image, bpp formula", bpp_formula,
              "bpp real", bpp_real, "ratio", round(image_bytes / size, 1), "PSNR", round(psnr, 2))
        rows.append([c, bits, size, bpp_formula, bpp_real, image_bytes / size, psnr])

os.makedirs("results/filesize", exist_ok = True)
with open("results/filesize/filesize_" + arch + ".csv", "w", newline = "") as f:
    writer = csv.writer(f)
    writer.writerow(["c", "bits", "bytes_per_image", "bpp_formula", "bpp_real", "compression_ratio", "psnr"])
    writer.writerows(rows)
print("saved results/filesize/filesize_" + arch + ".csv")

#Chạy bằng python filesize.py conv hoặc python filesize.py vit, sau khi đã chạy grid.py, vì script này dùng các mô hình .pt mà grid.py lưu lại. Script làm như sau:
# Với mỗi $C$ và mỗi mức 32, 16, 8, 4, 2, 1 bit, lấy 100 ảnh test đầu tiên.
# Phía encoder: encode ảnh, gọi to_bytes, ghi ra results/filesize/<arch>_c<C>/<bits>bits/img<i>.bin, rồi đo kích thước bằng os.path.getsize.
# Phía decoder: đọc lại file, gọi from_bytes, decode, rồi tính PSNR. Như vậy PSNR là của ảnh dựng lại chỉ từ file, đúng như đề bài yêu cầu.
# Kiểm tra bằng assert rằng latent đọc từ file trùng với quantize() dùng trong grid.py.
# Ghi bảng results/filesize/filesize_<arch>.csv với các cột: số byte mỗi ảnh, bpp theo công thức, bpp thật, tỉ lệ nén so với ảnh gốc (3072 byte), PSNR.