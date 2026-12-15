import os
import csv
import math
import argparse
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import common
from models.quantize import quantize

parser = argparse.ArgumentParser()
parser.add_argument("--arch", default = "all", choices = ["conv", "vit", "all"])
parser.add_argument("--c", type = int, nargs = "+", default = common.CS)
parser.add_argument("--seeds", type = int, nargs = "+", default = common.SEEDS)
parser.add_argument("--grid-c", dest = "grid_c", type = int, default = 12)
args = parser.parse_args()

train_x, val_x, test_x = common.load_cifar()
out = common.folder("eval")
print("test images", len(test_x))

# latent rounding of one method: bits = None (float32), 16, or 1 to 8 with a range (None = [0, 1])
def round_z(z, bits, z_min, z_max):
    if bits is None:
        return z
    return quantize(z, bits, z_min, z_max)

# mean image MSE and mean latent MSE (error made by the rounding) on x
def evaluate(model, x, bits, z_min = None, z_max = None):
    model.eval()
    total = 0.0
    total_latent = 0.0
    with torch.no_grad():
        for i in range(0, len(x), 1000):
            xb = x[i:i + 1000]
            z = model.encode(xb)
            z_q = round_z(z, bits, z_min, z_max)
            x_hat = model.decode(z_q)
            total += common.loss_fn(x_hat, xb).item() * len(xb)
            total_latent += torch.mean((z - z_q) ** 2).item() * len(xb)
    return total / len(x), total_latent / len(x)

# reconstruction of a few images
def reconstruct(model, x, bits, z_min = None, z_max = None):
    model.eval()
    with torch.no_grad():
        return model.decode(round_z(model.encode(x), bits, z_min, z_max))

def exists(arch, c, seed, kind):
    path = common.model_path(arch, c, seed, kind)
    if not os.path.exists(path):
        print("WARNING missing", path, "(skipped)")
        return False
    return True

best_curves = {}

for arch in common.arch_list(args.arch):
    raw = []
    pictures = {}
    for c in args.c:
        for seed in args.seeds:
            if not exists(arch, c, seed, "float"):
                continue
            model = common.load_model(arch, c, seed, "float")
            rows = []

            mse, mse_latent = evaluate(model, test_x, None)
            rows.append(["float32", 32, mse, 0.0])
            mse, mse_latent = evaluate(model, test_x, 16)
            rows.append(["float16", 16, mse, mse_latent])
            for bits in common.QAT_BITS:
                mse, mse_latent = evaluate(model, test_x, bits)
                rows.append(["ptq_naive", bits, mse, mse_latent])

            has_calib = exists(arch, c, seed, "calib")
            if has_calib:
                z_min, z_max = common.load_calib(arch, c, seed)
                for bits in common.QAT_BITS:
                    mse, mse_latent = evaluate(model, test_x, bits, z_min, z_max)
                    rows.append(["ptq_calib", bits, mse, mse_latent])

            # pictures: original, float32, then ptq_calib and qat at each number of bits
            show = c == args.grid_c and seed == 0
            x_show = test_x[common.GRID_IMAGES]
            if show:
                pictures["original"] = x_show
                pictures["float32"] = reconstruct(model, x_show, None)
                if has_calib:
                    for bits in common.QAT_BITS:
                        pictures["ptq_calib " + str(bits) + " bits"] = reconstruct(model, x_show, bits, z_min, z_max)

            if has_calib:
                for bits in common.QAT_BITS:
                    if not exists(arch, c, seed, "qat" + str(bits)):
                        continue
                    qat_model = common.load_model(arch, c, seed, "qat" + str(bits))
                    mse, mse_latent = evaluate(qat_model, test_x, bits, z_min, z_max)
                    rows.append(["qat", bits, mse, mse_latent])
                    if show:
                        pictures["qat " + str(bits) + " bits"] = reconstruct(qat_model, x_show, bits, z_min, z_max)

            # control model is optional, no warning if it is not there
            if os.path.exists(common.model_path(arch, c, seed, "floatft")):
                ft_model = common.load_model(arch, c, seed, "floatft")
                mse, mse_latent = evaluate(ft_model, test_x, None)
                rows.append(["floatft", 32, mse, 0.0])

            for method, bits, mse, mse_latent in rows:
                psnr = common.psnr_from_mse(mse)
                raw.append([arch, c, seed, method, bits, common.bpp(c, bits), mse, psnr, mse_latent])
            print(arch, "C", c, "seed", seed, "evaluated", len(rows), "rows", flush = True)

    if not raw:
        print("nothing to evaluate for", arch)
        continue

    with open(out + "/eval_raw_" + arch + ".csv", "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["arch", "c", "seed", "method", "bits", "bpp", "mse", "psnr", "mse_latent"])
        writer.writerows(raw)

    # summary: mean and sample standard deviation (n - 1) over the seeds
    summary = []
    keys = []
    for r in raw:
        if (r[1], r[3], r[4]) not in keys:
            keys.append((r[1], r[3], r[4]))
    for c, method, bits in keys:
        psnrs = [r[7] for r in raw if r[1] == c and r[3] == method and r[4] == bits]
        mean = sum(psnrs) / len(psnrs)
        std = 0.0
        if len(psnrs) > 1:
            std = math.sqrt(sum((p - mean) ** 2 for p in psnrs) / (len(psnrs) - 1))
        summary.append([c, method, bits, common.bpp(c, bits), mean, std, len(psnrs)])
    with open(out + "/eval_summary_" + arch + ".csv", "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["c", "method", "bits", "bpp", "psnr_mean", "psnr_std", "n_seeds"])
        writer.writerows(summary)
    print("saved", out + "/eval_raw_" + arch + ".csv", "and", out + "/eval_summary_" + arch + ".csv")

    # printed table: one line per C and number of bits
    def cell(c, method, bits):
        for s in summary:
            if s[0] == c and s[1] == method and s[2] == bits:
                return "%6.2f +- %4.2f" % (s[4], s[5])
        return "%15s" % "-"
    print()
    print(arch, "test PSNR (dB), mean +- std over seeds")
    print("   C  bits   bpp     ptq_naive        ptq_calib        qat              qat - ptq_calib")
    for c in sorted(set(s[0] for s in summary)):
        for bits in [32, 16] + common.QAT_BITS:
            if bits == 32:
                line = "  float32 " + cell(c, "float32", 32) + "   floatft " + cell(c, "floatft", 32)
            elif bits == 16:
                line = "  float16 " + cell(c, "float16", 16)
            else:
                gain = ""
                ptq = [s[4] for s in summary if s[0] == c and s[1] == "ptq_calib" and s[2] == bits]
                qat = [s[4] for s in summary if s[0] == c and s[1] == "qat" and s[2] == bits]
                if ptq and qat:
                    gain = "%+.2f" % (qat[0] - ptq[0])
                line = "  " + cell(c, "ptq_naive", bits) + "  " + cell(c, "ptq_calib", bits) + "  " + cell(c, "qat", bits) + "  " + gain
            print("  %2d  %4d  %5.2f%s" % (c, bits, common.bpp(c, bits), line))

    # rate-distortion plot: color = C, line style = method
    colors = {3: "tab:blue", 6: "tab:orange", 12: "tab:green", 24: "tab:red"}
    styles = {
        "ptq_naive": dict(linestyle = ":", marker = "o", alpha = 0.4),
        "ptq_calib": dict(linestyle = "-", marker = "o"),
        "qat": dict(linestyle = "--", marker = "s"),
        "float": dict(linestyle = "none", marker = "*", markersize = 10),
        "floatft": dict(linestyle = "none", marker = "x", markersize = 8),
    }
    plt.figure(figsize = (9, 6))
    for c in sorted(set(s[0] for s in summary)):
        for method in ["ptq_naive", "ptq_calib", "qat", "float", "floatft"]:
            if method == "float":
                pts = [s for s in summary if s[0] == c and s[1] in ["float32", "float16"]]
            else:
                pts = [s for s in summary if s[0] == c and s[1] == method]
            pts.sort(key = lambda s: s[3])
            if pts:
                plt.errorbar([s[3] for s in pts], [s[4] for s in pts], yerr = [s[5] for s in pts],
                             color = colors.get(c, "black"), capsize = 3, **styles[method])
    plt.xscale("log", base = 2)
    plt.xlabel("bpp (log scale)")
    plt.ylabel("test PSNR (dB)")
    plt.title(arch + ": PTQ vs QAT (same calibration range), mean +- std over seeds")
    plt.grid(alpha = 0.3)
    # two legends: one for the colors (C), one for the line styles (method)
    c_handles = [Line2D([], [], color = colors.get(c, "black"), label = "C = " + str(c)) for c in sorted(set(s[0] for s in summary))]
    m_names = {"ptq_naive": "PTQ on [0, 1] (old)", "ptq_calib": "PTQ calibrated", "qat": "QAT fine-tuned",
               "float": "float32 / float16", "floatft": "float fine-tuned (control)"}
    m_handles = [Line2D([], [], color = "gray", label = m_names[m], **styles[m]) for m in m_names]
    first = plt.legend(handles = c_handles, loc = "lower right", fontsize = 8)
    plt.gca().add_artist(first)
    plt.legend(handles = m_handles, loc = "best", fontsize = 8)
    plt.tight_layout()
    plt.savefig(out + "/rd_" + arch + ".png", dpi = 120)
    plt.close()
    print("saved", out + "/rd_" + arch + ".png")

    # best curve: best mean PSNR at each bpp, kept if no cheaper point is better (like compare.py)
    top = {}
    for s in summary:
        if s[3] not in top or s[4] > top[s[3]][4]:
            top[s[3]] = s
    best = []
    for b in sorted(top):
        if not best or top[b][4] > best[-1][4]:
            best.append(top[b])
    best_curves[arch] = (best, summary)
    print()
    print(arch, "best curve")
    for s in best:
        print("  %6.2f bpp  %6.2f +- %4.2f dB   C %d  %s  %d bits" % (s[3], s[4], s[5], s[0], s[1], s[2]))

    # comparison picture: one column per test image, one row per method
    if pictures:
        # order: original, float32, then ptq_calib / qat for 8, 4, 2, 1 bits
        order = ["original", "float32"]
        for bits in common.QAT_BITS:
            order += ["ptq_calib " + str(bits) + " bits", "qat " + str(bits) + " bits"]
        names = [n for n in order if n in pictures]
        n_img = len(common.GRID_IMAGES)
        fig, axes = plt.subplots(len(names), n_img, figsize = (1.2 * n_img + 1.6, 1.2 * len(names)), squeeze = False)
        for i, name in enumerate(names):
            for j in range(n_img):
                ax = axes[i][j]
                ax.imshow(pictures[name][j].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(name, rotation = 0, ha = "right", va = "center", fontsize = 9)
        fig.suptitle(arch + ", C = " + str(args.grid_c) + ", seed 0")
        plt.tight_layout()
        path = out + "/recon_" + arch + "_c" + str(args.grid_c) + "_s0.png"
        plt.savefig(path, dpi = 120)
        plt.close()
        print("saved", path)

# best curves of all archs on one plot
if best_curves:
    plt.figure(figsize = (8, 5))
    for arch, (best, summary) in best_curves.items():
        line = plt.plot([s[3] for s in best], [s[4] for s in best], marker = "o", label = arch + " best")
        plt.scatter([s[3] for s in summary], [s[4] for s in summary], color = line[0].get_color(), alpha = 0.25, s = 12)
    plt.xscale("log", base = 2)
    plt.xlabel("bpp (log scale)")
    plt.ylabel("test PSNR (dB), mean over seeds")
    plt.title("best PSNR at each bitrate (all C and methods)")
    plt.grid(alpha = 0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out + "/rd_best.png", dpi = 120)
    plt.close()
    print("saved", out + "/rd_best.png")
