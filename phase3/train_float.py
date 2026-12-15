import os
import csv
import time
import argparse
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common

parser = argparse.ArgumentParser()
parser.add_argument("--arch", default = "all", choices = ["conv", "vit", "all"])
parser.add_argument("--c", type = int, nargs = "+", default = common.CS)
parser.add_argument("--seeds", type = int, nargs = "+", default = common.SEEDS)
parser.add_argument("--epochs", type = int, default = common.FLOAT_EPOCHS)
parser.add_argument("--force", action = "store_true")
args = parser.parse_args()

train_x, val_x, test_x = common.load_cifar()
common.folder("models")
common.folder("logs")
print("device", common.device, "train", len(train_x), "val", len(val_x))

for arch in common.arch_list(args.arch):
    for c in args.c:
        for seed in args.seeds:
            path = common.model_path(arch, c, seed, "float")
            if os.path.exists(path) and not args.force:
                print("skip", path, "(already there, use --force to train again)")
                continue

            start = time.time()
            torch.manual_seed(seed)
            model = common.build_model(arch, c)
            optimizer = torch.optim.Adam(model.parameters(), lr = common.LR)
            # cosine schedule: the learning rate goes from LR down to 0 over the epochs,
            # small steps at the end make the model settle (flat validation curve)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = args.epochs)
            print(arch, "C", c, "seed", seed, "params", sum(p.numel() for p in model.parameters()))

            with open(common.log_path(arch, c, seed, "float"), "w", newline = "") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "lr", "train_loss", "val_psnr", "time_s"])
                for epoch in range(1, args.epochs + 1):
                    t = time.time()
                    lr = optimizer.param_groups[0]["lr"]
                    train_loss = common.train_one_epoch(model, optimizer, train_x)
                    scheduler.step()
                    val_psnr = common.psnr_from_mse(common.mse_on(model, val_x))
                    writer.writerow([epoch, lr, train_loss, val_psnr, round(time.time() - t, 2)])
                    f.flush()
                    print("  epoch", epoch, "lr", "%.2e" % lr, "train loss", round(train_loss, 6), "val PSNR", round(val_psnr, 2),
                          "time", round(time.time() - t, 1), "s", flush = True)

            torch.save(model.state_dict(), path)
            print("  saved", path, "time", round(time.time() - start), "s", flush = True)

# validation curves of every configuration asked (also the ones skipped), one picture per arch
for arch in common.arch_list(args.arch):
    plt.figure(figsize = (8, 5))
    colors = {3: "tab:blue", 6: "tab:orange", 12: "tab:green", 24: "tab:red"}
    styles = ["-", "--", ":", "-."]
    for c in args.c:
        for i, seed in enumerate(args.seeds):
            log = common.log_path(arch, c, seed, "float")
            if not os.path.exists(log):
                continue
            with open(log) as f:
                rows = list(csv.DictReader(f))
            epochs = [int(r["epoch"]) for r in rows]
            psnrs = [float(r["val_psnr"]) for r in rows]
            plt.plot(epochs, psnrs, color = colors.get(c, "black"), linestyle = styles[i % 4], marker = ".",
                     label = "C=" + str(c) + " seed " + str(seed))
            # still going up? compare the mean of the last 3 epochs with the 3 before
            if len(psnrs) >= 6:
                gain = sum(psnrs[-3:]) / 3 - sum(psnrs[-6:-3]) / 3
                if gain > 0.1:
                    print("WARNING", arch, "C", c, "seed", seed, "validation PSNR still going up:",
                          round(gain, 2), "dB over the last 3 epochs, maybe more epochs are needed")
    plt.xlabel("epoch")
    plt.ylabel("validation PSNR (dB)")
    plt.title(arch + ": float training")
    plt.grid(alpha = 0.3)
    plt.legend(fontsize = 7, ncol = 2)
    plt.tight_layout()
    out = common.ROOT + "/logs/val_curve_" + arch + ".png"
    plt.savefig(out, dpi = 120)
    plt.close()
    print("saved", out)
