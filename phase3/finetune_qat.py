import os
import csv
import time
import argparse
import torch
import common

parser = argparse.ArgumentParser()
parser.add_argument("--arch", default = "all", choices = ["conv", "vit", "all"])
parser.add_argument("--c", type = int, nargs = "+", default = common.CS)
parser.add_argument("--seeds", type = int, nargs = "+", default = common.SEEDS)
parser.add_argument("--bits", type = int, nargs = "+", default = common.QAT_BITS)
parser.add_argument("--epochs", type = int, default = common.QAT_EPOCHS)
parser.add_argument("--lr", type = float, default = common.QAT_LR)
parser.add_argument("--control", action = "store_true")
parser.add_argument("--force", action = "store_true")
args = parser.parse_args()

train_x, val_x, test_x = common.load_cifar()
print("device", common.device, "fine-tuning", args.epochs, "epochs, lr", args.lr)

# fine-tunes one model, bits = None for the control (no rounding), returns the validation PSNR before / after
def finetune(arch, c, seed, bits, kind):
    path = common.model_path(arch, c, seed, kind)
    if os.path.exists(path) and not args.force:
        print("skip", path, "(already there, use --force to train again)")
        return

    start = time.time()
    # always start again from the float model, with the calibration range
    model = common.load_model(arch, c, seed, "float")
    z_min, z_max = common.load_calib(arch, c, seed)
    common.apply_calib(model, z_min, z_max)
    model.bits = bits
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr = args.lr)

    with open(common.log_path(arch, c, seed, kind), "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_psnr_quantized", "time_s"])
        before = common.psnr_from_mse(common.mse_on(model, val_x))
        writer.writerow([0, "", before, 0])
        print(arch, "C", c, "seed", seed, kind, "epoch 0 (before fine-tuning) val PSNR", round(before, 2), flush = True)
        for epoch in range(1, args.epochs + 1):
            t = time.time()
            train_loss = common.train_one_epoch(model, optimizer, train_x)
            val_psnr = common.psnr_from_mse(common.mse_on(model, val_x))
            writer.writerow([epoch, train_loss, val_psnr, round(time.time() - t, 2)])
            f.flush()
            print("  epoch", epoch, "train loss", round(train_loss, 6), "val PSNR", round(val_psnr, 2),
                  "time", round(time.time() - t, 1), "s", flush = True)

    torch.save(model.state_dict(), path)
    print("  saved", path, "gain", round(val_psnr - before, 2), "dB, time", round(time.time() - start), "s", flush = True)

for arch in common.arch_list(args.arch):
    for c in args.c:
        for seed in args.seeds:
            missing = [p for p in [common.model_path(arch, c, seed, "float"), common.model_path(arch, c, seed, "calib")]
                       if not os.path.exists(p)]
            if missing:
                print("WARNING missing", missing, "(run train_float.py and calibrate.py first)")
                continue
            for bits in args.bits:
                finetune(arch, c, seed, bits, "qat" + str(bits))
            if args.control:
                finetune(arch, c, seed, None, "floatft")
