# Compare the models at equal bitrate.
# Reads results/quantization/grid_conv.csv and grid_vit.csv (run grid.py first).
# For each model, keeps the best PSNR reachable at each bitrate (all C, bits and ptq/qat mixed).
# Result: results/quantization/rd_compare.png

import os
import csv
import matplotlib.pyplot as plt

for arch in ["conv", "vit"]:
    path = "results/quantization/grid_" + arch + ".csv"
    if not os.path.exists(path):
        print("missing", path)
        continue
    with open(path) as f:
        rows = [r for r in csv.DictReader(f)]
    points = [(float(r["bpp"]), float(r["psnr"]), r) for r in rows]

    # best point at each bitrate
    top = {}
    for bpp, psnr, r in points:
        if bpp not in top or psnr > top[bpp][1]:
            top[bpp] = (bpp, psnr, r)

    # best curve: a point is kept if no cheaper point is better
    best = []
    for bpp in sorted(top):
        if not best or top[bpp][1] > best[-1][1]:
            best.append(top[bpp])

    print(arch)
    for bpp, psnr, r in best:
        print(" ", bpp, "bpp", round(psnr, 2), "dB", "C", r["c"], r["method"], r["bits"], "bits")

    line = plt.plot([p[0] for p in best], [p[1] for p in best], marker = "o", label = arch)
    plt.scatter([p[0] for p in points], [p[1] for p in points], color = line[0].get_color(), alpha = 0.25, s = 12)

plt.xscale("log", base = 2)
plt.xlabel("bpp")
plt.ylabel("PSNR (dB)")
plt.legend()
plt.grid(alpha = 0.3)
plt.savefig("results/quantization/rd_compare.png")
