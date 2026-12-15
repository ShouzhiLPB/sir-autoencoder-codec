import os
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase3 import common   # paths of the phase 3 results (results/v2/)

folder = common.ROOT + "/eval"

found = 0
for arch in ["conv", "vit"]:
    path = folder + "/eval_summary_" + arch + ".csv"
    if not os.path.exists(path):
        print("missing", path, "(run evaluate.py first)")
        continue
    found += 1
    with open(path) as f:
        rows = [r for r in csv.DictReader(f)]
    points = [(float(r["bpp"]), float(r["psnr_mean"]), r) for r in rows]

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
        print(" ", bpp, "bpp", round(psnr, 2), "+-", round(float(r["psnr_std"]), 2), "dB", "C", r["c"], r["method"], r["bits"], "bits")

    line = plt.plot([p[0] for p in best], [p[1] for p in best], marker = "o", label = arch)
    plt.scatter([p[0] for p in points], [p[1] for p in points], color = line[0].get_color(), alpha = 0.25, s = 12)

if found == 0:
    raise SystemExit("error: no file " + folder + "/eval_summary_<arch>.csv, run evaluate.py first")

plt.xscale("log", base = 2)
plt.xlabel("bpp")
plt.ylabel("PSNR (dB), mean over seeds")
plt.legend()
plt.grid(alpha = 0.3)
plt.savefig(folder + "/rd_compare.png")
print("saved", folder + "/rd_compare.png")
