"""Damage as a percentage of leaf area, binned into the six field classes (paper Table 4).

    python evaluation/leaf_classes.py --data patches_512px --results results

Uses results/test_counts.json and results/masks.npz from evaluate.py. Leaf pixels are bright green pixels (excess
green 2g - r - b above 0.05 on chromaticity-normalized channels and max(r, g, b) above 90) plus every labeled or
predicted injury pixel. Damage = injured leaf pixels / leaf pixels, rounded to the nearest whole percent and binned
into 0, 1 to 6, 7 to 25, 26 to 50, 51 to 75 and 76 to 100%. Reported for test patches that are at least 25% leaf and
for each test photograph after stitching its overlapping patches back together.
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="folder that contains test/images")
ap.add_argument("--results", default="results", help="folder with test_counts.json and masks.npz")
ap.add_argument("--min-leaf", type=float, default=0.25)
args = ap.parse_args()

R = Path(args.results)
recs = json.load(open(R / "test_counts.json"))["records"]
z = np.load(R / "masks.npz")
PRED = np.unpackbits(z["pred"], axis=1).astype(bool).reshape(-1, 512, 512)
GT = np.unpackbits(z["gt"], axis=1).astype(bool).reshape(-1, 512, 512)
EXG_T, BRIGHT = 0.05, 90


def leaf_mask(img, gt, pred):
    f = img.astype(np.float32)
    s = f.sum(2) + 1e-6
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    veg = ((2 * g - r - b) > EXG_T) & (f.max(2) > BRIGHT)
    return veg | gt | pred


def fclass(pct):
    p = int(np.floor(pct + 0.5))
    return 0 if p < 1 else 1 if p <= 6 else 2 if p <= 25 else 3 if p <= 50 else 4 if p <= 75 else 5


def kappa_qw(a, b, k=6):
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (w * O).sum() / (w * E).sum(), O


rows, tiles = [], defaultdict(list)
for i, rec in enumerate(recs):
    img = np.array(Image.open(Path(args.data) / "test" / "images" / rec["name"]).convert("RGB"))
    L = leaf_mask(img, GT[i], PRED[i])
    rows.append(dict(leaf=L.mean(), true=GT[i].sum() / max(L.sum(), 1) * 100, pred=PRED[i].sum() / max(L.sum(), 1) * 100))
    tiles[rec["photo"]].append((i, rec["row"], rec["col"], L))

keep = np.array([r["leaf"] for r in rows]) >= args.min_leaf
t = np.array([r["true"] for r in rows])[keep]
p = np.array([r["pred"] for r in rows])[keep]
tc, pc = np.array([fclass(v) for v in t]), np.array([fclass(v) for v in p])
k, O = kappa_qw(tc, pc)
out = dict(n_patches=len(rows), n_kept=int(keep.sum()), exact=float((tc == pc).mean()),
           adjacent=float((abs(tc - pc) <= 1).mean()), kappa_qw=float(k), confusion=O.astype(int).tolist(),
           leaf_pct_r2=float(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()), leaf_pct_mae=float(abs(t - p).mean()))

photos = {}
for ph, tl in tiles.items():
    H = max(r for _, r, _, _ in tl) + 512
    Wd = max(c for _, _, c, _ in tl) + 512
    Lc, Gc, Pc = (np.zeros((H, Wd), bool) for _ in range(3))
    for i, r, c, L in tl:
        Lc[r:r + 512, c:c + 512] |= L
        Gc[r:r + 512, c:c + 512] |= GT[i]
        Pc[r:r + 512, c:c + 512] |= PRED[i]
    tp, pp = Gc.sum() / Lc.sum() * 100, Pc.sum() / Lc.sum() * 100
    photos[ph] = dict(true_pct=float(tp), pred_pct=float(pp), true_class=fclass(tp), pred_class=fclass(pp))
out["photos"] = photos
json.dump(out, open(R / "leaf_classes.json", "w"), indent=1)
print(f"{out['n_kept']} patches: exact class {100 * out['exact']:.1f}%, within one class {100 * out['adjacent']:.1f}%, "
      f"quadratic weighted kappa {out['kappa_qw']:.2f}")
for ph, v in photos.items():
    print(f"  {ph:28s} labeled {v['true_pct']:5.2f}% (class {v['true_class']})  predicted {v['pred_pct']:5.2f}% "
          f"(class {v['pred_class']})")
print(f"wrote {R / 'leaf_classes.json'}")
