"""Field-class agreement (Table 4): damage relative to the image-only leaf mask, binned into the six network classes.

Damage % = injured pixels inside the leaf mask / leaf-mask pixels * 100, from the labels and from the U-Net.
Class rule used in the paper (network protocol): 0 = no injury, and any damage above 0% is at least class 1:
    0 | (0, 6] | (6, 25] | (25, 50] | (50, 75] | (75, 100]
For comparison the script also reports the first draft's rule, which rounds to a whole percent first (below 0.5% -> 0).
Patch level: test patches whose leaf mask covers at least 25% of the patch. Photo level: stitched photographs.

    python evaluation/field_classes.py --results results --leaf results/leaf --stitched results/stitched

Needs evaluate.py (masks.npz, test_counts.json), leaf_mask.py --split test, and stitch_eval.py.
Writes results/field_classes.json and results/table4_field_classes.csv.
"""
import argparse, csv, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from photos import unpack  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--results", default="results")
ap.add_argument("--leaf", default="results/leaf")
ap.add_argument("--stitched", default="results/stitched")
ap.add_argument("--min-leaf", type=float, default=0.25)
args = ap.parse_args()
R, LEAF, ST = Path(args.results), Path(args.leaf) / "test", Path(args.stitched)
CLASSES = ["0%", "1 to 6%", "7 to 25%", "26 to 50%", "51 to 75%", "76 to 100%"]

recs = json.load(open(R / "test_counts.json"))["records"]
z = np.load(R / "masks.npz")
PRED = np.unpackbits(z["pred"], axis=1).astype(bool).reshape(-1, 512, 512)
GT = np.unpackbits(z["gt"], axis=1).astype(bool).reshape(-1, 512, 512)


def cls_strict(p):
    return 0 if p <= 0 else 1 if p <= 6 else 2 if p <= 25 else 3 if p <= 50 else 4 if p <= 75 else 5


def cls_round(p):
    return cls_strict(int(np.floor(p + 0.5)))


def kappa_qw(a, b, k=6):
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (w * O).sum() / (w * E).sum(), O


leaf = {}
for p in LEAF.glob("*.npz"):
    q = np.load(p); leaf[p.stem] = unpack(q["leaf"], q["shape"][1])

rows, outside, total = [], 0, 0
for i, r in enumerate(recs):
    L = np.zeros((512, 512), bool)
    lm = leaf[r["photo"]][r["row"]:r["row"] + 512, r["col"]:r["col"] + 512]
    L[:lm.shape[0], :lm.shape[1]] = lm
    n = L.sum()
    outside += int((GT[i] & ~L).sum()); total += int(GT[i].sum())
    if n / 512 ** 2 >= args.min_leaf:
        rows.append(((GT[i] & L).sum() / n * 100, (PRED[i] & L).sum() / n * 100))
t = np.array([a for a, _ in rows]); p = np.array([b for _, b in rows])
out = dict(n_patches=len(rows), labeled_injury_inside_leaf=1 - outside / total,
           r2=float(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()), mae=float(abs(t - p).mean()))
for name, f in (("strict", cls_strict), ("rounded", cls_round)):
    tc = np.array([f(v) for v in t]); pc = np.array([f(v) for v in p])
    k, O = kappa_qw(tc, pc)
    out[name] = dict(exact=float((tc == pc).mean()), within_one=float((abs(tc - pc) <= 1).mean()), kappa=float(k),
                     confusion=O.astype(int).tolist())
photos = {}
for q in sorted(ST.glob("*.npz")):
    s = np.load(q); W = s["shape"][1]
    Pm, Gm, L = unpack(s["pred"], W), unpack(s["gt"], W), leaf[q.stem]
    tp, pp = (Gm & L).sum() / L.sum() * 100, (Pm & L).sum() / L.sum() * 100
    photos[q.stem] = dict(labeled_pct=float(tp), predicted_pct=float(pp), labeled_class=CLASSES[cls_strict(tp)],
                          predicted_class=CLASSES[cls_strict(pp)])
out["photos"] = photos
out["photos_exact"] = sum(v["labeled_class"] == v["predicted_class"] for v in photos.values())
json.dump(out, open(R / "field_classes.json", "w"), indent=1)

with open(R / "table4_field_classes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Labeled class"] + CLASSES + ["Total"])
    O = np.array(out["strict"]["confusion"])
    for i, c in enumerate(CLASSES):
        w.writerow([c] + O[i].tolist() + [int(O[i].sum())])
    w.writerow(["Total"] + O.sum(0).tolist() + [int(O.sum())])

s = out["strict"]
print(f"{len(rows)} patches with at least {args.min_leaf:.0%} leaf: exact {s['exact']:.1%}, within one class "
      f"{s['within_one']:.1%}, kappa {s['kappa']:.2f} (rounded rule: exact {out['rounded']['exact']:.1%}, kappa "
      f"{out['rounded']['kappa']:.2f}); R2 {out['r2']:.3f}, MAE {out['mae']:.2f} pp")
print(f"labeled injury inside the leaf mask: {out['labeled_injury_inside_leaf']:.1%}; stitched photos exact "
      f"{out['photos_exact']} of {len(photos)}")
