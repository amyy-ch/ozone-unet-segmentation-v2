"""Presence/absence detection, false positives, camera split, and severity concordance.

    python evaluation/detection.py --data patches_512px --results results --stitched results/stitched

A patch or photograph counts as detected when the model predicts at least one injured pixel. Reports sensitivity and
specificity per patch and per photograph, detection by labeled injury level, the smallest injury detected reliably
(90% or more of patches at or above that level), false-positive area on uninjured patches, pooled Dice by camera
(the authors' iPhone at 4032 x 3024 versus network cameras) and by species and resolution, and Lin's concordance
correlation coefficient between labeled and predicted damage (per patch, and leaf-based per stitched photograph when
results/field_classes.json exists). Writes results/detection.json.
"""
import argparse, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="folder with patch_metadata.json")
ap.add_argument("--results", default="results")
ap.add_argument("--stitched", default="results/stitched")
args = ap.parse_args()
R = Path(args.results)
recs = json.load(open(R / "test_counts.json"))["records"]
npatch = Counter((e["split"], e["stem"]) for e in json.load(open(Path(args.data) / "patch_metadata.json")))
RES = {88: "4032 x 3024", 56: "3072 x 2304", 176: "6000 x 4000", 135: "5184 x 3456"}

G = np.array([r["G"] for r in recs], float); P = np.array([r["P"] for r in recs], float)
inj, det = G > 0, P > 0
pct, ppct = G / 512 ** 2 * 100, P / 512 ** 2 * 100
out = dict(patch=dict(injured=int(inj.sum()), detected=int(det[inj].sum()), sensitivity=float(det[inj].mean()),
                      uninjured=int((~inj).sum()), empty=int((~det[~inj]).sum()), specificity=float((~det[~inj]).mean())))
fp = ppct[~inj]
out["false_positives"] = dict(mean_pct_all_uninjured=float(fp.mean()), n_with_fp=int((fp > 0).sum()),
                              mean_pct_where_fp=float(fp[fp > 0].mean()) if (fp > 0).any() else 0.0, max_pct=float(fp.max()))
out["detection_by_level"] = {}
for a, b in [(0, 0.25), (0.25, 1), (1, 2), (2, 6), (6, 100)]:
    k = inj & (pct > a) & (pct <= b)
    out["detection_by_level"][f"{a} to {b}%"] = dict(n=int(k.sum()), detected=int(det[k].sum()))
reliable = None
for t in np.round(np.arange(0.25, 5.01, 0.25), 2):
    k = inj & (pct >= t)
    if det[k].mean() >= 0.9:
        reliable = float(t); break
out["smallest_reliable_pct"] = reliable
out["smallest_reliable_pixels"] = int(round(reliable / 100 * 512 ** 2)) if reliable else None

agg = defaultdict(lambda: np.zeros(3))
for r in recs:
    n = npatch[("test", r["photo"])]
    for key in ("iPhone" if n == 88 else "network cameras", f"{r['species']} at {RES[n]}"):
        agg[key] += [r["I"], r["P"], r["G"]]
out["dice_by_camera"] = {k: (float(2 * i / (p + g)) if p + g else None) for k, (i, p, g) in sorted(agg.items())}

st = json.load(open(Path(args.stitched) / "stitched.json"))["photos"]
inj_ph = [k for k, v in st.items() if v["G"] > 0]; un_ph = [k for k, v in st.items() if v["G"] == 0]
out["photo"] = dict(injured=len(inj_ph), detected=sum(st[k]["P"] > 0 for k in inj_ph), uninjured=len(un_ph),
                    empty=sum(st[k]["P"] == 0 for k in un_ph),
                    false_positive_pct_of_image={k: 100 * st[k]["P"] / (st[k]["H"] * st[k]["W"]) for k in un_ph})


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


out["ccc_patch"] = ccc(pct, ppct)
fc = R / "field_classes.json"
if fc.exists():
    ph = json.load(open(fc))["photos"]
    out["ccc_photo_leaf_based"] = ccc([v["labeled_pct"] for v in ph.values()], [v["predicted_pct"] for v in ph.values()])
json.dump(out, open(R / "detection.json", "w"), indent=1)

p_ = out["patch"]
print(f"patches: sensitivity {p_['sensitivity']:.1%} ({p_['detected']}/{p_['injured']}), specificity "
      f"{p_['specificity']:.1%} ({p_['empty']}/{p_['uninjured']})")
for k, v in out["detection_by_level"].items():
    print(f"  labeled {k:>12s}: {v['detected']}/{v['n']} detected")
print(f"detected reliably (>= 90%) from {reliable}% of a patch ({out['smallest_reliable_pixels']} px)")
print(f"false positives: mean {out['false_positives']['mean_pct_all_uninjured']:.3f}% over all uninjured patches, "
      f"{out['false_positives']['n_with_fp']} patches with any, mean {out['false_positives']['mean_pct_where_fp']:.2f}%, "
      f"max {out['false_positives']['max_pct']:.2f}%")
print("photos:", {k: v for k, v in out["photo"].items() if k != "false_positive_pct_of_image"})
print("Dice by camera:", {k: round(v, 3) for k, v in out["dice_by_camera"].items() if v is not None})
print(f"concordance: per patch {out['ccc_patch']:.3f}" + (f", per stitched photo {out['ccc_photo_leaf_based']:.3f}" if fc.exists() else ""))
