"""Color-threshold baseline restricted to the image-only leaf mask, scored on stitched photographs.

The thresholds (green chromaticity and brightness) are retuned on the stitched validation photographs inside the leaf
mask (every 4th pixel), then applied once to the stitched test photographs at full resolution. For comparison the
script also scores, on the same stitched photographs, the original baseline (no leaf mask, thresholds 0.41 and 0.70)
and the U-Net with and without the leaf mask.

    python evaluation/baseline_leaf.py --data patches_512px --leaf results/leaf --stitched results/stitched

Needs leaf_mask.py run for both val and test, and stitch_eval.py. Writes results/baseline_leaf.json.
"""
import argparse, itertools, json, os, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from photos import photos_in_split, unpack  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True)
ap.add_argument("--leaf", default="results/leaf")
ap.add_argument("--stitched", default="results/stitched")
ap.add_argument("--out", default="results/baseline_leaf.json")
args = ap.parse_args()
data, leafdir, stdir = Path(args.data), Path(args.leaf), Path(args.stitched)
TEST = photos_in_split(data, "test")


def feats(rgb):
    f = rgb.astype(np.float32); s = f.sum(2) + 1e-6
    return f[..., 1] / s, f.max(2) / 255.0


def stitched_rgb(stem, H, W):
    entries = TEST[stem]
    ph = max(e["row"] for e in entries) + 512; pw = max(e["col"] for e in entries) + 512
    rgb = np.zeros((ph, pw, 3), np.uint8)
    for e in entries:
        rgb[e["row"]:e["row"] + 512, e["col"]:e["col"] + 512] = np.asarray(
            Image.open(data / "test/images" / e["filename"]).convert("RGB"))
    return rgb[:H, :W]


val = []
for p in sorted((leafdir / "val").glob("*.npz")):
    z = np.load(p); H, W = z["shape"]
    g, v = feats(z["rgb_quarter"]); h, w = g.shape
    val.append((g, v, unpack(z["leaf"], W)[::4, ::4][:h, :w], unpack(z["gt"], W)[::4, ::4][:h, :w]))
if not val:
    sys.exit("run leaf_mask.py --split val first")
best = None
for tg, tv in itertools.product(np.round(np.arange(0.28, 0.60, 0.01), 3), np.round(np.arange(0.30, 1.01, 0.05), 3)):
    I = P = G = 0
    for g, v, leaf, gt in val:
        pm = leaf & (g < tg) & (v < tv)
        I += (pm & gt).sum(); P += pm.sum(); G += gt.sum()
    d = 2 * I / (P + G)
    if best is None or d > best[0]:
        best = (float(d), float(tg), float(tv))
print(f"validation, inside leaf mask: Dice {best[0]:.3f} at green chromaticity < {best[1]:.2f}, brightness < {best[2]:.2f}")
_, tg, tv = best

totals = {k: np.zeros(3) for k in ("baseline_leaf", "baseline_original", "unet", "unet_in_leaf")}
for p in sorted((leafdir / "test").glob("*.npz")):
    z = np.load(p); H, W = z["shape"]
    leaf, gt = unpack(z["leaf"], W), unpack(z["gt"], W)
    g, v = feats(stitched_rgb(p.stem, H, W))
    unet = unpack(np.load(stdir / f"{p.stem}.npz")["pred"], W)
    for name, pm in (("baseline_leaf", leaf & (g < tg) & (v < tv)), ("baseline_original", (g < 0.41) & (v < 0.70)),
                     ("unet", unet), ("unet_in_leaf", unet & leaf)):
        totals[name] += [(pm & gt).sum(), pm.sum(), gt.sum()]
out = dict(params=dict(green_chromaticity_below=tg, brightness_below=tv, val_dice=best[0]))
for name, (I, P, G) in totals.items():
    out[name] = dict(dice=2 * I / (P + G), iou=I / (P + G - I), precision=I / P, recall=I / G)
    print(f"{name:18s} Dice {out[name]['dice']:.3f}  IoU {out[name]['iou']:.3f}  precision {out[name]['precision']:.3f}  recall {out[name]['recall']:.3f}")
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
