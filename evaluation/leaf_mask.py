"""Image-only leaf mask for each stitched photograph (no labels or predictions are used).

Green leaf pixels have excess green 2g - r - b > 0.05 on chromaticity-normalized channels and max(R, G, B) > 90.
Injured tissue is not green, so the green mask is closed with a disk of radius 10 px at quarter resolution (40 px at
full resolution), its holes are filled so lesions surrounded by leaf are included, and components smaller than 2,000 px
at quarter resolution (32,000 px at full resolution) are removed. The mask is upsampled back to full resolution.

    python evaluation/leaf_mask.py --data patches_512px --out results/leaf --split test
    python evaluation/leaf_mask.py --data patches_512px --out results/leaf --split val

Writes results/leaf/<split>/<photo>.npz (leaf mask, label mask, quarter-scale RGB) and summary.json, including the
share of labeled injury that falls inside the leaf mask (about 93% for the test photographs).
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_rule import binarize_label, LABEL_THRESHOLD  # noqa: E402
from photos import native_size, photos_in_split, padded_size, pack  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="results/leaf")
ap.add_argument("--split", default="test", choices=["train", "val", "test"])
ap.add_argument("--label-threshold", type=int, default=LABEL_THRESHOLD)
args = ap.parse_args()
CLOSE, MIN_OBJ = 10, 2000          # at quarter resolution
data, out = Path(args.data), Path(args.out) / args.split
out.mkdir(parents=True, exist_ok=True)


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def green_mask(rgb):
    f = rgb.astype(np.float32); s = f.sum(2) + 1e-6
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    return ((2 * g - r - b) > 0.05) & (f.max(2) > 90)


def leaf_from_green(green_q):
    m = ndi.binary_closing(green_q, structure=disk(CLOSE), border_value=0)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.flatnonzero(sizes >= MIN_OBJ))
    return m


summary = {}
for stem, entries in photos_in_split(data, args.split).items():
    ph, pw = padded_size(entries)
    H, W = native_size(ph, pw)
    rgb = np.zeros((ph, pw, 3), np.uint8); gsum = np.zeros((ph, pw), np.float32); cnt = np.zeros((ph, pw), np.float32)
    for e in entries:
        r, c = e["row"], e["col"]
        rgb[r:r + 512, c:c + 512] = np.asarray(Image.open(data / args.split / "images" / e["filename"]).convert("RGB"))
        red = np.asarray(Image.open(data / args.split / "labels" / e["filename"]).convert("RGB"))[..., 0]
        gsum[r:r + 512, c:c + 512] += binarize_label(red, args.label_threshold)
        cnt[r:r + 512, c:c + 512] += 1
    rgb = rgb[:H, :W]; gt = (gsum / cnt >= 0.5)[:H, :W]
    leaf = np.repeat(np.repeat(leaf_from_green(green_mask(rgb)[::4, ::4]), 4, 0), 4, 1)[:H, :W]
    inside = float((gt & leaf).sum() / max(gt.sum(), 1))
    summary[stem] = dict(H=H, W=W, leaf_fraction=float(leaf.mean()), labeled_px=int(gt.sum()), labeled_inside_leaf=inside)
    np.savez_compressed(out / f"{stem}.npz", leaf=pack(leaf), gt=pack(gt), shape=(H, W), rgb_quarter=rgb[::4, ::4])
    print(f"{stem:28s} leaf {leaf.mean():.3f} of image, labeled injury inside leaf mask {inside:.3f}", flush=True)
tot = sum(v["labeled_px"] for v in summary.values())
overall = sum(v["labeled_px"] * v["labeled_inside_leaf"] for v in summary.values()) / max(tot, 1)
json.dump(dict(labeled_inside_leaf_overall=overall, photos=summary), open(out / "summary.json", "w"), indent=1)
print(f"{args.split}: labeled injury inside the leaf mask overall {overall:.3f}")
