"""Color-threshold baseline from the paper: a pixel is injury when it is not green and is dark.

    python evaluation/baseline.py --data patches_512px --out results/baseline.json

Both thresholds (green chromaticity and brightness) are tuned on the validation split to maximize pooled Dice, on
every 4th pixel for speed, and then applied once at full resolution to the test split. The paper's tuned values are
green chromaticity below 0.41 and brightness below 0.70 (the same with either label threshold).
"""
import argparse, json, itertools, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_rule import binarize_label, LABEL_THRESHOLD  # noqa: E402
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="folder that contains val/ and test/ with images and labels")
ap.add_argument("--out", default="results/baseline.json")
ap.add_argument("--label-threshold", type=int, default=LABEL_THRESHOLD)
args = ap.parse_args()
root, outp = Path(args.data), Path(args.out)
outp.parent.mkdir(parents=True, exist_ok=True)


def load(split, stride):
    xs, ys = [], []
    for p in sorted((root / split / 'images').glob('*.jpg')):
        img = np.array(Image.open(p).convert('RGB'))[::stride, ::stride].astype(np.float32)
        lab = np.array(Image.open(root / split / 'labels' / p.name).convert('RGB'))[::stride, ::stride]
        xs.append(img); ys.append(binarize_label(lab[:, :, 0], args.label_threshold))
    return xs, ys


def feats(img):
    s = img.sum(axis=2) + 1e-6
    g = img[:, :, 1] / s                     # green chromaticity
    v = img.max(axis=2) / 255.0              # HSV value (brightness)
    return g, v


def predict(img, tg, tv):
    g, v = feats(img)
    return (g < tg) & (v < tv)


TG = np.round(np.arange(0.28, 0.60, 0.01), 3)
TV = np.round(np.arange(0.30, 1.01, 0.05), 3)
vx, vy = load('val', 4)
vf = [feats(x) for x in vx]
best = None
for tg, tv in itertools.product(TG, TV):
    sP = sG = sI = 0
    for (g, v), y in zip(vf, vy):
        pm = (g < tg) & (v < tv)
        sP += pm.sum(); sG += y.sum(); sI += (pm & y).sum()
    dice = 2 * sI / (sP + sG)
    if best is None or dice > best[0]:
        best = (dice, tg, tv)
print(f'best on validation: Dice {best[0]:.4f} at green chromaticity < {best[1]:.2f}, brightness < {best[2]:.2f}')
_, tg, tv = best

P, I, G = [], [], []
for p in sorted((root / 'test' / 'images').glob('*.jpg')):
    img = np.array(Image.open(p).convert('RGB')).astype(np.float32)
    y = binarize_label(np.array(Image.open(root / 'test' / 'labels' / p.name).convert('RGB'))[:, :, 0], args.label_threshold)
    pm = predict(img, tg, tv)
    P.append(int(pm.sum())); I.append(int((pm & y).sum())); G.append(int(y.sum()))
json.dump(dict(params=dict(green_chromaticity_below=float(tg), brightness_below=float(tv)), val_micro_dice=float(best[0]),
               P=P, I=I), open(outp, 'w'))
print(f'test pooled Dice {2 * sum(I) / (sum(P) + sum(G)):.4f}, wrote {outp}')
