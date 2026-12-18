"""Leakage check: does the same leaf appear in more than one split?

    python evaluation/leakage_check.py --data patches_512px --out results/leakage

Rebuilds a quarter-resolution copy of every source photograph from its patches, then compares each photograph with
every photograph of the same species in the other splits using ORB keypoints and RANSAC. Writes the thumbnails and
pairs.json (pairs sorted by matched keypoints). In the paper no cross-split pair exceeded 11 matched keypoints,
while a cropped, rotated and rescaled copy of each test photograph matched itself at 305 to 1,317.
"""
import argparse, re, json, itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="folder that contains train/, val/ and test/")
ap.add_argument("--out", default="results/leakage")
args = ap.parse_args()
root, out = Path(args.data), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
SCALE = 4  # thumbnails at 1/4 resolution

groups = defaultdict(list)
for s in ('train', 'val', 'test'):
    for p in (root / s / 'images').glob('*.jpg'):
        m = re.match(r'(.+)_p\d+_r(\d+)_c(\d+)\.jpg', p.name)
        groups[(s, m[1])].append((p, int(m[2]), int(m[3])))

thumbs = {}
for (s, photo), tiles in groups.items():
    H = max(r for _, r, _ in tiles) + 512; Wd = max(c for _, _, c in tiles) + 512
    canvas = np.zeros((H // SCALE, Wd // SCALE, 3), np.uint8)
    for p, r, c in tiles:
        im = np.array(Image.open(p).convert('RGB').resize((512 // SCALE, 512 // SCALE), Image.BILINEAR))
        canvas[r // SCALE:r // SCALE + 128, c // SCALE:c // SCALE + 128] = im
    thumbs[(s, photo)] = canvas
    Image.fromarray(canvas).save(out / f'{s}__{photo}.jpg', quality=85)

orb = cv2.ORB_create(nfeatures=3000)
feats = {}
for k, im in thumbs.items():
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    kp, des = orb.detectAndCompute(g, None)
    hist = cv2.calcHist([cv2.cvtColor(im, cv2.COLOR_RGB2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    feats[k] = (kp, des, hist)

bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def inliers(a, b):
    kpa, da, _ = feats[a]; kpb, db, _ = feats[b]
    if da is None or db is None or len(da) < 10 or len(db) < 10:
        return 0
    good = []
    for pair in bf.knnMatch(da, db, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 8:
        return len(good) // 4
    src = np.float32([kpa[m.queryIdx].pt for m in good]); dst = np.float32([kpb[m.trainIdx].pt for m in good])
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
    return int(mask.sum()) if mask is not None else 0


species = lambda k: k[1].split('.')[0]
rows = []
keys = list(thumbs)
for a, b in itertools.combinations(keys, 2):
    if a[0] == b[0] or species(a) != species(b):
        continue  # only cross-split pairs of the same species
    hs = cv2.compareHist(feats[a][2], feats[b][2], cv2.HISTCMP_CORREL)
    rows.append(dict(a=f'{a[0]}:{a[1]}', b=f'{b[0]}:{b[1]}', inliers=inliers(a, b), hist=round(float(hs), 3)))
rows.sort(key=lambda r: -r['inliers'])
json.dump(rows, open(out / 'pairs.json', 'w'), indent=1)
print('cross-split same-species pairs:', len(rows))
for r in rows[:25]:
    print(r)
