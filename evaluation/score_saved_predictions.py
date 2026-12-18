"""Score test predictions saved by the retraining notebook (test_pred_masks.npz) against the labels.

This is how the paper scores the U-Net with the pretrained ResNet-34 encoder, without needing that model's code:

    python evaluation/score_saved_predictions.py --data patches_512px --pred retrain/unet_resnet34/test_pred_masks.npz

Reports pooled Dice (with patch and photograph bootstrap 95% CIs, 2,000 resamples, seed 42), IoU, precision, recall,
mean predicted damage, and per-species pooled Dice. Writes <pred folder>/scores.json.
"""
import argparse, json, os, re, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_rule import binarize_label, LABEL_THRESHOLD  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True)
ap.add_argument("--pred", required=True, help="test_pred_masks.npz from the retraining notebook")
ap.add_argument("--label-threshold", type=int, default=LABEL_THRESHOLD)
args = ap.parse_args()

z = np.load(args.pred, allow_pickle=True)
names = [str(n) for n in z["names"]]
pred = np.unpackbits(z["packed"], axis=-1)[..., :512].astype(bool)
I, P, G, photo, species = [], [], [], [], []
for n, pm in zip(names, pred):
    g = binarize_label(np.asarray(Image.open(Path(args.data) / "test/labels" / n).convert("RGB"))[..., 0], args.label_threshold)
    I.append((pm & g).sum()); P.append(pm.sum()); G.append(g.sum())
    photo.append(re.sub(r"_p\d+_r\d+_c\d+\.jpg$", "", n)); species.append(n.split(".")[0])
I, P, G = (np.array(a, float) for a in (I, P, G)); photo, species = np.array(photo), np.array(species)


def pooled(idx):
    return 2 * I[idx].sum() / (P[idx].sum() + G[idx].sum())


rng = np.random.default_rng(42)
all_idx = np.arange(len(I))
patch_ci = np.percentile([pooled(rng.integers(0, len(I), len(I))) for _ in range(2000)], [2.5, 97.5])
groups = {u: np.flatnonzero(photo == u) for u in np.unique(photo)}
keys = list(groups)
photo_ci = np.percentile([pooled(np.concatenate([groups[keys[k]] for k in rng.integers(0, len(keys), len(keys))]))
                          for _ in range(2000)], [2.5, 97.5])
out = dict(pooled_dice=float(pooled(all_idx)), ci_patch=patch_ci.tolist(), ci_photo=photo_ci.tolist(),
           iou=float(I.sum() / (P.sum() + G.sum() - I.sum())), precision=float(I.sum() / P.sum()), recall=float(I.sum() / G.sum()),
           mean_labeled_pct=float((G / 512 ** 2).mean() * 100), mean_predicted_pct=float((P / 512 ** 2).mean() * 100),
           per_species={str(s): float(pooled(np.flatnonzero(species == s))) for s in np.unique(species)})
json.dump(out, open(Path(args.pred).parent / "scores.json", "w"), indent=1)
print(f"pooled Dice {out['pooled_dice']:.3f} (95% CI {patch_ci[0]:.3f} to {patch_ci[1]:.3f} by patch, {photo_ci[0]:.3f} to "
      f"{photo_ci[1]:.3f} by photograph), IoU {out['iou']:.3f}, precision {out['precision']:.3f}, recall {out['recall']:.3f}, "
      f"mean labeled / predicted {out['mean_labeled_pct']:.2f} / {out['mean_predicted_pct']:.2f}%")
print("per species:", {k: round(v, 3) for k, v in out["per_species"].items()})
