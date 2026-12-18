"""Run the trained U-Net on the test split and save per-patch pixel counts and masks.

Reproduces the training notebook's test loop exactly: patches in sorted file order, pixels scaled by 1/255, a 0.5
probability threshold, and labels binarized as red >= 128 (--label-threshold 0 gives the first draft's red > 0).

    python evaluation/evaluate.py --data patches_512px --checkpoint unet_clean_labels.pth --out results

Writes results/test_counts.json (per-patch counts P, G, I, plus the training-time Dice and loss) and
results/masks.npz (bit-packed predicted and labeled masks, used by leaf_classes.py).
Takes about 15 minutes on a laptop CPU and 1 to 2 minutes on a GPU.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet import load_model, PATCH_NAME, binarize_label, LABEL_THRESHOLD  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="folder that contains test/images and test/labels")
ap.add_argument("--checkpoint", required=True, help="trained weights, e.g. unet_clean_labels.pth")
ap.add_argument("--label-threshold", type=int, default=LABEL_THRESHOLD, help="red value counted as injury (128, or 0 for red > 0)")
ap.add_argument("--out", default="results", help="output folder")
ap.add_argument("--split", default="test")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="only the first N patches (for a quick test)")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(args.checkpoint, device)
data, out = Path(args.data), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
paths = sorted((data / args.split / "images").glob("*.jpg"))
if args.limit:
    paths = paths[:args.limit]
if not paths:
    sys.exit(f"no .jpg patches found in {data / args.split / 'images'}")

n = len(paths)
pred_bits = np.zeros((n, 512 * 512 // 8), np.uint8)
gt_bits = np.zeros((n, 512 * 512 // 8), np.uint8)
records, batch_dice, batch_loss = [], [], []
bce = nn.BCEWithLogitsLoss()
t0 = time.time()
with torch.no_grad():
    for b0 in range(0, n, args.batch):
        chunk = paths[b0:b0 + args.batch]
        xs, ys = [], []
        for p in chunk:
            img = np.array(Image.open(p).convert("RGB"))
            lab = np.array(Image.open(data / args.split / "labels" / p.name).convert("RGB"))
            xs.append(torch.from_numpy(img).permute(2, 0, 1).float() / 255.0)
            ys.append(torch.from_numpy(binarize_label(lab[:, :, 0], args.label_threshold).astype(np.float32)))
        x, y = torch.stack(xs).to(device), torch.stack(ys).to(device)
        logits = model(x)
        probs = torch.sigmoid(logits).squeeze(1)
        # training-time metrics, computed exactly as in the notebook (smoothing constant 1, averaged per batch)
        soft = (2 * (probs * y).sum((1, 2)) + 1) / (probs.sum((1, 2)) + y.sum((1, 2)) + 1)
        batch_loss.append((0.5 * bce(logits.squeeze(1), y) + 0.5 * (1 - soft.mean())).item())
        binary = probs > 0.5
        yb = y > 0.5
        hard = (2 * (binary & yb).sum((1, 2)) + 1) / (binary.sum((1, 2)) + yb.sum((1, 2)) + 1)
        batch_dice.append(hard.float().mean().item())
        bn, yn = binary.cpu().numpy(), yb.cpu().numpy()
        for k, p in enumerate(chunk):
            i = b0 + k
            pred_bits[i] = np.packbits(bn[k].ravel())
            gt_bits[i] = np.packbits(yn[k].ravel())
            m = PATCH_NAME.match(p.name)
            records.append(dict(name=p.name, photo=m["photo"], species=m["species"], cond=m["cond"],
                                row=int(m["r"]), col=int(m["c"]), P=int(bn[k].sum()), G=int(yn[k].sum()),
                                I=int((bn[k] & yn[k]).sum()), prob_mean=float(probs[k].mean())))
        if (b0 // args.batch) % 20 == 0:
            print(f"{b0 + len(chunk):,} / {n:,} patches, {time.time() - t0:.0f} s", flush=True)

np.savez_compressed(out / "masks.npz", pred=pred_bits, gt=gt_bits)
summary = dict(checkpoint=os.path.basename(args.checkpoint), label_threshold=args.label_threshold, records=records,
               notebook_test_dice=float(np.mean(batch_dice)), notebook_test_loss=float(np.mean(batch_loss)),
               seconds=time.time() - t0)
json.dump(summary, open(out / "test_counts.json", "w"))
print(f"training-time test Dice {summary['notebook_test_dice']:.4f}, loss {summary['notebook_test_loss']:.4f}")
print(f"wrote {out / 'test_counts.json'} and {out / 'masks.npz'}")
