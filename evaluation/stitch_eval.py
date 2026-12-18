"""Score the U-Net on whole test photographs, counting every image pixel once.

Neighboring tiles overlap by 25%, so summing pixels over patches counts overlap bands twice and corners four times.
This script runs the model on every test patch, puts the tiles back together, averages the predicted probabilities and
the labels of overlapping tiles, thresholds both at 0.5, crops the zero padding, and scores each photograph.

    python evaluation/stitch_eval.py --data patches_512px --checkpoint unet_clean_labels.pth --out results/stitched

Writes one <photo>.npz per test photograph (bit-packed prediction and label) and stitched.json (pixel counts and CPU
time per photograph). Takes about 10 minutes on a laptop CPU.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet import load_model, binarize_label, LABEL_THRESHOLD  # noqa: E402
from photos import native_size, photos_in_split, padded_size, pack  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="folder with patch_metadata.json and test/images, test/labels")
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", default="results/stitched")
ap.add_argument("--label-threshold", type=int, default=LABEL_THRESHOLD)
args = ap.parse_args()

data, out = Path(args.data), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(args.checkpoint, device)
results, t_all = {}, time.time()
for stem, entries in photos_in_split(data, "test").items():
    ph, pw = padded_size(entries)
    H, W = native_size(ph, pw)
    psum = np.zeros((ph, pw), np.float32); gsum = np.zeros((ph, pw), np.float32); cnt = np.zeros((ph, pw), np.float32)
    t0 = time.time()
    for e in entries:
        img = np.asarray(Image.open(data / "test/images" / e["filename"]).convert("RGB"), np.float32) / 255.0
        red = np.asarray(Image.open(data / "test/labels" / e["filename"]).convert("RGB"))[..., 0]
        with torch.no_grad():
            p = torch.sigmoid(model(torch.from_numpy(img).permute(2, 0, 1)[None].to(device)))[0, 0].cpu().numpy()
        r, c = e["row"], e["col"]
        psum[r:r + 512, c:c + 512] += p
        gsum[r:r + 512, c:c + 512] += binarize_label(red, args.label_threshold)
        cnt[r:r + 512, c:c + 512] += 1
    seconds = time.time() - t0
    pred = (psum / cnt >= 0.5)[:H, :W]; gt = (gsum / cnt >= 0.5)[:H, :W]
    I, P, G = int((pred & gt).sum()), int(pred.sum()), int(gt.sum())
    results[stem] = dict(H=H, W=W, patches=len(entries), I=I, P=P, G=G, species=stem.split(".")[0],
                         cond=stem.split(".")[1], seconds=seconds)
    np.savez_compressed(out / f"{stem}.npz", pred=pack(pred), gt=pack(gt), shape=(H, W))
    print(f"{stem:28s} {W} x {H}  predicted {P:>9,} px  labeled {G:>9,} px  {seconds:.0f} s", flush=True)

I = sum(v["I"] for v in results.values()); P = sum(v["P"] for v in results.values()); G = sum(v["G"] for v in results.values())
rng = np.random.default_rng(42); arr = np.array([[v["I"], v["P"], v["G"]] for v in results.values()], float); boots = []
for _ in range(2000):
    a = arr[rng.integers(0, len(arr), len(arr))].sum(0)
    if a[1] + a[2] > 0:
        boots.append(2 * a[0] / (a[1] + a[2]))
summary = dict(dice=2 * I / (P + G), iou=I / (P + G - I), precision=I / P, recall=I / G,
               dice_ci_photo_bootstrap=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
               mean_seconds_per_photo=float(np.mean([v["seconds"] for v in results.values()])), device=device)
json.dump(dict(label_threshold=args.label_threshold, summary=summary, photos=results), open(out / "stitched.json", "w"), indent=1)
print(f"stitched photos: Dice {summary['dice']:.3f} (95% CI {summary['dice_ci_photo_bootstrap'][0]:.3f} to "
      f"{summary['dice_ci_photo_bootstrap'][1]:.3f}), IoU {summary['iou']:.3f}, precision {summary['precision']:.3f}, "
      f"recall {summary['recall']:.3f}")
