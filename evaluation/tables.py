"""Write the paper's Tables 1 to 3 as CSV files.

    python evaluation/tables.py --data patches_512px --results results

Table 1 (dataset) is counted from the patches and labels. Tables 2 (results by injury level) and 3 (results by
species) are taken from results/metrics.json, so run metrics.py first. Table 4 is written by field_classes.py.
"""
import argparse, csv, json, os, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_rule import binarize_label, LABEL_THRESHOLD  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True)
ap.add_argument("--results", default="results")
ap.add_argument("--label-threshold", type=int, default=LABEL_THRESHOLD)
args = ap.parse_args()
data, R = Path(args.data), Path(args.results)

# Table 1: photographs and patches per species and split
rows = defaultdict(lambda: dict(inj_ph=set(), ctl_ph=set(), inj_patches=0, patches=0))
for e in json.load(open(data / "patch_metadata.json")):
    sp, cond = e["stem"].split(".")[0], e["stem"].split(".")[1]
    r = rows[(e["split"], sp)]
    (r["inj_ph"] if cond == "OzoneInjury" else r["ctl_ph"]).add(e["stem"])
    red = np.asarray(Image.open(data / e["split"] / "labels" / e["filename"]).convert("RGB"))[..., 0]
    r["patches"] += 1
    r["inj_patches"] += int(binarize_label(red, args.label_threshold).any())
with open(R / "table1_dataset.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["split", "species", "injured_photographs", "control_photographs", "patches_with_injury", "patches"])
    for split in ("train", "val", "test"):
        tot = [0, 0, 0, 0]
        for (s, sp), r in sorted(rows.items()):
            if s == split:
                v = [len(r["inj_ph"]), len(r["ctl_ph"]), r["inj_patches"], r["patches"]]
                w.writerow([split, sp] + v); tot = [a + b for a, b in zip(tot, v)]
        w.writerow([split, "all"] + tot)
        print(f"{split}: {tot[2]:,} of {tot[3]:,} patches contain injury")

m = json.load(open(R / "metrics.json"))
# Table 2: results by labeled injury level
with open(R / "table2_severity.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["injury_level", "test_patches", "mean_labeled_pct", "mean_predicted_pct", "empty_predictions_pct",
                "pooled_dice", "pooled_recall"])
    for k, v in m["severity_bins"].items():
        w.writerow([k, v["n"], v["mean_true"], v["mean_pred"], v["zero_pred_rate"], v["micro_dice"], v["micro_recall"]])
# Table 3: results by species
with open(R / "table3_species.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["species", "test_photographs", "injured_patches", "patches", "pooled_dice", "iou", "precision",
                "recall", "mean_labeled_pct", "mean_predicted_pct"])
    for k, v in m["per_species"].items():
        w.writerow([k, v["photos"], v["n_injured"], v["n"], v["micro_dice"], v["micro_iou"], v["micro_precision"],
                    v["micro_recall"], v["true_mean"], v["pred_mean"]])
print(f"wrote {R}/table1_dataset.csv, table2_severity.csv, table3_species.csv")
