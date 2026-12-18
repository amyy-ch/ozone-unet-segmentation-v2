# Ozone injury segmentation with a U-Net

This repository goes with the paper:

> Chen, A., Gaekwad, S., Wu, Y., Hatheway, B., Lombardozzi, D., Wright, E., & Huang, G. *Automated Quantification of
> Ozone-Induced Foliar Injury in Bioindicator Plants from Field Photographs Using Deep Learning.* Manuscript in
> preparation.

**What the model does:** it looks at a photo of a leaf and marks every pixel that has ozone injury. We used four plant
species from the National Ozone Garden Network: snap bean, cutleaf coneflower, common milkweed and potato.

**What is in here:** the notebook that trained the model, the notebook that draws the paper's figures, the scripts that
compute every number in the paper, and the results those scripts produced.

**What is NOT in here (it is on Zenodo):** the image patches and the trained model file, because they are too big for
GitHub. Zenodo link: **https://doi.org/10.5281/zenodo.XXXXXXX** *(put the real DOI here after publishing on Zenodo)*

---

## Main results

Scored on the test set (9 photos, cut into 1,039 patches of 512 × 512 pixels).

| | Our U-Net (the paper's model) | U-Net with a pretrained ResNet-34 encoder | Simple color threshold |
| --- | --- | --- | --- |
| **Dice** (1 = perfect overlap) | **0.780** | 0.765 | 0.072 |
| 95% confidence interval (by photo) | 0.617 to 0.835 | 0.618 to 0.834 | |
| Precision / recall | 0.803 / 0.757 | 0.759 / 0.771 | 0.038 / 0.661 |
| Size of model | 7.8 million parameters | 24.4 million parameters | 2 numbers |

- The predicted injury % per patch matches the labeled injury % closely (R² = 0.95, average error 0.48 percentage points).
- When injury is turned into the network's six field classes (0%, 1 to 6%, 7 to 25%, ...), the model picks the same
  class as the labels for 81.6% of patches and is never more than one class off for 99.5%. It gets the right class for
  8 of the 9 whole test photos.

---

## Folders

```
notebooks/     Colab notebooks: one trains the model, one draws the figures
evaluation/    Python scripts that compute the numbers in the paper
results/       What those scripts produced (JSON and CSV files)
figures/       The paper's figures (600 dpi TIFF, PDF and PNG)
archive/       The first draft's code and results, kept only for reference
```

**Notebooks**

- `Ozone_UNet_training_clean_labels.ipynb`: trains both models in Google Colab
- `Ozone_paper_figures.ipynb`: makes all figures at 600 dpi

**Scripts in `evaluation/`** (in the order you run them)

| Script | What it does |
| --- | --- |
| `evaluate.py` | Runs the model on every test patch and saves the predictions |
| `baseline.py` | Runs the simple color-threshold method for comparison |
| `metrics.py` | Computes Dice, IoU, precision, recall and confidence intervals |
| `tables.py` | Writes paper Tables 1, 2 and 3 as CSV files |
| `stitch_eval.py` | Puts the patches back into whole photos and scores those |
| `leaf_mask.py` | Finds the leaf in each photo using color only |
| `baseline_leaf.py` | Runs the color-threshold method on the leaf only |
| `field_classes.py` | Turns injury into the six field classes (paper Table 4) |
| `detection.py` | How often injury is found at all, smallest injury it finds, results by camera |
| `score_saved_predictions.py` | Scores the pretrained ResNet-34 model from its saved predictions |
| `leakage_check.py` | Checks that the same leaf is not in two different splits |

Helper files (you don't run these directly): `unet.py` (the model), `label_rule.py` (how labels are read),
`photos.py` (stitching helpers).

---

## How labels are read

Injury was painted in red on the label images. The labels are saved as JPEG, and JPEG adds faint red smudges around
each mark. So a pixel counts as injury only if its **red value is 128 or higher**. This keeps the painted marks and
ignores the smudges. All scripts use this rule. (The first draft used "red above 0", which made the injured area about
25% too big.)

---

## How to rerun everything

**Step 1. Install Python packages** (Python 3.10 or newer)

```bash
pip install -r requirements.txt
```

**Step 2. Download from Zenodo** and put both in this folder:

- `patches_512px.zip` (the images and labels)
- `unet_clean_labels.pth` (the trained model)

Then unzip the patches:

```bash
unzip patches_512px.zip -d patches_512px
```

**Step 3. Run the scripts** in this order. Each one saves its output into `results/`.

```bash
python evaluation/evaluate.py      --data patches_512px --checkpoint unet_clean_labels.pth --out results   # ~15 min
python evaluation/baseline.py      --data patches_512px --out results/baseline.json                        # ~3 min
python evaluation/metrics.py       --counts results/test_counts.json --baseline results/baseline.json --out results
python evaluation/tables.py        --data patches_512px --results results
python evaluation/stitch_eval.py   --data patches_512px --checkpoint unet_clean_labels.pth --out results/stitched  # ~12 min
python evaluation/leaf_mask.py     --data patches_512px --out results/leaf --split test
python evaluation/leaf_mask.py     --data patches_512px --out results/leaf --split val
python evaluation/baseline_leaf.py --data patches_512px --leaf results/leaf --stitched results/stitched
python evaluation/field_classes.py --results results --leaf results/leaf --stitched results/stitched
python evaluation/detection.py     --data patches_512px --results results --stitched results/stitched
python evaluation/leakage_check.py --data patches_512px --out results/leakage
```

Times are for a normal laptop with no GPU. Steps without a time take a minute or two.

To score the pretrained ResNet-34 model, point the script at the `test_pred_masks.npz` file the training notebook saved:

```bash
python evaluation/score_saved_predictions.py --data patches_512px --pred <folder>/unet_resnet34/test_pred_masks.npz
```

---

## Using the trained model yourself

```python
import sys; sys.path.insert(0, "evaluation")
from unet import load_model

model = load_model("unet_clean_labels.pth", "cpu")
```

Give it an RGB patch with values from 0 to 1 (pixel ÷ 255). Apply a sigmoid to the output. Pixels above 0.5 are injury.

---

## Training details

The training notebook runs in Google Colab on any GPU and saves its progress after every epoch, so if Colab
disconnects you can just run it again and it continues.

- **Loss:** binary cross-entropy + Dice loss
- **Optimizer:** Adam, learning rate 0.0001, halved when validation loss stops improving for 5 epochs
- **Batch size:** 8, **seed:** 42
- **Stopping:** up to 100 epochs, stops early after 15 epochs with no improvement
- **Our run:** NVIDIA T4 GPU. The U-Net stopped at epoch 84 (best was epoch 69) after 9.4 hours. The ResNet-34 model
  stopped at epoch 57 (best was epoch 42) after 3.9 hours.

Exact software versions are in `results/training/versions.json`, and the loss for every epoch is in
`results/training/`.

---

## Figures

The figures notebook runs in Colab (no GPU needed). It saves each figure as a 600 dpi TIFF (for the journal), a PDF and
a PNG. All three versions of every figure are in `figures/`.

| File | What it shows |
| --- | --- |
| `figure1_dataset` | How many patches are in each split, the augmentations, and how data is loaded |
| `figure2_training` | Training and validation loss, and validation Dice, for every epoch |
| `figure3_predictions` | Two test patches: labels in red, model predictions in blue |
| `figure_species_labels` | One labeled photo for each species |

---

## License and citation

The code uses the MIT License (see `LICENSE`). The data and model on Zenodo use CC BY 4.0. If you use this, please cite
the paper and this repository (see `CITATION.cff`).
