"""Test-set metrics from evaluate.py output (all numbers in the paper's Results, Tables 2 and 3).

    python evaluation/metrics.py --counts results/test_counts.json --baseline results/baseline.json --out results

Pooled (micro) Dice, IoU, precision and recall; per-patch (macro) Dice over injured patches; labeled versus predicted
damage percentages (R2, MAE, RMSE); results by species, photograph and severity bin; and bootstrap 95% confidence
intervals over patches and over whole photographs (2,000 resamples, seed 42).
"""
import argparse, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--counts", required=True, help="test_counts.json from evaluate.py")
ap.add_argument("--baseline", help="baseline.json from baseline.py (optional)")
ap.add_argument("--out", default="results")
args = ap.parse_args()
R = Path(args.out)
R.mkdir(parents=True, exist_ok=True)
d = json.load(open(args.counts))
recs = d['records']
N = 512 * 512
P = np.array([r['P'] for r in recs], float)
G = np.array([r['G'] for r in recs], float)
I = np.array([r['I'] for r in recs], float)
sp = np.array([r['species'] for r in recs])
ph = np.array([r['photo'] for r in recs])
tp, pp = G / N * 100, P / N * 100
rng = np.random.default_rng(42)
out = {}


def desc(v):
    q1, q3 = np.percentile(v, [25, 75])
    return dict(n=int(len(v)), mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else 0.0, median=np.median(v),
                q1=q1, q3=q3, iqr=q3 - q1, min=v.min(), max=v.max())


def seg(Pv, Gv, Iv):
    sP, sG, sI = Pv.sum(), Gv.sum(), Iv.sum()
    inj = Gv > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        dice_p = 2 * Iv / (Pv + Gv)
        iou_p = Iv / (Pv + Gv - Iv)
    return dict(
        micro_dice=2 * sI / (sP + sG) if sP + sG else np.nan,
        micro_iou=sI / (sP + sG - sI) if sP + sG - sI else np.nan,
        micro_precision=sI / sP if sP else np.nan,
        micro_recall=sI / sG if sG else np.nan,
        macro_dice_injured=np.nanmean(dice_p[inj]) if inj.any() else np.nan,
        macro_iou_injured=np.nanmean(iou_p[inj]) if inj.any() else np.nan,
        n=int(len(Pv)), n_injured=int(inj.sum()))


def agree(t, p):
    ss_res = ((t - p) ** 2).sum(); ss_tot = ((t - t.mean()) ** 2).sum()
    return dict(r2=1 - ss_res / ss_tot, pearson_r=np.corrcoef(t, p)[0, 1], mae=np.abs(t - p).mean(),
                rmse=np.sqrt(((t - p) ** 2).mean()), mean_bias=(p - t).mean())


def boot(fn, groups=None, B=2000):
    vals = []
    idx_all = np.arange(len(P))
    if groups is None:
        for _ in range(B):
            s = rng.integers(0, len(P), len(P)); vals.append(fn(s))
    else:
        ug = np.unique(groups); members = {g: idx_all[groups == g] for g in ug}
        for _ in range(B):
            pick = rng.choice(ug, len(ug), replace=True)
            s = np.concatenate([members[g] for g in pick]); vals.append(fn(s))
    return np.nanpercentile(vals, [2.5, 97.5])


out['notebook'] = dict(test_dice=d['notebook_test_dice'], test_loss=d['notebook_test_loss'])
smooth_dice = (2 * I + 1) / (P + G + 1)
out['notebook_style_per_patch_mean_all'] = smooth_dice.mean()
out['notebook_style_mean_injured_only'] = smooth_dice[G > 0].mean()
out['notebook_style_mean_empty_only'] = smooth_dice[G == 0].mean()

out['true_pct_all'] = desc(tp)
out['true_pct_injured'] = desc(tp[G > 0])
out['pred_pct_all'] = desc(pp)
out['empty_patches'] = dict(n=int((G == 0).sum()), predicted_nonzero=int(((G == 0) & (P > 0)).sum()),
                            mean_pred_pct=pp[G == 0].mean(), max_pred_pct=pp[G == 0].max())
out['agreement_all'] = agree(tp, pp)
out['agreement_injured'] = agree(tp[G > 0], pp[G > 0])
out['segmentation_all'] = seg(P, G, I)
mi = lambda s: 2 * I[s].sum() / (P[s].sum() + G[s].sum())
out['ci_micro_dice_patch_bootstrap'] = boot(mi)
out['ci_micro_dice_photo_bootstrap'] = boot(mi, ph)
inj_idx = np.where(G > 0)[0]
with np.errstate(divide='ignore', invalid='ignore'):   # empty patches are never sampled here
    dice_patch = 2 * I / (P + G)
out['ci_macro_dice_injured_patch_bootstrap'] = np.percentile(
    [np.mean(dice_patch[rng.choice(inj_idx, len(inj_idx))]) for _ in range(2000)], [2.5, 97.5])

out['per_species'] = {s: dict(seg(P[sp == s], G[sp == s], I[sp == s]), photos=int(len(np.unique(ph[sp == s]))),
                              true_mean=tp[sp == s].mean(), pred_mean=pp[sp == s].mean())
                      for s in np.unique(sp)}
out['per_photo'] = {g: dict(n=int((ph == g).sum()), true_pct=tp[ph == g].mean(), pred_pct=pp[ph == g].mean(),
                            micro_dice=seg(P[ph == g], G[ph == g], I[ph == g])['micro_dice'])
                    for g in np.unique(ph)}

bins = [('no injury (0%)', G == 0), ('trace (0 to 1%)', (G > 0) & (tp < 1)), ('light (1 to 6%)', (tp >= 1) & (tp < 6)),
        ('moderate (6 to 25%)', (tp >= 6) & (tp < 25)), ('heavy (25% or more)', tp >= 25)]
out['severity_bins'] = {}
for name, m in bins:
    s = seg(P[m], G[m], I[m])
    out['severity_bins'][name] = dict(n=int(m.sum()), mean_true=tp[m].mean() if m.any() else np.nan,
                                      mean_pred=pp[m].mean() if m.any() else np.nan,
                                      zero_pred_rate=(P[m] == 0).mean() * 100 if m.any() else np.nan,
                                      micro_dice=s['micro_dice'], micro_recall=s['micro_recall'],
                                      macro_dice=s['macro_dice_injured'])

if args.baseline:
    b = json.load(open(args.baseline))
    bP, bI = np.array(b['P'], float), np.array(b['I'], float)
    out['baseline'] = dict(params=b['params'], val_micro_dice=b['val_micro_dice'], **seg(bP, G, bI),
                           agreement_all=agree(tp, bP / N * 100))
    bmi = lambda s: 2 * bI[s].sum() / (bP[s].sum() + G[s].sum())
    out['baseline']['ci_micro_dice_photo_bootstrap'] = boot(bmi, ph)


def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, np.integer): return int(o)
    return o


json.dump(clean(out), open(R / 'metrics.json', 'w'), indent=1)
print(json.dumps(clean(out), indent=1))
