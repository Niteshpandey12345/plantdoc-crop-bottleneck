"""Recompute headline test-set numbers from the shipped fold predictions (no GPU, no images needed).

    python scripts/verify_results.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
splits = pd.read_csv(ROOT / "data" / "plantdoc_splits.csv")
classes = sorted(splits.label.unique())
crops = sorted(splits.crop.unique())
test = splits[splits.split == "test"].reset_index(drop=True)
y = test.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
crop_of = np.array([crops.index(splits.loc[splits.label == c, "crop"].iloc[0]) for c in classes])
summary = json.load(open(ROOT / "results" / "summary.json"))


def fold_mean(run, backbone, key):
    files = sorted((ROOT / "results" / "predictions" / run / backbone).glob("fold*.npz"))
    return np.mean([np.load(f)[key] for f in files], axis=0)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def report(name, prob):
    pred = prob.argmax(1); k = int((pred == y).sum()); lo, hi = wilson(k, len(y))
    err = pred != y; same = err & (crop_of[pred] == crop_of[y])
    print(f"{name:<22} acc {k / len(y):6.1%}  [{lo:.1%}, {hi:.1%}]   crop right {np.mean(crop_of[pred] == crop_of[y]):6.1%}"
          f"   errors within crop {same.sum() / max(err.sum(), 1):6.1%}")


beta = summary.get("beta", {})
probs = {}
for bb in ["ConvNeXt-S", "EffNetV2-S", "FRCNN-R50-FPN"]:
    p, q = fold_mean("full", bb, "test_cls"), fold_mean("full", bb, "test_crop")
    b = float(beta.get(bb, 0.0)) if isinstance(beta, dict) else 0.0
    p = p * q[:, crop_of] ** b; probs[bb] = p / p.sum(1, keepdims=True)
    report(bb, probs[bb])
for bb in ["ResNet-50", "ViT-B/16"]:
    d = ROOT / "results" / "predictions" / "baseline" / bb
    if d.exists(): report(bb, fold_mean("baseline", bb, "test_cls"))
w = summary.get("gwo_weights")
if w:
    w = list(w.values()) if isinstance(w, dict) else w
    ens = sum(wi * probs[bb] for wi, bb in zip(w, ["ConvNeXt-S", "EffNetV2-S", "FRCNN-R50-FPN"]))
    report("GWO ensemble (final)", ens)
