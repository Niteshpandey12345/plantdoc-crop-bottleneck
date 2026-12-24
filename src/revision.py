"""Extended experiments: statistics, baselines, robustness, external validation, explainability (run with `python src/main.py rev-...`, see docs/RUNNING.md).

rev-stats      calibration with CIs, nested GWO, Holm-adjusted McNemar, per-class CIs, OOF error split,
               perceptual-hash near-duplicate audit + sensitivity analysis                      (CPU, ~2 min)
rev-baselines  ResNet-50 and ViT-B/16 trained with the identical protocol (5-fold CV, same recipe)  (GPU, ~2 h)
rev-robust     corruption benchmark WITH the same 3-view TTA as Table 4, blur/contrast analysis,
               corruption-aware fine-tuning of the primary backbone (motion blur held out)       (GPU, ~1.5 h)
rev-external   zero-shot on PlantVillage and Plant Pathology 2021 + full protocol re-run on PP2021 (GPU, ~1.5 h)
rev-xai        Grad-CAM faithfulness (deletion/insertion vs random), CAM concentration,
               within-crop separability of OOF embeddings                                      (GPU, ~20 min)
rev-seeds      optional: primary backbone re-trained with 2 more random seeds                   (GPU, ~3.5 h)
rev-report     collects every number into outputs/revision/numbers.json and prints a summary
Every stage is resumable: finished folds / conditions are skipped when you run the command again.
"""
import copy
import hashlib
import io
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from scipy.fft import dctn
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score, confusion_matrix, f1_score,
                             log_loss, precision_recall_fscore_support, roc_auc_score, top_k_accuracy_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data import IMG_EXT, corrupt, list_images, make_tfms, norm_name, preprocess_array, read_bgr, write_jpg
from engine import autocast, complexity, load_cv, load_fold_model, make_scaler, run_cv, seed_everything, soft_ce, class_target_matrix
from stats import apply_temperature, full_metrics, gwo, hier_combine, mcnemar, normalize, weighted, wilson

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ===================================================================================== helpers
def rev_dir(cfg):
    d = cfg.out_dir / "revision"
    for s in ("tables", "figures"):
        (d / s).mkdir(parents=True, exist_ok=True)
    return d


def put(cfg, key, value):
    f = rev_dir(cfg) / "numbers.json"
    num = json.loads(f.read_text()) if f.exists() else {}
    num[key] = value
    f.write_text(json.dumps(num, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def ece(y, p, n_bins=15, adaptive=False):
    conf, cor = p.max(1), (p.argmax(1) == y).astype(float)
    edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1)) if adaptive else np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = ((conf > lo) | ((conf >= lo) & (i == 0))) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(cor[m].mean() - conf[m].mean())
    return e


def brier(y, p):
    return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())


def nll(y, p):
    return float(log_loss(y, np.clip(p, 1e-8, 1), labels=list(range(p.shape[1]))))


def boot(y, p, fn, n=2000, seed=42):
    r = np.random.default_rng(seed)
    return list(np.percentile([fn(y[i], p[i]) for i in (r.integers(0, len(y), len(y)) for _ in range(n))], [2.5, 97.5]))


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def err_split(y, pred, crop_of):
    err = pred != y; same = err & (crop_of[pred] == crop_of[y])
    return dict(n=int(len(y)), errors=int(err.sum()), within=int(same.sum()), within_share=float(same.sum() / max(err.sum(), 1)),
                crop_acc=float((crop_of[pred] == crop_of[y]).mean()))


def micro_auc_ap(y, p):
    Yb = label_binarize(y, classes=list(range(p.shape[1])))
    return float(roc_auc_score(Yb.ravel(), p.ravel())), float(average_precision_score(Yb.ravel(), p.ravel()))


def splits(df):
    dev, test = df[df.src == "train"], df[df.src == "test"]
    return dev, test, dev.y.values, test.y.values


def strat_from_runs(cfg, df, n_cls, crop_of):
    """Rebuild every candidate model from the saved fold predictions (identical to ensemble.py)."""
    from ensemble import load_ensemble, _stack_X
    ens = load_ensemble(cfg)
    S = {}
    for bb in ens["BB"]:
        r = load_cv(cfg, "full", bb, df, n_cls)
        S[bb] = dict(oof=hier_combine(r["oof_cls"], r["oof_crop"], crop_of, ens["BETA"][bb]),
                     test=hier_combine(r["test_cls"], r["test_crop"], crop_of, ens["BETA"][bb]))
    oofs, tests = [S[b]["oof"] for b in ens["BB"]], [S[b]["test"] for b in ens["BB"]]
    S["Ens. equal"] = dict(oof=weighted(oofs, np.ones(len(oofs))), test=weighted(tests, np.ones(len(tests))))
    if ens["stacker"] is not None:
        S["Ens. LR stacking"] = dict(oof=ens["STRAT"]["Ensemble: LR stacking"]["oof"], test=normalize(ens["stacker"].predict_proba(_stack_X(tests))))
    S["Ens. GWO"] = dict(oof=weighted(oofs, ens["gwo_w"]), test=weighted(tests, ens["gwo_w"]))
    S["Ens. GWO + T"] = dict(oof=apply_temperature(S["Ens. GWO"]["oof"], ens["T"]), test=apply_temperature(S["Ens. GWO"]["test"], ens["T"]))
    return ens, S, oofs


# ===================================================================================== 1. statistics + audit
def phash(path):
    with open(path, "rb") as fh:
        b = fh.read()
    g = np.asarray(Image.open(io.BytesIO(b)).convert("L").resize((32, 32), Image.LANCZOS), np.float32)
    d = dctn(g, norm="ortho")[:8, :8].ravel()
    bits = np.concatenate([[d[0] > 0], d[1:] > np.median(d[1:])])
    return hashlib.md5(b).hexdigest(), np.packbits(bits)


def near_duplicate_audit(cfg, df, max_hamming=6):
    from data import find_split_dirs, resolve_data_root
    tr_dir, te_dir = find_split_dirs(resolve_data_root(cfg))
    files = [(str(f), s, norm_name(c.name)) for s, d in (("train", tr_dir), ("test", te_dir)) if d is not None
             for c in sorted(x for x in d.iterdir() if x.is_dir()) for f in list_images(c)]
    with ThreadPoolExecutor(8) as ex:
        hs = list(tqdm(ex.map(lambda t: phash(t[0]), files), total=len(files), desc="perceptual hash"))
    A = pd.DataFrame(files, columns=["path", "src", "label"]); A["md5"] = [h[0] for h in hs]
    H = np.unpackbits(np.stack([h[1] for h in hs]), axis=1)
    ham = np.zeros((len(A), len(A)), np.uint8)
    for i in range(0, len(A), 256):                           # chunked to keep memory small
        ham[i:i + 256] = (H[i:i + 256, None, :] != H[None, :, :]).sum(-1)
    iu = np.triu_indices(len(A), 1); m = ham[iu] <= max_hamming; I, J = iu[0][m], iu[1][m]
    pairs = pd.DataFrame({"path_i": A.path.values[I], "path_j": A.path.values[J], "src_i": A.src.values[I], "src_j": A.src.values[J],
                          "label_i": A.label.values[I], "label_j": A.label.values[J], "hamming": ham[I, J], "exact": A.md5.values[I] == A.md5.values[J]})
    pairs["cross_split"] = pairs.src_i != pairs.src_j
    pairs["label_conflict"] = pairs.label_i.str.lower() != pairs.label_j.str.lower()
    return A, pairs


def rev_stats(cfg, df, classes, crops, crop_of):
    D = rev_dir(cfg); n_cls = len(classes)
    dev, test, y_dev, y_test = splits(df)
    ens, S, oofs = strat_from_runs(cfg, df, n_cls, crop_of)
    fold = dev.fold.values

    # calibration with bootstrap CIs, OOF (n=2,662) and test (n=252)
    cal = []
    for k in [ens["BB"][0], "Ens. equal", "Ens. GWO", "Ens. GWO + T"]:
        for part, yy in (("OOF", y_dev), ("Test", y_test)):
            p = S[k]["oof" if part == "OOF" else "test"]
            cal.append(dict(model=k, data=part, n=len(yy), NLL=nll(yy, p), Brier=brier(yy, p), Brier_CI=boot(yy, p, brier),
                            ECE=ece(yy, p), ECE_CI=boot(yy, p, ece), ECE_adaptive=ece(yy, p, adaptive=True)))
    cal = pd.DataFrame(cal); cal.to_csv(D / "tables/calibration.csv", index=False); put(cfg, "calibration", cal.to_dict(orient="records"))
    print(cal.round(4).to_string())

    # test metrics of every candidate, incl. micro AUC / AP
    tm = {}
    for k, v in S.items():
        auc_, ap_ = micro_auc_ap(y_test, v["test"]); pr = v["test"].argmax(1)
        tm[k] = dict(acc=accuracy_score(y_test, pr), macro_f1=f1_score(y_test, pr, average="macro"), kappa=cohen_kappa_score(y_test, pr),
                     top3=top_k_accuracy_score(y_test, v["test"], k=3, labels=list(range(n_cls))), auc_micro=auc_, ap_micro=ap_,
                     oof_acc=accuracy_score(y_dev, v["oof"].argmax(1)), oof_macro_f1=f1_score(y_dev, v["oof"].argmax(1), average="macro"))
    tm = pd.DataFrame(tm).T; tm.to_csv(D / "tables/test_metrics_all.csv"); put(cfg, "test_metrics", tm.to_dict(orient="index"))

    # nested GWO (weights fitted on 4 folds, applied to the 5th)
    nest = np.zeros_like(S["Ens. GWO"]["oof"]); W = []
    for k in range(cfg.n_folds):
        tr, va = fold != k, fold == k
        pos, _, _ = gwo(lambda w: nll(y_dev[tr], weighted([o[tr] for o in oofs], w)), len(oofs), cfg.gwo_wolves, cfg.gwo_iters, cfg.seed)
        w = pos / pos.sum(); W.append(w); nest[va] = weighted([o[va] for o in oofs], w)
    put(cfg, "nested_gwo", dict(acc=accuracy_score(y_dev, nest.argmax(1)), macro_f1=f1_score(y_dev, nest.argmax(1), average="macro"),
                                nll=nll(y_dev, nest), weights_per_fold=np.round(W, 3).tolist()))

    # McNemar vs the final model, Holm-adjusted
    fin = S["Ens. GWO + T"]["test"].argmax(1); rows = []
    comp = [(k, S[k]["test"].argmax(1)) for k in S if k not in ("Ens. GWO", "Ens. GWO + T")]
    rb = load_cv(cfg, "baseline", cfg.primary, df, n_cls)
    if rb is not None:
        comp.append((f"{cfg.primary} baseline (ablation)", rb["test_cls"].argmax(1)))
    for k, pr in comp:
        n01, n10, p = mcnemar(y_test, fin, pr); rows.append(dict(vs=k, final_right_other_wrong=n01, final_wrong_other_right=n10, p=p))
    mc = pd.DataFrame(rows); mc["p_holm"] = holm(mc.p.values); mc.to_csv(D / "tables/mcnemar_holm.csv", index=False)
    put(cfg, "mcnemar_holm", mc.to_dict(orient="records")); print(mc.round(4).to_string())

    # error decomposition on OOF and test
    for k in [ens["BB"][0], "Ens. GWO + T"]:
        for part, yy in (("oof", y_dev), ("test", y_test)):
            e = err_split(yy, S[k][part].argmax(1), crop_of)
            e["within_share_ci"] = wilson(e["within"], e["errors"]); e["crop_acc_ci"] = wilson(int(round(e["crop_acc"] * e["n"])), e["n"])
            put(cfg, f"err::{k}::{part}", e)

    # per-class precision / recall / F1 with 95% intervals (Supplementary Table S3) + raw confusion counts
    cnt = np.bincount(y_dev, minlength=n_cls); r = np.random.default_rng(42)
    bf = np.array([precision_recall_fscore_support(y_test[i], fin[i], labels=list(range(n_cls)), zero_division=0)[2]
                   for i in (r.integers(0, len(y_test), len(y_test)) for _ in range(cfg.n_boot))])
    Pc, Rc, Fc, Sc = precision_recall_fscore_support(y_test, fin, labels=list(range(n_cls)), zero_division=0)
    Foof = precision_recall_fscore_support(y_dev, S["Ens. GWO + T"]["oof"].argmax(1), labels=list(range(n_cls)), zero_division=0)[2]
    rows = []
    for c in range(n_cls):
        tp, npred = int(((fin == c) & (y_test == c)).sum()), int((fin == c).sum())
        pl, ph = wilson(tp, npred); rl, rh = wilson(tp, int(Sc[c])); fl, fh = np.percentile(bf[:, c], [2.5, 97.5])
        rows.append({"Class": classes[c], "Train n": int(cnt[c]), "Test n": int(Sc[c]), "Precision": Pc[c], "Precision 95% CI": f"[{pl:.2f}, {ph:.2f}]",
                     "Recall": Rc[c], "Recall 95% CI": f"[{rl:.2f}, {rh:.2f}]", "F1": Fc[c], "F1 95% CI": f"[{fl:.2f}, {fh:.2f}]", "OOF F1": Foof[c]})
    pd.DataFrame(rows).sort_values("F1").to_csv(D / "tables/tableS3_per_class_ci.csv", index=False)
    pd.DataFrame(confusion_matrix(y_test, fin, labels=list(range(n_cls))), index=classes, columns=classes).to_csv(D / "tables/confusion_counts_final.csv")

    # near-duplicate audit + sensitivity analysis
    A, pairs = near_duplicate_audit(cfg, df)
    pairs.to_csv(D / "tables/tableS1_duplicate_pairs.csv", index=False)
    key = lambda s: s.str.replace("\\", "/", regex=False).str.lower()
    cs = pairs[pairs.cross_split & ~pairs.exact]
    wd = pairs[(pairs.src_i == "train") & (pairs.src_j == "train") & ~pairs.exact].copy()
    fmap = dict(zip(key(dev.path), dev.fold))
    wd["fold_i"], wd["fold_j"] = key(wd.path_i).map(fmap), key(wd.path_j).map(fmap)
    wdx = wd[wd.fold_i.notna() & wd.fold_j.notna() & (wd.fold_i != wd.fold_j)]
    mt = ~key(test.path).isin(set(key(cs.path_i)) | set(key(cs.path_j))).values
    md = ~key(dev.path).isin(set(key(wdx.path_i)) | set(key(wdx.path_j))).values
    sens = []
    for k in list(ens["BB"]) + ["Ens. GWO + T"]:
        pt, po = S[k]["test"].argmax(1), S[k]["oof"].argmax(1)
        sens.append(dict(model=k, test_all=accuracy_score(y_test, pt), test_without_near_dups=accuracy_score(y_test[mt], pt[mt]),
                         oof_all=accuracy_score(y_dev, po), oof_without_near_dups=accuracy_score(y_dev[md], po[md])))
    pd.DataFrame(sens).to_csv(D / "tables/near_duplicate_sensitivity.csv", index=False)
    audit = dict(files=len(A), exact_cross_split=int((pairs.exact & pairs.cross_split).sum()),
                 near_cross_split=int(len(cs)), near_cross_split_label_conflict=int(cs.label_conflict.sum()),
                 near_within_train=int(len(wd)), near_within_train_across_folds=int(len(wdx)),
                 near_within_train_label_conflict=int(wd.label_conflict.sum()),
                 near_within_test=int(((pairs.src_i == "test") & (pairs.src_j == "test") & ~pairs.exact).sum()),
                 test_kept=int(mt.sum()), dev_kept=int(md.sum()))
    put(cfg, "audit", audit); put(cfg, "near_dup_sensitivity", sens)
    print(json.dumps(audit, indent=1)); print(pd.DataFrame(sens).round(4).to_string())


# ===================================================================================== 2. new baselines
def rev_baselines(cfg, df, classes, crops, crop_of):
    from config import REV_BASELINES
    D = rev_dir(cfg); n_cls = len(classes); dev, test, y_dev, y_test = splits(df)
    for bb, spec in REV_BASELINES.items():
        cfg.backbones[bb] = dict(spec)
        if cfg.smoke:
            cfg.backbones[bb].update(img=96, epochs=1, bs=8)
        print(f"\n==== revision baseline {bb} (variant 'baseline': same recipe, uniform label smoothing, no crop head) ====")
        run_cv(cfg, "baseline", bb, df, classes, crop_of, len(crops))
    ens, S, _ = strat_from_runs(cfg, df, n_cls, crop_of)
    fin, prim = S["Ens. GWO + T"]["test"].argmax(1), S[ens["BB"][0]]["test"].argmax(1)
    rows, comp = {}, {}
    for bb in REV_BASELINES:
        r = load_cv(cfg, "baseline", bb, df, n_cls)
        if r is None:
            continue
        m = full_metrics(y_test, r["test_cls"], n_cls, cfg.n_boot); auc_, ap_ = micro_auc_ap(y_test, r["test_cls"])
        m.update({"CV acc (OOF)": accuracy_score(y_dev, r["oof_cls"].argmax(1)), "CV macro-F1 (OOF)": f1_score(y_dev, r["oof_cls"].argmax(1), average="macro"),
                  "AUC (micro)": auc_, "AP (micro)": ap_,
                  "Fold test acc mean": float(np.mean([accuracy_score(y_test, t.argmax(1)) for t in r["test_cls_folds"]])),
                  "Fold test acc sd": float(np.std([accuracy_score(y_test, t.argmax(1)) for t in r["test_cls_folds"]], ddof=1)),
                  "Held-out acc sd": float(np.std([accuracy_score(y_dev[dev.fold.values == k], r["oof_cls"][dev.fold.values == k].argmax(1)) for k in range(cfg.n_folds)], ddof=1))})
        rows[bb] = m
        for name, ref in ((ens["BB"][0], prim), ("final", fin)):
            n01, n10, p = mcnemar(y_test, ref, r["test_cls"].argmax(1))
            comp[f"{name} vs {bb}"] = dict(ref_right_other_wrong=n01, ref_wrong_other_right=n10, p=p)
    t = pd.DataFrame(rows).T; t.to_csv(D / "tables/baselines.csv"); print(t.round(4).to_string())
    cx = complexity(cfg, n_cls, len(crops)).loc[[b for b in REV_BASELINES if b in cfg.backbones]]
    cx.to_csv(D / "tables/baselines_complexity.csv"); print(cx)
    put(cfg, "baselines", t.to_dict(orient="index")); put(cfg, "baselines_mcnemar", comp); put(cfg, "baselines_complexity", cx.to_dict(orient="index"))
    for bb in REV_BASELINES:
        cfg.backbones.pop(bb, None)


# ===================================================================================== 3. robustness with TTA + blur analysis + FT
class BlurContrastAug:
    """PIL-level augmentation for corruption-aware fine-tuning: Gaussian blur or contrast reduction (motion blur is held out)."""
    def __call__(self, im):
        if random.random() < 0.5:
            a = np.array(im)
            if random.random() < 0.5:
                a = cv2.GaussianBlur(a, (0, 0), random.uniform(0.5, 4.0))
            else:
                m = a.mean((0, 1), keepdims=True)
                a = np.clip((a.astype(np.float32) - m) * random.uniform(0.3, 0.9) + m, 0, 255).astype(np.uint8)
            im = Image.fromarray(a)
        return im


class AugLeafDS(Dataset):
    def __init__(self, paths, ys, img):
        self.p, self.y, self.tfm, self.aug = list(paths), list(ys), make_tfms(img, True), BlurContrastAug()

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tfm(self.aug(Image.open(self.p[i]).convert("RGB"))), int(self.y[i])


def finetune_fold(cfg, bb, k, df, n_cls, crop_of, n_crop, epochs):
    out = cfg.run_dir / "ft_blur" / bb; out.mkdir(parents=True, exist_ok=True)
    f = out / f"fold{k}.pt"
    if f.exists():
        return
    seed_everything(cfg.seed + 100 + k)
    spec = cfg.backbones[bb]; dev = df[df.src == "train"]; tr = dev[dev.fold != k]
    model = load_fold_model(cfg, "full", bb, k, n_cls, n_crop); model.train()
    dl = DataLoader(AugLeafDS(tr.cpath.values, tr.y.values, spec["img"]), batch_size=spec["bs"], shuffle=True, drop_last=True,
                    num_workers=cfg.num_workers, pin_memory=cfg.device == "cuda")
    bb_ids = {id(p) for p in model.encoder.backbone.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) in bb_ids], "lr": 2e-5},
                             {"params": [p for p in model.parameters() if id(p) not in bb_ids], "lr": 1e-4}], weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl)))
    scaler = make_scaler(cfg)
    S = class_target_matrix(n_cls, crop_of, cfg.label_smooth, cfg.hier_smooth_frac, True).to(cfg.device)
    crop_t = torch.tensor(crop_of, device=cfg.device)
    for ep in range(epochs):
        tot, n = 0.0, 0
        for x, y in tqdm(dl, leave=False, desc=f"ft_blur/{bb}/fold{k} ep{ep + 1}"):
            x, y = x.to(cfg.device), y.to(cfg.device)
            with autocast(cfg):
                lc, lr = model(x)
            loss = soft_ce(lc, S[y])
            if model.crop_head is not None:
                loss = loss + cfg.crop_loss_w * soft_ce(lr, F.one_hot(crop_t[y], n_crop).float() * 0.95 + 0.05 / n_crop)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        print(f"[ft_blur/{bb}/fold{k}] ep {ep + 1}/{epochs} loss {tot / max(n, 1):.4f}")
    torch.save(model.state_dict(), f)


@torch.no_grad()
def probs_tta(cfg, models, imgs_bgr, size, views, bs=32):
    tfm = make_tfms(size, False)
    x_all = torch.stack([tfm(Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))) for a in imgs_bgr])
    pc = pr = 0
    for m in models:
        m.to(cfg.device).eval(); C, R = [], []
        for i in range(0, len(x_all), bs):
            x = x_all[i:i + bs].to(cfg.device); c = r = 0
            with autocast(cfg):
                for v in views:
                    xv = x if v == "orig" else torch.flip(x, dims=[3] if v == "hflip" else [2])
                    lc, lr = m(xv); c = c + lc.float().softmax(1); r = r + lr.float().softmax(1)
            C.append((c / len(views)).cpu()); R.append((r / len(views)).cpu())
        pc = pc + torch.cat(C).numpy(); pr = pr + torch.cat(R).numpy()
    return pc / len(models), pr / len(models)


def hf_energy(img_bgr):
    g = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (256, 256))
    Fm = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    yy, xx = np.mgrid[-128:128, -128:128]
    return float(Fm[np.hypot(yy, xx) > 16].sum() / max(Fm.sum(), 1e-9))      # energy above 1/8 of Nyquist


def rev_robust(cfg, df, classes, crops, crop_of):
    from ensemble import combine_final, load_ensemble
    from robustness import _resize_raw
    D = rev_dir(cfg); n_cls, n_crop = len(classes), len(crops); ens = load_ensemble(cfg)
    test = df[df.src == "test"]; y = test.y.values; pb = cfg.primary
    ft_epochs = 1 if cfg.smoke else 3
    for k in range(cfg.n_folds):
        finetune_fold(cfg, pb, k, df, n_cls, crop_of, n_crop, ft_epochs)
    pred_dir = D / "robust_preds"; pred_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        raw = list(ex.map(lambda p: _resize_raw(p, cfg.cache_max_side), test.path))
    models = {bb: [load_fold_model(cfg, "full", bb, k, n_cls, n_crop) for k in range(cfg.n_folds)] for bb in ens["BB"]}
    for ms in models.values():
        for m in ms: m.cpu()
    ft = []
    for k in range(cfg.n_folds):
        m = load_fold_model(cfg, "full", pb, k, n_cls, n_crop)
        m.load_state_dict(torch.load(cfg.run_dir / "ft_blur" / pb / f"fold{k}.pt", map_location="cpu", weights_only=True)); ft.append(m.cpu())
    pp = dict(max_side=cfg.cache_max_side, denoise=cfg.denoise, h=cfg.denoise_h, clahe=cfg.clahe)
    conds = [("clean", 0)] + [(c, s) for c in cfg.corruptions for s in cfg.severities]
    rows, he = [], {}
    for c, s in tqdm(conds, desc="robustness (TTA)"):
        f = pred_dir / f"{c}_{s}.npz"
        if not f.exists():
            fn = (lambda ia: preprocess_array(ia[1] if c == "clean" else corrupt(ia[1], c, s, seed=cfg.seed + ia[0]), **pp))
            with ThreadPoolExecutor(8) as ex:
                imgs = list(ex.map(fn, enumerate(raw)))
            out = {"hf": np.array([hf_energy(i) for i in imgs])}
            per_bb = {}
            for bb in ens["BB"]:
                pc, pr = probs_tta(cfg, models[bb], imgs, cfg.backbones[bb]["img"], cfg.tta_views)
                per_bb[bb] = hier_combine(pc, pr if pr.shape[1] > 1 else None, crop_of, ens["BETA"][bb]); out[bb] = per_bb[bb]
            for m_ in models.values():
                for m in m_: m.cpu()
            out["final"] = combine_final(ens, per_bb)
            pc, pr = probs_tta(cfg, ft, imgs, cfg.backbones[pb]["img"], cfg.tta_views)
            out["ft"] = hier_combine(pc, pr, crop_of, ens["BETA"][pb])
            for m in ft: m.cpu()
            if cfg.device == "cuda": torch.cuda.empty_cache()
            np.savez(f, **out)
        z = np.load(f); he[f"{c}_{s}"] = float(z["hf"].mean())
        for name in list(ens["BB"]) + ["final", "ft"]:
            p = z[name]; rows.append(dict(corruption=c, severity=s, model=name, accuracy=accuracy_score(y, p.argmax(1)),
                                          macro_f1=f1_score(y, p.argmax(1), average="macro", zero_division=0)))
    rob = pd.DataFrame(rows); rob.to_csv(D / "tables/robustness_tta_long.csv", index=False)
    clean = rob[rob.corruption == "clean"].set_index("model").accuracy
    cor = rob[rob.corruption != "clean"]
    t = cor.pivot_table(index="model", columns="corruption", values="accuracy", aggfunc="mean"); t.insert(0, "Clean", clean)
    t["mCA"] = cor.groupby("model").accuracy.mean(); t["RR"] = t.mCA / t.Clean
    t.to_csv(D / "tables/robustness_tta_summary.csv"); print(t.round(4).to_string())
    put(cfg, "robust_tta", t.to_dict(orient="index")); put(cfg, "hf_energy", {k: v / he["clean_0"] for k, v in he.items()})
    sev = cor.pivot_table(index=["model", "corruption"], columns="severity", values="accuracy"); sev.to_csv(D / "tables/robustness_tta_by_severity.csv")

    # per-class loss of recall under strong blur / contrast, and where the errors go
    z0 = np.load(pred_dir / "clean_0.npz"); p0 = z0[pb].argmax(1); rows = []
    for c_ in range(n_cls):
        m_ = y == c_
        if not m_.any(): continue
        r = {"Class": classes[c_], "Test n": int(m_.sum()), "Clean recall": float((p0[m_] == c_).mean())}
        for cn in [x for x in ("gaussian_blur", "contrast", "motion_blur") if x in cfg.corruptions]:
            sv = [s for s in cfg.severities if s >= 4] or cfg.severities[-1:]
            r[f"{cn} s4-5 recall"] = float(np.mean([(np.load(pred_dir / f"{cn}_{s}.npz")[pb].argmax(1)[m_] == c_).mean() for s in sv]))
        rows.append(r)
    pcd = pd.DataFrame(rows); pcd["Blur drop"] = pcd["Clean recall"] - pcd.get("gaussian_blur s4-5 recall", pcd["Clean recall"])
    pcd.sort_values("Blur drop", ascending=False).to_csv(D / "tables/per_class_blur_contrast_drop.csv", index=False)
    put(cfg, "blur_top_drop", pcd.sort_values("Blur drop", ascending=False).head(5).to_dict(orient="records"))
    smax = max(cfg.severities)
    for cn in [x for x in ("gaussian_blur", "contrast") if x in cfg.corruptions]:
        for name in (pb, "final"):
            put(cfg, f"err_under::{cn}_{smax}::{name}", err_split(y, np.load(pred_dir / f"{cn}_{smax}.npz")[name].argmax(1), crop_of))
    put(cfg, f"err_under::clean::{pb}", err_split(y, p0, crop_of))

    # figure: accuracy vs retained high-frequency energy, and fine-tuning effect
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for cn, mk in [t for t in (("gaussian_blur", "o"), ("contrast", "s"), ("motion_blur", "^"), ("gaussian_noise", "d"), ("jpeg", "v"), ("low_light", "x")) if t[0] in cfg.corruptions]:
        d = rob[(rob.model == pb) & (rob.corruption == cn)].sort_values("severity")
        ax[0].plot([he[f"{cn}_{s}"] / he["clean_0"] for s in d.severity], d.accuracy * 100, mk + "-", label=cn.replace("_", " "))
    ax[0].set_xlabel("high-frequency energy retained (clean = 1)"); ax[0].set_ylabel("test accuracy (%)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    for name, ls in ((pb, "-"), ("ft", "--")):
        for cn, col in (("gaussian_blur", "C0"), ("contrast", "C1"), ("motion_blur", "C2")):
            d = rob[(rob.model == name) & rob.corruption.isin([cn, "clean"])].sort_values("severity")
            ax[1].plot(d.severity, d.accuracy * 100, ls, color=col, marker="o", ms=3, label=f"{cn.replace('_', ' ')}{' (fine-tuned)' if name == 'ft' else ''}")
    ax[1].set_xlabel("severity (0 = clean)"); ax[1].set_ylabel("test accuracy (%)"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(D / "figures/fig_rev_blur_contrast.png", dpi=300, bbox_inches="tight"); plt.close("all")


# ===================================================================================== 4. external validation
PV_MAP = {"Apple___Apple_scab": "Apple Scab Leaf", "Apple___Cedar_apple_rust": "Apple rust leaf", "Apple___healthy": "Apple leaf",
          "Blueberry___healthy": "Blueberry leaf", "Cherry_(including_sour)___healthy": "Cherry leaf",
          "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Corn Gray leaf spot", "Corn_(maize)___Common_rust_": "Corn rust leaf",
          "Corn_(maize)___Northern_Leaf_Blight": "Corn leaf blight", "Grape___Black_rot": "grape leaf black rot", "Grape___healthy": "grape leaf",
          "Peach___healthy": "Peach leaf", "Pepper,_bell___Bacterial_spot": "Bell pepper leaf spot", "Pepper,_bell___healthy": "Bell pepper leaf",
          "Potato___Early_blight": "Potato leaf early blight", "Potato___Late_blight": "Potato leaf late blight", "Raspberry___healthy": "Raspberry leaf",
          "Soybean___healthy": "Soyabean leaf", "Squash___Powdery_mildew": "Squash Powdery mildew leaf", "Strawberry___healthy": "Strawberry leaf",
          "Tomato___Bacterial_spot": "Tomato leaf bacterial spot", "Tomato___Early_blight": "Tomato Early blight leaf", "Tomato___Late_blight": "Tomato leaf late blight",
          "Tomato___Leaf_Mold": "Tomato mold leaf", "Tomato___Septoria_leaf_spot": "Tomato Septoria leaf spot",
          "Tomato___Tomato_mosaic_virus": "Tomato leaf mosaic virus", "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato leaf yellow virus",
          "Tomato___healthy": "Tomato leaf"}
PP_TO_PD = {"healthy": "Apple leaf", "scab": "Apple Scab Leaf", "rust": "Apple rust leaf"}
PP_CLASSES = ["frog_eye_leaf_spot", "healthy", "powdery_mildew", "rust", "scab"]


def _key(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def find_plantvillage(cfg):
    from config import PLANTVILLAGE_DIR, PLANTVILLAGE_KAGGLE
    root = Path(PLANTVILLAGE_DIR)
    if not root.exists():
        import kagglehub
        print(f"PlantVillage not found at {root} -> downloading '{PLANTVILLAGE_KAGGLE}' with kagglehub (~2 GB, once) ...")
        root = Path(kagglehub.dataset_download(PLANTVILLAGE_KAGGLE))
    best = None
    for dp, dns, _ in os.walk(root):
        if sum("___" in d for d in dns) >= 10:
            score = 2 * ("color" in dp.lower()) - ("segment" in dp.lower() or "gray" in dp.lower())
            if best is None or score > best[0]:
                best = (score, Path(dp))
    return best[1] if best else None


def get_pp2021(cfg, per_class):
    """Single-label Plant Pathology 2021 images, at most `per_class` per class, saved as JPEG (long side 1024).
    Uses a local copy of the Kaggle competition data if PP2021_DIR has train.csv + train_images/, else streams the
    Hugging Face mirror (timm/plant-pathology-2021) and stops as soon as every class has enough images."""
    from config import PP2021_DIR, PP2021_HF
    out = cfg.out_dir / "revision" / "external" / "pp2021"; out.mkdir(parents=True, exist_ok=True)
    lst = out / "list.csv"
    if lst.exists():
        d = pd.read_csv(lst)
        if d.groupby("label").size().reindex(PP_CLASSES).fillna(0).min() >= min(per_class, 1):
            return d
    rows = []
    src = Path(PP2021_DIR)
    if (src / "train.csv").exists():
        lab = pd.read_csv(src / "train.csv"); lab = lab[~lab.labels.str.contains(" ") & lab.labels.isin(PP_CLASSES)]
        lab = pd.concat([g.sample(min(len(g), per_class), random_state=cfg.seed) for _, g in lab.groupby("labels")])
        for _, r in tqdm(lab.iterrows(), total=len(lab), desc="PP2021 (local)"):
            dst = out / f"{r.labels}_{Path(r.image).stem}.jpg"
            if not dst.exists():
                img = read_bgr(src / "train_images" / r.image); h, w = img.shape[:2]; s = 1024 / max(h, w)
                write_jpg(dst, cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img)
            rows.append(dict(path=str(dst), label=r.labels))
    else:
        from datasets import load_dataset
        print(f"streaming '{PP2021_HF}' from Hugging Face (only the images needed are kept) ...")
        ds = load_dataset(PP2021_HF, split="train", streaming=True)
        got = {c: 0 for c in PP_CLASSES}
        bar = tqdm(total=per_class * len(PP_CLASSES), desc="PP2021 (stream)")
        for ex in ds:
            names = ex["label_names"]
            if len(names) != 1 or names[0] not in got or got[names[0]] >= per_class:
                continue
            c = names[0]; dst = out / f"{c}_{ex['image_id']}.jpg"
            if not dst.exists():
                im = ex["image"].convert("RGB"); im.thumbnail((1024, 1024)); im.save(dst, quality=95)
            rows.append(dict(path=str(dst), label=c)); got[c] += 1; bar.update(1)
            if min(got.values()) >= per_class:
                break
        bar.close()
    d = pd.DataFrame(rows); d.to_csv(lst, index=False)
    return d


def cache_external(cfg, d, tag):
    from data import preprocess_file
    from functools import partial
    from multiprocessing import Pool
    cdir = cfg.out_dir / "revision" / "external" / f"cache_{tag}"; cdir.mkdir(parents=True, exist_ok=True)
    d = d.copy(); d["cpath"] = [str(cdir / (hashlib.md5(p.encode()).hexdigest() + ".jpg")) for p in d.path]
    fn = partial(preprocess_file, max_side=cfg.cache_max_side, denoise=cfg.denoise, h=cfg.denoise_h, clahe=cfg.clahe)
    with Pool(max(1, cfg.num_workers or 2)) as pool:
        ok = list(tqdm(pool.imap(fn, list(zip(d.path, d.cpath)), chunksize=8), total=len(d), desc=f"denoise + CLAHE ({tag})"))
    return d[np.array(ok)].reset_index(drop=True)


@torch.no_grad()
def predict_paths(cfg, models, paths, size, bs=32):
    from data import LeafDS
    dl = DataLoader(LeafDS(paths, np.zeros(len(paths), int), size, False), batch_size=bs, num_workers=cfg.num_workers)
    pc = pr = 0
    for m in models:
        m.to(cfg.device).eval(); C, R = [], []
        for x, _ in dl:
            x = x.to(cfg.device); c = r = 0
            with autocast(cfg):
                for v in cfg.tta_views:
                    xv = x if v == "orig" else torch.flip(x, dims=[3] if v == "hflip" else [2])
                    lc, lr = m(xv); c = c + lc.float().softmax(1); r = r + lr.float().softmax(1)
            C.append((c / len(cfg.tta_views)).cpu()); R.append((r / len(cfg.tta_views)).cpu())
        pc = pc + torch.cat(C).numpy(); pr = pr + torch.cat(R).numpy(); m.cpu()
    return pc / len(models), pr / len(models)


def zero_shot(cfg, ens, models, d, classes, crop_of, tag, restrict=None):
    from ensemble import combine_final
    per_bb = {}
    for bb in ens["BB"]:
        pc, pr = predict_paths(cfg, models[bb], d.cpath.values, cfg.backbones[bb]["img"])
        per_bb[bb] = hier_combine(pc, pr, crop_of, ens["BETA"][bb])
    res = {}
    for name, p in ((ens["BB"][0], per_bb[ens["BB"][0]]), ("final", combine_final(ens, per_bb))):
        if restrict is not None:
            q = np.zeros_like(p); q[:, restrict] = p[:, restrict]; p = normalize(q)
        y = d.y.values; pred = p.argmax(1); k = int((pred == y).sum()); present = sorted(set(y))
        e = err_split(y, pred, crop_of)
        res[name] = dict(n=len(y), classes=len(present), acc=k / len(y), acc_ci=wilson(k, len(y)),
                         macro_f1=f1_score(y, pred, labels=present, average="macro", zero_division=0), crop_acc=e["crop_acc"],
                         within_share=e["within_share"], ece=ece(y, p),
                         per_class_recall={classes[c]: float((pred[y == c] == c).mean()) for c in present})
    put(cfg, f"external::{tag}", res)
    print(tag, {n: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "per_class_recall"} for n, r in res.items()})


def rev_external(cfg, df, classes, crops, crop_of):
    from config import PV_PER_CLASS, PP_PER_CLASS, PP_EPOCHS
    from ensemble import load_ensemble
    D = rev_dir(cfg); n_cls, n_crop = len(classes), len(crops); ens = load_ensemble(cfg)
    cls_key = {_key(c): c for c in classes}; c2i = {c: i for i, c in enumerate(classes)}
    pv_n, pp_n = (3, 8) if cfg.smoke else (PV_PER_CLASS, PP_PER_CLASS)
    models = {bb: [load_fold_model(cfg, "full", bb, k, n_cls, n_crop).cpu() for k in range(cfg.n_folds)] for bb in ens["BB"]}

    # (a) PlantVillage, zero-shot (laboratory images)
    pv = find_plantvillage(cfg)
    if pv is not None:
        rows = []
        for folder, pdc in PV_MAP.items():
            if (pv / folder).exists() and _key(pdc) in cls_key:
                fs = sorted(list_images(pv / folder)); random.Random(cfg.seed).shuffle(fs)
                rows += [dict(path=str(f), label=cls_key[_key(pdc)]) for f in fs[:pv_n]]
        d = pd.DataFrame(rows); d["y"] = d.label.map(c2i)
        zero_shot(cfg, ens, models, cache_external(cfg, d, "plantvillage"), classes, crop_of, "PlantVillage_27way")
    else:
        print("PlantVillage not found -> skipped")

    # (b) Plant Pathology 2021: zero-shot on the three shared apple classes
    pp = get_pp2021(cfg, pp_n)
    z = pp[pp.label.isin(PP_TO_PD)].copy(); z["label_pd"] = z.label.map(lambda s: cls_key[_key(PP_TO_PD[s])]); z["y"] = z.label_pd.map(c2i)
    z = cache_external(cfg, z, "pp2021")
    apple = [c2i[cls_key[_key(v)]] for v in PP_TO_PD.values()]
    zero_shot(cfg, ens, models, z, classes, crop_of, "PlantPathology2021_apple_27way")
    zero_shot(cfg, ens, models, z, classes, crop_of, "PlantPathology2021_apple_3way", restrict=apple)
    del models

    # (c) the complete protocol re-run on Plant Pathology 2021 (5 single-label classes, held-out 20% test split)
    pcls = sorted(pp.label.unique()); d = cache_external(cfg, pp, "pp2021")
    d["label"] = d.label.astype(str); d["y"] = d.label.map({c: i for i, c in enumerate(pcls)})
    dev_i, te_i = train_test_split(d.index, test_size=0.2, stratify=d.y, random_state=cfg.seed)
    d["src"] = "train"; d.loc[te_i, "src"] = "test"; d["fold"] = -1
    dv = d.index[d.src == "train"]
    for f, (_, vi) in enumerate(StratifiedKFold(cfg.n_folds, shuffle=True, random_state=cfg.seed).split(dv, d.loc[dv, "y"])):
        d.loc[dv[vi], "fold"] = f
    cfg2 = copy.copy(cfg); cfg2.run_dir = D / "pp2021_runs"; pbs = dict(cfg.backbones[cfg.primary]); pbs["epochs"] = 1 if cfg.smoke else PP_EPOCHS
    cfg2.backbones = {cfg.primary: pbs}
    run_cv(cfg2, "baseline", cfg.primary, d, pcls, np.zeros(len(pcls), int), 1)
    r = load_cv(cfg2, "baseline", cfg.primary, d, len(pcls))
    yd, yt = d[d.src == "train"].y.values, d[d.src == "test"].y.values; pt = r["test_cls"]; k = int((pt.argmax(1) == yt).sum())
    res = dict(classes=pcls, dev=int(len(yd)), test=int(len(yt)), cv_acc=accuracy_score(yd, r["oof_cls"].argmax(1)),
               cv_macro_f1=f1_score(yd, r["oof_cls"].argmax(1), average="macro"), test_acc=k / len(yt), test_acc_ci=wilson(k, len(yt)),
               test_macro_f1=f1_score(yt, pt.argmax(1), average="macro"), test_ece=ece(yt, pt),
               per_class_f1=dict(zip(pcls, map(float, precision_recall_fscore_support(yt, pt.argmax(1), labels=list(range(len(pcls))), zero_division=0)[2]))))
    put(cfg, "external::PP2021_protocol_rerun", res); print(res)


# ===================================================================================== 5. explainability
def rev_xai(cfg, df, classes, crops, crop_of):
    D = rev_dir(cfg); n_cls, n_crop = len(classes), len(crops); pb = cfg.primary; spec = cfg.backbones[pb]
    dev, test, y_dev, y_test = splits(df); tfm = make_tfms(spec["img"], False)
    if spec["kind"] != "timm":
        print("Grad-CAM part needs a CNN primary backbone"); return
    m = load_fold_model(cfg, "full", pb, 0, n_cls, n_crop).float().eval()
    trapz = getattr(np, "trapezoid", None) or np.trapz

    def cam_of(x, cls):
        acts, grads = {}, {}
        h1 = m.encoder.attn.register_forward_hook(lambda mod, i, o: acts.__setitem__("a", o))
        h2 = m.encoder.attn.register_full_backward_hook(lambda mod, gi, go: grads.__setitem__("g", go[0]))
        m.zero_grad(); lc, _ = m(x); lc[0, cls].backward(); h1.remove(); h2.remove()
        c = F.relu((grads["g"].mean((2, 3), keepdim=True) * acts["a"]).sum(1, keepdim=True))
        c = F.interpolate(c, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        return ((c - c.min()) / (c.max() - c.min() + 1e-8)).detach().cpu().numpy()

    @torch.no_grad()
    def del_ins(x, sal, cls, steps=20):
        order = torch.from_numpy(np.argsort(-sal.ravel()).copy()).to(x.device); n = order.numel()
        blur = torch.from_numpy(cv2.GaussianBlur(x[0].permute(1, 2, 0).cpu().numpy(), (0, 0), 10)).permute(2, 0, 1)[None].to(x.device)
        out_d, out_i = [], []
        for t in range(steps + 1):
            mk = torch.zeros(n, device=x.device); mk[order[: int(n * t / steps)]] = 1; mk = mk.view(1, 1, *sal.shape)
            out_d.append(m(x * (1 - mk))[0].softmax(1)[0, cls].item()); out_i.append(m(blur * (1 - mk) + x * mk)[0].softmax(1)[0, cls].item())
        return float(trapz(out_d, dx=1 / steps)), float(trapz(out_i, dx=1 / steps))

    recs = []
    items = range(len(test)) if not cfg.smoke else range(min(6, len(test)))
    for i in tqdm(items, desc="Grad-CAM faithfulness"):
        x = tfm(Image.open(test.cpath.values[i]).convert("RGB")).unsqueeze(0).to(cfg.device).requires_grad_(True)
        with torch.no_grad():
            pred = int(m(x)[0].argmax(1))
        sal = cam_of(x, pred); top = np.sort(sal.ravel())[::-1]
        d_, i_ = del_ins(x.detach(), sal, pred)
        rnd = np.random.default_rng(i).random(sal.shape).astype(np.float32); dr, ir = del_ins(x.detach(), rnd, pred)
        recs.append(dict(i=i, correct=bool(pred == y_test[i]), within_crop_error=bool(pred != y_test[i] and crop_of[pred] == crop_of[y_test[i]]),
                         deletion_auc=d_, insertion_auc=i_, deletion_auc_random=dr, insertion_auc_random=ir, cam_top10_share=float(top[: len(top) // 10].sum() / top.sum())))
    xr = pd.DataFrame(recs); xr.to_csv(D / "tables/xai_per_image.csv", index=False)
    g = xr.groupby("correct")[["deletion_auc", "deletion_auc_random", "insertion_auc", "insertion_auc_random", "cam_top10_share"]].mean()
    put(cfg, "xai_summary", {str(k): v for k, v in g.to_dict(orient="index").items()}); put(cfg, "xai_n", xr.correct.value_counts().to_dict())
    print(g.round(4).to_string())

    # within-crop separability of OOF embeddings
    from data import LeafDS
    E = np.zeros((len(dev), m.embed(torch.zeros(1, 3, spec["img"], spec["img"], device=cfg.device)).shape[1]), np.float32)
    for k in range(cfg.n_folds):
        mk = load_fold_model(cfg, "full", pb, k, n_cls, n_crop); va = np.where(dev.fold.values == k)[0]; out = []
        dl = DataLoader(LeafDS(dev.cpath.values[va], y_dev[va], spec["img"], False), batch_size=32, num_workers=cfg.num_workers)
        with torch.no_grad():
            for x, _ in dl:
                with autocast(cfg):
                    out.append(mk.embed(x.to(cfg.device)).float().cpu())
        E[va] = torch.cat(out).numpy(); del mk
    pairs = []
    for a in range(n_cls):
        for b in range(a + 1, n_cls):
            ia, ib = np.where(y_dev == a)[0], np.where(y_dev == b)[0]
            if min(len(ia), len(ib)) < 5: continue
            X = np.vstack([E[ia], E[ib]]); yy = np.r_[np.zeros(len(ia)), np.ones(len(ib))]; aucs = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, yy):
                lr = LogisticRegression(C=0.1, max_iter=2000).fit(X[tr], yy[tr]); aucs.append(roc_auc_score(yy[te], lr.predict_proba(X[te])[:, 1]))
            fisher = float(((E[ia].mean(0) - E[ib].mean(0)) ** 2).sum() / (E[ia].var(0).sum() + E[ib].var(0).sum()))
            pairs.append(dict(a=classes[a], b=classes[b], same_crop=bool(crop_of[a] == crop_of[b]), probe_auc=float(np.mean(aucs)), fisher=fisher))
    pr = pd.DataFrame(pairs, columns=["a", "b", "same_crop", "probe_auc", "fisher"]); pr.to_csv(D / "tables/pairwise_separability.csv", index=False)
    if len(pr):
        put(cfg, "separability", dict(same_crop_auc_mean=float(pr[pr.same_crop].probe_auc.mean()), cross_crop_auc_mean=float(pr[~pr.same_crop].probe_auc.mean()),
                                      same_crop_fisher_median=float(pr[pr.same_crop].fisher.median()), cross_crop_fisher_median=float(pr[~pr.same_crop].fisher.median()),
                                      n_same=int(pr.same_crop.sum()), n_cross=int((~pr.same_crop).sum()),
                                      hardest=pr.sort_values("probe_auc").head(6).to_dict(orient="records")))
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].hist([pr[pr.same_crop].fisher, pr[~pr.same_crop].fisher], bins=30, density=True, label=["same crop", "different crop"])
        ax[0].set_xscale("log"); ax[0].set_xlabel("Fisher ratio between class means (OOF embeddings)"); ax[0].set_ylabel("density"); ax[0].legend()
        gg = g.T.rename(columns={True: "correct", False: "wrong"})
        gg.loc[["deletion_auc", "deletion_auc_random", "insertion_auc", "insertion_auc_random"]].plot.bar(ax=ax[1])
        ax[1].set_ylabel("area under class-probability curve"); ax[1].tick_params(axis="x", rotation=20)
        plt.tight_layout(); plt.savefig(D / "figures/fig_rev_xai_separability.png", dpi=300, bbox_inches="tight"); plt.close("all")


# ===================================================================================== 6. optional seeds
def rev_seeds(cfg, df, classes, crops, crop_of, seeds=(1, 2)):
    from ensemble import load_ensemble
    n_cls = len(classes); pb = cfg.primary; dev, test, y_dev, y_test = splits(df); ens = load_ensemble(cfg)
    res = {}
    for s in seeds:
        v = f"full_seed{s}"; cfg.variants[v] = dict(cfg.variants["full"]); c2 = copy.copy(cfg); c2.seed = cfg.seed + 1000 * s
        run_cv(c2, v, pb, df, classes, crop_of, len(crops))
    for v in ["full"] + [f"full_seed{s}" for s in seeds]:
        cfg.variants.setdefault(v, dict(cfg.variants["full"]))
        r = load_cv(cfg, v, pb, df, n_cls)
        if r is None: continue
        po = hier_combine(r["oof_cls"], r["oof_crop"], crop_of, ens["BETA"][pb]); pt = hier_combine(r["test_cls"], r["test_crop"], crop_of, ens["BETA"][pb])
        res[v] = dict(oof_acc=accuracy_score(y_dev, po.argmax(1)), test_acc=accuracy_score(y_test, pt.argmax(1)), test_f1=f1_score(y_test, pt.argmax(1), average="macro"))
    t = pd.DataFrame(res).T; t.loc["mean"] = t.mean(); t.loc["sd"] = t.iloc[:-1].std(ddof=1)
    t.to_csv(rev_dir(cfg) / "tables/seeds.csv"); put(cfg, "seeds", t.to_dict(orient="index")); print(t.round(4))


def rev_report(cfg):
    f = rev_dir(cfg) / "numbers.json"
    print(f.read_text() if f.exists() else "nothing yet")
    print(f"\nAll revision tables  -> {rev_dir(cfg) / 'tables'}\nAll revision figures -> {rev_dir(cfg) / 'figures'}")
