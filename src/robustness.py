"""Robustness benchmark: test images corrupted *before* our preprocessing (as a camera would deliver them)."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from data import corrupt, make_tfms, preprocess_array, read_bgr
from engine import autocast, load_fold_model
from ensemble import combine_final
from stats import hier_combine


def _resize_raw(path, max_side):
    img = read_bgr(path)
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


@torch.no_grad()
def _probs(cfg, models, imgs_bgr, img_size, bs=32):
    tfm = make_tfms(img_size, False)
    x_all = torch.stack([tfm(Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))) for a in imgs_bgr])
    pc, pr = 0, 0
    for m in models:
        C, R = [], []
        for i in range(0, len(x_all), bs):
            with autocast(cfg):
                lc, lr = m(x_all[i:i + bs].to(cfg.device))
            C.append(lc.float().softmax(1).cpu()); R.append(lr.float().softmax(1).cpu())
        pc = pc + torch.cat(C).numpy(); pr = pr + torch.cat(R).numpy()
    return pc / len(models), pr / len(models)


def run_robustness(cfg, df, classes, crop_of, ens):
    out_csv = cfg.paper_dir.parent / "robustness.csv"
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["corruption", "severity", "model", "accuracy", "macro_f1"])
    test = df[df.src == "test"]
    y = test.y.values
    n_cls, n_crop = len(classes), int(crop_of.max()) + 1
    print("loading raw test images ...")
    with ThreadPoolExecutor(8) as ex:
        raw = list(ex.map(lambda p: _resize_raw(p, cfg.cache_max_side), test.path))
    models = {bb: [load_fold_model(cfg, "full", bb, k, n_cls, n_crop) for k in range(cfg.n_folds)] for bb in ens["BB"]}
    pp = dict(max_side=cfg.cache_max_side, denoise=cfg.denoise, h=cfg.denoise_h, clahe=cfg.clahe)
    conds = [("clean", 0)] + [(c, s) for c in cfg.corruptions for s in cfg.severities]
    from sklearn.metrics import accuracy_score, f1_score
    for c, s in tqdm(conds, desc="robustness"):
        if ((done.corruption == c) & (done.severity == s)).any():
            continue
        fn = (lambda ia: preprocess_array(ia[1] if c == "clean" else corrupt(ia[1], c, s, seed=cfg.seed + ia[0]), **pp))
        with ThreadPoolExecutor(8) as ex:
            imgs = list(ex.map(fn, enumerate(raw)))
        per_bb, rows = {}, []
        for bb in ens["BB"]:
            pc, pr = _probs(cfg, models[bb], imgs, cfg.backbones[bb]["img"])
            per_bb[bb] = hier_combine(pc, pr if pr.shape[1] > 1 else None, crop_of, ens["BETA"][bb])
            rows.append((bb, per_bb[bb]))
        rows.append(("Final: " + ens["final_T"], combine_final(ens, per_bb)))
        new = pd.DataFrame([{"corruption": c, "severity": s, "model": name, "accuracy": accuracy_score(y, p.argmax(1)),
                             "macro_f1": f1_score(y, p.argmax(1), average="macro", zero_division=0)} for name, p in rows])
        done = pd.concat([done, new], ignore_index=True)
        done.to_csv(out_csv, index=False)          # saved after every condition -> resumable
    return done
