"""Training / inference engine with per-fold resume (safe to stop and restart)."""
import gc
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import LeafDS
from models import build_net, freeze_early, param_groups


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def autocast(cfg):
    return torch.autocast(device_type=cfg.device, dtype=torch.float16, enabled=cfg.amp)


def make_scaler(cfg):
    try:
        return torch.amp.GradScaler("cuda", enabled=cfg.amp)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=cfg.amp)


def loader(cfg, df, img, bs, train):
    return DataLoader(LeafDS(df.cpath.values, df.y.values, img, train), batch_size=bs, shuffle=train,
                      drop_last=train and len(df) > bs, num_workers=cfg.num_workers,
                      pin_memory=cfg.device == "cuda", persistent_workers=False)


# ------------------------------------------------------------------------------------- targets
def class_target_matrix(n_cls, crop_of, eps, sibling_frac, hierarchical):
    """Row y = smoothed target for class y.
    Crop-aware smoothing: a share `sibling_frac` of the smoothing mass goes to the other classes of the same crop
    (the confusions that actually occur in the field), the rest is uniform."""
    S = np.full((n_cls, n_cls), eps / n_cls, np.float32)
    if hierarchical:
        for y in range(n_cls):
            sib = [j for j in range(n_cls) if crop_of[j] == crop_of[y] and j != y]
            if sib:
                S[y] = eps * (1 - sibling_frac) / n_cls
                S[y, sib] += eps * sibling_frac / len(sib)
    S[np.arange(n_cls), np.arange(n_cls)] += 1 - S.sum(1)
    return torch.tensor(S)


def mix_params(x, prob):
    """MixUp or CutMix with probability `prob`. Returns mixed x, lam, permutation (or None)."""
    if np.random.rand() > prob:
        return x, 1.0, None
    perm = torch.randperm(x.size(0), device=x.device)
    if np.random.rand() < 0.5:
        lam = float(np.random.beta(0.4, 0.4))
        return lam * x + (1 - lam) * x[perm], lam, perm
    lam = float(np.random.beta(1.0, 1.0))
    H, W = x.shape[2:]
    rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
    cy, cx = np.random.randint(H), np.random.randint(W)
    ya, yb, xa, xb = max(cy - rh // 2, 0), min(cy + rh // 2, H), max(cx - rw // 2, 0), min(cx + rw // 2, W)
    x = x.clone(); x[:, :, ya:yb, xa:xb] = x[perm][:, :, ya:yb, xa:xb]
    return x, 1 - (yb - ya) * (xb - xa) / (H * W), perm


def soft_ce(logits, target, w=None):
    lp = F.log_softmax(logits.float(), 1)
    return -((target * lp * w) if w is not None else (target * lp)).sum(1).mean()


# ------------------------------------------------------------------------------------- inference
@torch.no_grad()
def predict(cfg, model, dl, views=("orig",)):
    model.eval(); P, C = [], []
    for x, _ in dl:
        x = x.to(cfg.device, non_blocking=True)
        pc = pr = 0
        with autocast(cfg):
            for v in views:
                xv = x if v == "orig" else torch.flip(x, dims=[3] if v == "hflip" else [2])
                lc, lr = model(xv)
                pc = pc + lc.float().softmax(1); pr = pr + lr.float().softmax(1)
        P.append((pc / len(views)).cpu()); C.append((pr / len(views)).cpu())
    return torch.cat(P).numpy(), torch.cat(C).numpy()


# ------------------------------------------------------------------------------------- training
def train_fold(cfg, spec, flags, tr, va, n_cls, crop_of, n_crop, tag):
    seed_everything(cfg.seed + int(tag.split("fold")[-1]) if "fold" in tag else cfg.seed)
    model = build_net(spec, flags, n_cls, n_crop, pretrained=cfg.pretrained)
    frozen_bn = freeze_early(model, spec.get("freeze_frac", 0.0))
    model.to(cfg.device)
    net = nn.DataParallel(model) if cfg.multi_gpu else model
    tr_dl, va_dl = loader(cfg, tr, spec["img"], spec["bs"], True), loader(cfg, va, spec["img"], spec["bs"] * 2, False)
    opt = torch.optim.AdamW(param_groups(model, spec["lr_bb"], cfg.lr_head), weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[spec["lr_bb"], cfg.lr_head], total_steps=spec["epochs"] * len(tr_dl), pct_start=0.1,
        anneal_strategy="cos", cycle_momentum=False, div_factor=20, final_div_factor=200)
    scaler, ema = make_scaler(cfg), ModelEmaV2(model, decay=cfg.ema_decay)

    S = class_target_matrix(n_cls, crop_of, cfg.label_smooth, cfg.hier_smooth_frac, flags["hier_smooth"]).to(cfg.device)
    crop_t = torch.tensor(crop_of, device=cfg.device)
    cnt = np.bincount(tr.y.values, minlength=n_cls).astype(float)
    w = np.sqrt(cnt.max() / np.maximum(cnt, 1)); w = torch.tensor(w / w.mean(), dtype=torch.float32, device=cfg.device)[None]
    use_crop = flags["use_crop_head"]
    hist, yv = [], va.y.values

    for ep in range(spec["epochs"]):
        net.train()
        for m in frozen_bn:
            m.eval()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in tqdm(tr_dl, leave=False, desc=f"{tag} ep{ep + 1}"):
            x, y = x.to(cfg.device, non_blocking=True), y.to(cfg.device, non_blocking=True)
            x, lam, perm = mix_params(x, cfg.mix_prob)
            t = S[y] if perm is None else lam * S[y] + (1 - lam) * S[y[perm]]
            with autocast(cfg):
                lc, lr = net(x)
            loss = soft_ce(lc, t, w)
            if use_crop:
                ct = F.one_hot(crop_t[y], n_crop).float() * 0.95 + 0.05 / n_crop
                if perm is not None:
                    ct = lam * ct + (1 - lam) * ct[perm]
                loss = loss + cfg.crop_loss_w * soft_ce(lr, ct)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update(); sched.step(); ema.update(model)
            tot += loss.item() * x.size(0); n += x.size(0)
        pv, _ = predict(cfg, ema.module, va_dl)          # monitoring only — never used for model selection
        a, f = accuracy_score(yv, pv.argmax(1)), f1_score(yv, pv.argmax(1), average="macro", zero_division=0)
        hist.append({"epoch": ep + 1, "train_loss": tot / n, "val_acc": a, "val_f1": f, "sec": time.time() - t0})
        print(f"[{tag}] ep {ep + 1:02d}/{spec['epochs']} loss {tot / n:.4f} | held-out acc {a:.4f} F1 {f:.4f} | {time.time() - t0:.0f}s")
    final = ema.module
    del opt, sched, scaler, net
    return final, pd.DataFrame(hist)


def run_cv(cfg, variant, bb, df, classes, crop_of, n_crop):
    """K-fold CV for one (variant, backbone). Each finished fold is saved, so interrupted runs resume."""
    spec, flags = cfg.backbones[bb], cfg.variants[variant]
    out = cfg.run_dir / variant / bb
    out.mkdir(parents=True, exist_ok=True)
    dev, test = df[df.src == "train"], df[df.src == "test"]
    n_cls = len(classes)
    for k in range(cfg.n_folds):
        f_npz = out / f"fold{k}.npz"
        if f_npz.exists() and (out / f"fold{k}.pt").exists():
            print(f"[{variant}/{bb}] fold {k}: already done, skipping"); continue
        tr, va = dev[dev.fold != k], dev[dev.fold == k]
        t0 = time.time()
        model, hist = train_fold(cfg, spec, flags, tr, va, n_cls, crop_of, n_crop, f"{variant}/{bb}/fold{k}")
        m = nn.DataParallel(model) if cfg.multi_gpu else model
        oc, orr = predict(cfg, m, loader(cfg, va, spec["img"], spec["bs"] * 2, False), cfg.tta_views)
        tc, trr = predict(cfg, m, loader(cfg, test, spec["img"], spec["bs"] * 2, False), cfg.tta_views)
        torch.save(model.state_dict(), out / f"fold{k}.pt")
        np.savez(f_npz, idx=va.index.values, oof_cls=oc, oof_crop=orr, test_cls=tc, test_crop=trr)
        hist.assign(fold=k).to_csv(out / f"fold{k}_hist.csv", index=False)
        print(f"[{variant}/{bb}] fold {k} done in {(time.time() - t0) / 60:.1f} min | held-out acc "
              f"{accuracy_score(va.y, oc.argmax(1)):.4f} | test acc {accuracy_score(test.y, tc.argmax(1)):.4f}")
        del model, m; gc.collect()
        if cfg.device == "cuda":
            torch.cuda.empty_cache()


def load_cv(cfg, variant, bb, df, n_cls):
    """Assemble OOF (dev) and fold-averaged test predictions; None if incomplete."""
    out = cfg.run_dir / variant / bb
    files = [out / f"fold{k}.npz" for k in range(cfg.n_folds)]
    if not all(f.exists() for f in files):
        return None
    dev_idx = df.index[df.src == "train"]
    pos = {i: j for j, i in enumerate(dev_idx)}
    zs = [np.load(f) for f in files]
    n_crop = zs[0]["oof_crop"].shape[1]
    oof_c, oof_r = np.zeros((len(dev_idx), n_cls), np.float32), np.zeros((len(dev_idx), n_crop), np.float32)
    for z in zs:
        rows = [pos[i] for i in z["idx"]]
        oof_c[rows], oof_r[rows] = z["oof_cls"], z["oof_crop"]
    hist = pd.concat([pd.read_csv(out / f"fold{k}_hist.csv") for k in range(cfg.n_folds)], ignore_index=True)
    return dict(oof_cls=oof_c, oof_crop=oof_r,
                test_cls_folds=np.stack([z["test_cls"] for z in zs]), test_crop_folds=np.stack([z["test_crop"] for z in zs]),
                test_cls=np.mean([z["test_cls"] for z in zs], 0), test_crop=np.mean([z["test_crop"] for z in zs], 0),
                hist=hist, has_crop=cfg.variants[variant]["use_crop_head"])


def load_fold_model(cfg, variant, bb, k, n_cls, n_crop):
    m = build_net(cfg.backbones[bb], cfg.variants[variant], n_cls, n_crop, pretrained=False)
    m.load_state_dict(torch.load(cfg.run_dir / variant / bb / f"fold{k}.pt", map_location="cpu", weights_only=True))
    return m.to(cfg.device).eval()


# ------------------------------------------------------------------------------------- cost
def complexity(cfg, n_cls, n_crop, iters=20):
    """Parameters, GFLOPs (forward, batch 1) and latency (ms/img, batch 1) for every backbone."""
    rows = {}
    for bb, spec in cfg.backbones.items():
        m = build_net(spec, cfg.variants["full"], n_cls, n_crop, pretrained=False).to(cfg.device).eval()
        x = torch.randn(1, 3, spec["img"], spec["img"], device=cfg.device)
        gflops = float("nan")
        try:
            from torch.utils.flop_counter import FlopCounterMode
            with FlopCounterMode(display=False) as fc, torch.no_grad():
                m(x)
            gflops = fc.get_total_flops() / 1e9
        except Exception:
            pass
        with torch.no_grad(), autocast(cfg):
            for _ in range(3):
                m(x)
            if cfg.device == "cuda": torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(iters):
                m(x)
            if cfg.device == "cuda": torch.cuda.synchronize()
        rows[bb] = {"Params (M)": sum(p.numel() for p in m.parameters()) / 1e6, "GFLOPs": gflops,
                    f"Latency ms/img ({cfg.device})": (time.time() - t0) / iters * 1000}
        del m; gc.collect()
    return pd.DataFrame(rows).T


def estimate_time(cfg, n_dev, n_test, n_cls, n_crop):
    """Time two real training steps per backbone and extrapolate the full CV run."""
    total = 0.0
    print(f"\nprofile={cfg.profile} | device={cfg.device} | torch threads={torch.get_num_threads()} | "
          f"folds={cfg.n_folds} | loader workers={cfg.num_workers}")
    for bb, spec in cfg.backbones.items():
        m = build_net(spec, cfg.variants["full"], n_cls, n_crop, pretrained=False)
        freeze_early(m, spec.get("freeze_frac", 0.0)); m.to(cfg.device).train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
        x = torch.randn(spec["bs"], 3, spec["img"], spec["img"], device=cfg.device)
        y = torch.randint(0, n_cls, (spec["bs"],), device=cfg.device)
        ts = []
        for i in range(3):
            t0 = time.time()
            with autocast(cfg):
                lc, _ = m(x)
            F.cross_entropy(lc.float(), y).backward(); opt.step(); opt.zero_grad()
            if cfg.device == "cuda": torch.cuda.synchronize()
            ts.append(time.time() - t0)
        step = float(np.mean(ts[1:]))
        n_tr = n_dev * (cfg.n_folds - 1) / cfg.n_folds
        train_s = cfg.n_folds * spec["epochs"] * math.ceil(n_tr / spec["bs"]) * step
        infer_s = cfg.n_folds * (spec["epochs"] * n_dev / cfg.n_folds + len(cfg.tta_views) * (n_dev / cfg.n_folds + n_test)) * step / spec["bs"] / 3
        total += train_s + infer_s
        print(f"  {bb:15s} {step:6.2f} s/step (batch {spec['bs']}, {spec['img']}px) -> ≈ {(train_s + infer_s) / 3600:5.1f} h for {cfg.n_folds}-fold CV")
        del m, opt; gc.collect()
    print(f"  TOTAL main run ≈ {total / 3600:.1f} h  (+ each ablation variant ≈ the primary backbone's time)\n")
    return total
