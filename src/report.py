"""Paper tables (CSV + LaTeX) and figures (PNG, 300 dpi) — all printed to the console as well."""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, auc, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_curve)
from sklearn.preprocessing import label_binarize

from data import make_tfms
from engine import autocast, complexity, load_cv, load_fold_model, loader
from stats import acc_f1, ece, full_metrics, hier_combine, mcnemar, wilson

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)


class Reporter:
    def __init__(self, cfg):
        self.cfg = cfg

    def table(self, df_, name, caption, floatfmt="%.4f"):
        df_.to_csv(self.cfg.tab_dir / f"{name}.csv")
        try:
            (self.cfg.tab_dir / f"{name}.tex").write_text(df_.to_latex(caption=caption, label=f"tab:{name}", float_format=floatfmt), encoding="utf-8")
        except Exception as e:
            print("  (LaTeX export skipped:", e, ")")
        print(f"\n{'=' * 100}\n{name.upper()} — {caption}\n{'=' * 100}")
        print(df_.to_string(float_format=lambda v: f"{v:.4f}"))

    def fig(self, name):
        plt.savefig(self.cfg.fig_dir / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"  saved figure: {name}.png")


def _err_profile(y, pred, crop_of):
    err = pred != y
    same = err & (crop_of[pred] == crop_of[y])
    return err.sum(), same.sum(), (crop_of[pred] == crop_of[y]).mean()


def make_report(cfg, df, classes, crops, crop_of, ens, rob=None):
    R = Reporter(cfg)
    n_cls = len(classes)
    dev, test = df[df.src == "train"], df[df.src == "test"]
    y_dev, y_test = dev.y.values, test.y.values
    S, BB, FIN = ens["STRAT"], ens["BB"], ens["final_T"]
    P_fin = S[FIN]["test"]; pred_fin = P_fin.argmax(1)
    cnt = np.bincount(y_dev, minlength=n_cls)

    # ---------------- Table 1: dataset
    t1 = pd.DataFrame({"Train (dev)": dev.label.value_counts(), "Test": test.label.value_counts()}).fillna(0).astype(int)
    t1.insert(0, "Crop", [c.split()[0].capitalize() for c in t1.index])
    t1 = t1.sort_values(["Crop", "Train (dev)"], ascending=[True, False])
    t1.loc["TOTAL"] = ["—", t1["Train (dev)"].sum(), t1["Test"].sum()]
    t1.index.name = "Class"
    R.table(t1, "table1_dataset", "PlantDoc after integrity check, de-duplication and train/test leakage removal.")
    clean_stats = json.loads((cfg.meta_dir / "cleaning_stats.json").read_text())
    print("cleaning statistics:", clean_stats, f"| imbalance ratio {cnt.max() / max(cnt.min(), 1):.1f} | crops {len(crops)}")

    # ---------------- Table 2: setup
    t2 = pd.DataFrame({"Value": {
        "Protocol": f"{cfg.n_folds}-fold stratified CV on the official train split; every selection on OOF predictions; official test split used once",
        "Pre-processing": f"NL-means denoising (h={cfg.denoise_h}) + CLAHE (LAB L-channel); long side ≤ {cfg.cache_max_side}px",
        "Backbones": "; ".join(f"{b}: {s.get('name', 'Faster R-CNN v2 ResNet50-FPN (COCO)')} @ {s['img']}px, {s['epochs']} ep, freeze {s['freeze_frac']:.0%}" for b, s in cfg.backbones.items()),
        "Proposed heads": f"CBAM attention; disease head + auxiliary crop head (λ={cfg.crop_loss_w})",
        "Crop-aware label smoothing": f"ε={cfg.label_smooth}, {cfg.hier_smooth_frac:.0%} of ε to same-crop classes",
        "Hierarchical inference": "p(c|x) ∝ p(c|x)·p(crop(c)|x)^β, β per backbone on OOF log-loss: " + ", ".join(f"{b}={v}" for b, v in ens["BETA"].items()),
        "Augmentation": "RandomResizedCrop, flips, rotation, colour jitter, random erasing, MixUp/CutMix (p=0.5)",
        "Optimisation": f"AdamW (wd {cfg.wd}), layer-group LRs, One-Cycle; EMA {cfg.ema_decay}; sqrt inverse-frequency class weights",
        "Ensembling": "equal / GWO-weighted (OOF log-loss) / LR stacking — chosen by OOF macro-F1",
        "Calibration": f"temperature scaling on OOF (T={ens['T']:.3f})",
        "TTA": " + ".join(cfg.tta_views),
        "Hardware": f"{cfg.device.upper()} ({cfg.profile} profile), torch threads {torch.get_num_threads()}"}})
    t2.index.name = "Setting"
    R.table(t2, "table2_setup", "Experimental setup.")

    # ---------------- Table 3: complexity
    t3 = complexity(cfg, n_cls, len(crops))
    t3.index.name = "Backbone"
    R.table(t3, "table3_complexity", "Model complexity (single fold model, batch 1).")

    # ---------------- Table 4: main results
    rows = {}
    for k, v in S.items():
        oa, of = acc_f1(y_dev, v["oof"])
        rows[k] = {"CV acc (OOF)": oa, "CV macro-F1 (OOF)": of, **full_metrics(y_test, v["test"], n_cls, cfg.n_boot)}
    t4 = pd.DataFrame(rows).T; t4.index.name = "Model"
    R.table(t4, "table4_main_results", "Official PlantDoc test split. 95% CIs: Wilson (accuracy), bootstrap (macro-F1).")

    # ---------------- Table 5: per-fold variability
    fr = []
    for bb in BB:
        for k in range(cfg.n_folds):
            vi = np.where(dev.fold.values == k)[0]
            oa, of = acc_f1(y_dev[vi], S[bb]["oof"][vi])
            ta, tf = acc_f1(y_test, ens["test_folds"][bb][k])
            fr.append({"Backbone": bb, "Fold": k, "Held-out acc": oa, "Held-out F1": of, "Test acc (fold model)": ta, "Test F1 (fold model)": tf})
    fr = pd.DataFrame(fr)
    agg = fr.groupby("Backbone").agg(["mean", "std"])
    t5 = pd.DataFrame({c: agg[(c, "mean")].map("{:.4f}".format) + " ± " + agg[(c, "std")].map("{:.4f}".format)
                       for c in ["Held-out acc", "Held-out F1", "Test acc (fold model)", "Test F1 (fold model)"]})
    fr.to_csv(cfg.tab_dir / "table5_per_fold_long.csv", index=False)
    R.table(t5, "table5_per_fold", "Variability across folds (mean ± std). Held-out acc uses the CBAM+crop-consistent posterior.")

    # ---------------- Table 6: ablation (primary backbone)
    pb, ab = cfg.primary, []
    def ab_row(name, oof, tst):
        e, s_, ca = _err_profile(y_test, tst.argmax(1), crop_of)
        oa, of = acc_f1(y_dev, oof); ta, tf = acc_f1(y_test, tst)
        lo, hi = wilson(int((tst.argmax(1) == y_test).sum()), len(y_test))
        return {"Configuration": name, "CV acc": oa, "CV macro-F1": of, "Test acc": ta, "Test acc 95% CI": f"[{lo:.3f}, {hi:.3f}]",
                "Test macro-F1": tf, "Crop-level acc": ca, "Within-crop share of errors": s_ / max(e, 1), "ECE": ece(y_test, tst)}
    labels = {"baseline": "Backbone + CBAM (uniform LS)", "crophead": "+ auxiliary crop head",
              "no_cbam": "Proposed without CBAM"}
    for v in cfg.ablation_variants:
        r = load_cv(cfg, v, pb, df, n_cls)
        if r is not None:
            ab.append(ab_row(labels.get(v, v), r["oof_cls"], r["test_cls"]))
    rf = load_cv(cfg, "full", pb, df, n_cls)
    ab.append(ab_row("+ crop head + crop-aware LS", rf["oof_cls"], rf["test_cls"]))
    ab.append(ab_row(f"+ hierarchical inference (β={ens['BETA'][pb]}) = proposed", S[pb]["oof"], S[pb]["test"]))
    t6 = pd.DataFrame(ab).set_index("Configuration")
    R.table(t6, "table6_ablation", f"Ablation on {pb} ({cfg.n_folds}-fold CV + official test).")
    if len(ab) < 4:
        print("  NOTE: run `python main.py ablation` to fill in the baseline rows.")

    # ---------------- Table 7: significance
    t7 = []
    for k in S:
        if k in (FIN, ens["final"]):
            continue
        n01, n10, p = mcnemar(y_test, pred_fin, S[k]["test"].argmax(1))
        t7.append({"Final vs.": k, "Final right / other wrong": n01, "Final wrong / other right": n10, "p-value": p,
                   "Significant (α=0.05)": "yes" if p < 0.05 else "no"})
    rb = load_cv(cfg, "baseline", pb, df, n_cls)
    if rb is not None:
        n01, n10, p = mcnemar(y_test, pred_fin, rb["test_cls"].argmax(1))
        t7.append({"Final vs.": f"{pb} baseline (ablation)", "Final right / other wrong": n01, "Final wrong / other right": n10,
                   "p-value": p, "Significant (α=0.05)": "yes" if p < 0.05 else "no"})
    if t7:
        R.table(pd.DataFrame(t7).set_index("Final vs."), "table7_mcnemar", f"McNemar exact tests ({FIN}).")

    # ---------------- Table 8: per class
    P_c, R_c, F_c, S_c = precision_recall_fscore_support(y_test, pred_fin, labels=list(range(n_cls)), zero_division=0)
    t8 = pd.DataFrame({"Precision": P_c, "Recall": R_c, "F1": F_c, "Test n": S_c, "Train n": cnt}, index=classes).sort_values("F1")
    t8.index.name = "Class"
    R.table(t8, "table8_per_class", "Per-class test results of the final model.")

    # ---------------- Table 9: errors
    cm = confusion_matrix(y_test, pred_fin, labels=list(range(n_cls)))
    e, s_, ca = _err_profile(y_test, pred_fin, crop_of)
    t9 = pd.DataFrame({"Count": [int(e), int(s_), int(e - s_)], "Share": [1.0, s_ / max(e, 1), (e - s_) / max(e, 1)]},
                      index=["All errors", "Right crop, wrong disease/health state", "Wrong crop"])
    t9.index.name = "Error type"
    R.table(t9, "table9_error_types", f"Error decomposition (crop-level accuracy {ca:.4f}).")
    off = cm.copy(); np.fill_diagonal(off, 0)
    tc = sorted(((off[i, j], classes[i], classes[j]) for i in range(n_cls) for j in range(n_cls) if off[i, j]), reverse=True)[:10]
    R.table(pd.DataFrame(tc, columns=["Count", "True", "Predicted"]).set_index("Count"), "table9b_top_confusions", "Most frequent confusions.")

    # ---------------- Table 10: robustness
    if rob is not None and len(rob):
        rob = rob.copy(); rob["severity"] = rob.severity.astype(int)
        clean = rob[rob.corruption == "clean"].set_index("model").accuracy
        cor = rob[rob.corruption != "clean"]
        t10 = cor.pivot_table(index="model", columns="corruption", values="accuracy", aggfunc="mean")
        t10.insert(0, "Clean", clean)
        t10["mCA"] = cor.groupby("model").accuracy.mean()
        t10["Relative robustness (mCA/clean)"] = t10["mCA"] / t10["Clean"]
        R.table(t10, "table10_robustness", f"Accuracy under field corruptions (mean over severities {cfg.severities}; single-view inference).")

    # ---------------- Table 11: reference paper subsets
    t11 = []
    for crop, ref in {"corn": 0.60, "potato": 0.71}.items():
        idx = [i for i, c in enumerate(classes) if c.lower().startswith(crop)]
        m = np.isin(y_test, idx)
        if len(idx) >= 2 and m.any():
            pr = np.array(idx)[P_fin[m][:, idx].argmax(1)]
            k = int((pr == y_test[m]).sum()); lo, hi = wilson(k, int(m.sum()))
            t11.append({"Subset": f"{crop.capitalize()} ({len(idx)} classes)", "Test n": int(m.sum()), "Ours": k / m.sum(),
                        "Ours 95% CI": f"[{lo:.3f}, {hi:.3f}]", "Mahapatra et al. 2026": ref})
    if t11:
        R.table(pd.DataFrame(t11).set_index("Subset"), "table11_reference_paper",
                "Comparison with Mahapatra et al. (2026) on PlantDoc subsets (different protocols: indicative only).")

    # ---------------- Table 12: literature
    best_single = max(BB, key=lambda b: accuracy_score(y_test, S[b]["test"].argmax(1)))
    t12 = pd.DataFrame([
        ["Singh et al. 2020", "VGG16, ImageNet+PlantVillage", "Uncropped PlantDoc, 80/20", "0.2973", "0.28"],
        ["Singh et al. 2020", "InceptionResNetV2, ImageNet+PlantVillage", "Cropped leaves (easier task), 80/20", "0.7053", "0.70"],
        ["Mahapatra et al. 2026", "Attention CNN", "Corn 3-cls / potato 2-cls, 35/15/50", "0.60 / 0.71", "—"],
        ["Sonavane 2026 (arXiv:2601.11612)", "Hierarchical ViT + SimCLR", "27 classes, split not verified", "0.871", "—"],
        ["This work", f"Best single ({best_single})", "Official test split", f"{accuracy_score(y_test, S[best_single]['test'].argmax(1)):.4f}",
         f"{f1_score(y_test, S[best_single]['test'].argmax(1), average='macro'):.4f}"],
        ["This work", f"Final: {FIN}", "Official test split", f"{accuracy_score(y_test, pred_fin):.4f}", f"{f1_score(y_test, pred_fin, average='macro'):.4f}"],
    ], columns=["Study", "Method", "Data / protocol", "Accuracy", "Macro-F1"]).set_index("Study")
    R.table(t12, "table12_literature", "Published PlantDoc classification results (protocols differ; not a controlled comparison).")

    # ======================================================================= FIGURES
    print("\nFIGURES")
    # 1 class distribution
    fig, ax = plt.subplots(figsize=(14, 5))
    t1.drop("TOTAL")[["Train (dev)", "Test"]].plot.bar(ax=ax, width=0.85, color=["#4c72b0", "#dd8452"])
    ax.set_ylabel("Images"); ax.set_xlabel(""); ax.set_title("Class distribution"); plt.xticks(rotation=80, fontsize=8)
    R.fig("fig01_class_distribution")

    # 2 learning curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    for bb in BB:
        h = ens["hist"][bb].groupby("epoch")[["train_loss", "val_acc", "val_f1"]].agg(["mean", "std"])
        for ax, col in zip(axes, ["train_loss", "val_acc", "val_f1"]):
            mu, sd = h[(col, "mean")], h[(col, "std")].fillna(0)
            ax.plot(h.index, mu, label=bb); ax.fill_between(h.index, mu - sd, mu + sd, alpha=0.2)
    for ax, t in zip(axes, ["training loss", "held-out accuracy", "held-out macro-F1"]):
        ax.set_title(t); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8); fig.suptitle("Learning curves (mean ± std over folds)")
    R.fig("fig02_learning_curves")

    # 3 forest plot
    names = list(t4.index)
    a = t4["Accuracy"].astype(float).values; aci = np.array([[float(v) for v in s.strip("[]").split(",")] for s in t4["Acc 95% CI"]])
    f = t4["Macro-F1"].astype(float).values; fci = np.array([[float(v) for v in s.strip("[]").split(",")] for s in t4["F1 95% CI"]])
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.5)); yy = np.arange(len(names))
    ax.errorbar(a, yy + 0.12, xerr=[a - aci[:, 0], aci[:, 1] - a], fmt="o", capsize=3, label="Accuracy")
    ax.errorbar(f, yy - 0.12, xerr=[f - fci[:, 0], fci[:, 1] - f], fmt="s", capsize=3, label="Macro-F1")
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis(); ax.grid(axis="x", alpha=0.3); ax.legend()
    ax.set_title("Test performance with 95% confidence intervals"); R.fig("fig03_forest_plot")

    # 4 confusion matrix
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt.figure(figsize=(15, 12.5))
    sns.heatmap(cmn, xticklabels=classes, yticklabels=classes, cmap="Blues", vmin=0, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 6}, cbar_kws={"label": "recall"})
    plt.title(f"Normalised confusion matrix — {FIN}"); plt.xlabel("Predicted"); plt.ylabel("True")
    plt.xticks(rotation=85, fontsize=7); plt.yticks(fontsize=7); R.fig("fig04_confusion_matrix")

    # 5 per class
    fig, axes = plt.subplots(1, 2, figsize=(17, 7), gridspec_kw={"width_ratios": [1.3, 1]})
    t8["F1"].plot.barh(ax=axes[0], color=plt.cm.RdYlGn(t8["F1"].values)); axes[0].tick_params(axis="y", labelsize=7)
    axes[0].set_title("Per-class F1 (test)")
    axes[1].scatter(t8["Train n"], t8["F1"], s=20 + 6 * t8["Test n"], alpha=0.7)
    for c, r in t8.iterrows():
        if r.F1 < 0.6:
            axes[1].annotate(c, (r["Train n"], r.F1), fontsize=7)
    axes[1].set_xlabel("training images"); axes[1].set_ylabel("test F1"); axes[1].grid(alpha=0.3)
    axes[1].set_title("F1 vs. training size (marker ∝ test support)"); R.fig("fig05_per_class")

    # 6 ROC / PR
    Yb = label_binarize(y_test, classes=list(range(n_cls)))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for k, v in S.items():
        if k == ens["final"]:
            continue
        fpr, tpr, _ = roc_curve(Yb.ravel(), v["test"].ravel())
        axes[0].plot(fpr, tpr, label=f"{k} (AUC {auc(fpr, tpr):.3f})")
        pr_, rc_, _ = precision_recall_curve(Yb.ravel(), v["test"].ravel())
        axes[1].plot(rc_, pr_, label=f"{k} (AP {average_precision_score(Yb.ravel(), v['test'].ravel()):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8); axes[0].set_title("ROC (micro-average)"); axes[1].set_title("Precision–recall (micro-average)")
    for ax_ in axes: ax_.legend(fontsize=7); ax_.grid(alpha=0.3)
    R.fig("fig06_roc_pr")

    # 7 calibration
    def rel(ax, p, title):
        conf, corr = p.max(1), p.argmax(1) == y_test; edges = np.linspace(0, 1, 11); mids, accs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.any(): mids.append(conf[m].mean()); accs.append(corr[m].mean())
        ax.bar(mids, accs, width=0.09, alpha=0.7, edgecolor="k"); ax.plot([0, 1], [0, 1], "r--")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
        ax.set_title(f"{title}\nECE = {ece(y_test, p):.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    rel(axes[0], S[ens["final"]]["test"], "before temperature scaling"); rel(axes[1], P_fin, f"after (T={ens['T']:.2f})")
    R.fig("fig07_calibration")

    # 8 beta sweep (hierarchical inference)
    if ens["beta_curves"]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for bb, cur in ens["beta_curves"].items():
            b, l, f1 = zip(*cur)
            axes[0].plot(b, l, marker="o", label=bb); axes[1].plot(b, f1, marker="o", label=bb)
        axes[0].set_title("OOF log-loss vs. β"); axes[1].set_title("OOF macro-F1 vs. β")
        for ax_ in axes: ax_.set_xlabel("β (weight of crop posterior)"); ax_.grid(alpha=0.3); ax_.legend(fontsize=8)
        R.fig("fig08_hierarchical_beta")

    # 9 GWO convergence
    if ens["gwo_curve"]:
        plt.figure(figsize=(6, 3)); plt.plot(ens["gwo_curve"], marker="o", ms=3)
        plt.title("GWO convergence (OOF log-loss of ensemble)"); plt.xlabel("iteration"); plt.ylabel("log-loss"); plt.grid(alpha=0.3)
        R.fig("fig09_gwo_convergence")

    # 10 ablation bars
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(t6) + 1.5))
    t6[["Test acc", "Test macro-F1", "Within-crop share of errors"]].plot.barh(ax=ax)
    ax.invert_yaxis(); ax.grid(axis="x", alpha=0.3); ax.set_title(f"Ablation ({pb})"); R.fig("fig10_ablation")

    # 11/12 robustness
    if rob is not None and len(rob):
        cor = rob[rob.corruption != "clean"]
        models_ = cor.model.unique()
        cs = cfg.corruptions
        ncol = 3; nrow = math.ceil(len(cs) / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.6 * nrow), squeeze=False)
        for ax, c in zip(axes.ravel(), cs):
            for m in models_:
                d = cor[(cor.corruption == c) & (cor.model == m)].sort_values("severity")
                d = pd.concat([pd.DataFrame({"severity": [0], "accuracy": [clean[m]]}), d[["severity", "accuracy"]]])
                ax.plot(d.severity, d.accuracy, marker="o", label=m, lw=2 if m.startswith("Final") else 1)
            ax.set_title(c); ax.set_xlabel("severity (0 = clean)"); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
        for ax in axes.ravel()[len(cs):]:
            ax.axis("off")
        axes[0, 0].legend(fontsize=7); fig.suptitle("Accuracy under field corruptions"); plt.tight_layout()
        R.fig("fig11_robustness_curves")
        plt.figure(figsize=(10, 0.6 * len(models_) + 2))
        sns.heatmap(t10.drop(columns=["Relative robustness (mCA/clean)"]), annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1)
        plt.title("Robustness heatmap (accuracy)"); R.fig("fig12_robustness_heatmap")

    # 13 t-SNE + 14 Grad-CAM (primary backbone, fold-0 model)
    spec = cfg.backbones[pb]
    m = load_fold_model(cfg, "full", pb, 0, n_cls, len(crops))
    E = []
    with torch.no_grad():
        for x, _ in loader(cfg, test, spec["img"], 32, False):
            with autocast(cfg):
                E.append(m.embed(x.to(cfg.device)).float().cpu())
    E = torch.cat(E).numpy()
    Z = TSNE(2, perplexity=min(30, max(5, (len(E) - 1) // 3)), init="pca", random_state=cfg.seed).fit_transform(E)
    pal = sns.color_palette("tab20", 20) + sns.color_palette("tab20b", 20)
    plt.figure(figsize=(12, 9))
    for i, c in enumerate(classes):
        mm = y_test == i
        if mm.any():
            plt.scatter(Z[mm, 0], Z[mm, 1], s=22, color=pal[i % 40], label=c)
    wrong = pred_fin != y_test
    plt.scatter(Z[wrong, 0], Z[wrong, 1], s=70, facecolors="none", edgecolors="k", lw=0.8, label="misclassified")
    plt.legend(fontsize=6, ncol=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.title(f"t-SNE of test embeddings ({pb}, fold 0)"); R.fig("fig13_tsne")

    def grad_cam(x, cls):
        acts, grads = {}, {}
        h1 = m.encoder.attn.register_forward_hook(lambda mod, i, o: acts.__setitem__("a", o))
        h2 = m.encoder.attn.register_full_backward_hook(lambda mod, gi, go: grads.__setitem__("g", go[0]))
        m.zero_grad(); lc, _ = m(x); lc[0, cls].backward(); h1.remove(); h2.remove()
        cam = F.relu((grads["g"].mean((2, 3), keepdim=True) * acts["a"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        return ((cam - cam.min()) / (cam.max() - cam.min() + 1e-8)).detach().cpu().numpy()

    if spec["kind"] == "timm":
        rng = np.random.default_rng(0)
        pick = list(rng.permutation(np.where(~wrong)[0])[:4]) + list(rng.permutation(np.where(wrong)[0])[:4])
        tfm = make_tfms(spec["img"], False)
        fig, axes = plt.subplots(2, len(pick), figsize=(2.6 * len(pick), 5.6), squeeze=False)
        for j, i in enumerate(pick):
            r = test.iloc[i]; img = Image.open(r.cpath).convert("RGB")
            x = tfm(img).unsqueeze(0).to(cfg.device).requires_grad_(True)
            cam = grad_cam(x, int(pred_fin[i]))
            show = np.array(img.resize((spec["img"], spec["img"])))
            axes[0, j].imshow(show); axes[0, j].set_title("true: " + r.label[:20], fontsize=7)
            axes[1, j].imshow(show); axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
            axes[1, j].set_title("pred: " + classes[pred_fin[i]][:20], fontsize=7, color="green" if pred_fin[i] == r.y else "red")
        for ax in axes.ravel(): ax.axis("off")
        fig.suptitle(f"Grad-CAM ({pb}) — left: correct, right: misclassified"); R.fig("fig14_gradcam")

    summary = {"final_model": FIN, "test_accuracy": float(accuracy_score(y_test, pred_fin)),
               "test_accuracy_95ci": wilson(int((pred_fin == y_test).sum()), len(y_test)),
               "test_macro_f1": float(f1_score(y_test, pred_fin, average="macro")),
               "crop_level_accuracy": float(ca), "within_crop_error_share": float(s_ / max(e, 1)),
               "beta": ens["BETA"], "gwo_weights": dict(zip(BB, map(float, ens["gwo_w"]))), "temperature": float(ens["T"])}
    (cfg.paper_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\nSUMMARY\n" + json.dumps(summary, indent=2, default=str))
    print(f"\nTables  -> {cfg.tab_dir}\nFigures -> {cfg.fig_dir}")
