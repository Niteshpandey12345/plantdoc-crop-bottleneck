"""All decisions here use out-of-fold (OOF) predictions only; the test set is never used for selection."""
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from engine import load_cv
from stats import (acc_f1, apply_temperature, fit_temperature, gwo, hier_combine, nll, normalize, weighted)


def _stack_X(plist):
    return np.log(np.clip(np.hstack(plist), 1e-8, 1))


def build_ensemble(cfg, df, classes, crop_of):
    n_cls = len(classes)
    y_dev = df.loc[df.src == "train", "y"].values
    R = {}
    for bb in cfg.backbones:
        r = load_cv(cfg, "full", bb, df, n_cls)
        if r is None:
            raise RuntimeError(f"Training of {bb} is incomplete — run `python main.py train` first.")
        R[bb] = r

    # 1) hierarchical inference: β per backbone, chosen on OOF log-loss
    BETA, beta_curves = {}, {}
    for bb, r in R.items():
        if r["has_crop"]:
            curve = []
            for b in cfg.betas:
                p = hier_combine(r["oof_cls"], r["oof_crop"], crop_of, b)
                curve.append((b, nll(y_dev, p, n_cls), acc_f1(y_dev, p)[1]))
            beta_curves[bb] = curve
            BETA[bb] = min(curve, key=lambda t: t[1])[0]
        else:
            BETA[bb] = 0.0
        r["oof"] = hier_combine(r["oof_cls"], r["oof_crop"], crop_of, BETA[bb])
        r["test"] = hier_combine(r["test_cls"], r["test_crop"], crop_of, BETA[bb])
        print(f"{bb}: β* = {BETA[bb]}")

    BB = list(R)
    oof_list, test_list = [R[b]["oof"] for b in BB], [R[b]["test"] for b in BB]
    STRAT = {bb: dict(oof=R[bb]["oof"], test=R[bb]["test"]) for bb in BB}
    gwo_w, gwo_curve, stacker = np.ones(len(BB)) / len(BB), [], None

    if len(BB) > 1:
        STRAT["Ensemble: equal weights"] = dict(oof=weighted(oof_list, np.ones(len(BB))), test=weighted(test_list, np.ones(len(BB))))

        pos, fit, gwo_curve = gwo(lambda w: nll(y_dev, weighted(oof_list, w), n_cls), len(BB), cfg.gwo_wolves, cfg.gwo_iters, cfg.seed)
        gwo_w = pos / pos.sum()
        print("GWO weights:", dict(zip(BB, gwo_w.round(3))), f"| OOF NLL {fit:.4f}")
        STRAT["Ensemble: GWO weights"] = dict(oof=weighted(oof_list, gwo_w), test=weighted(test_list, gwo_w))

        inner = StratifiedKFold(5, shuffle=True, random_state=cfg.seed + 1)
        best = (-1, None, None)
        for C in (0.01, 0.03, 0.1, 0.3, 1.0):
            po = cross_val_predict(LogisticRegression(C=C, max_iter=3000), _stack_X(oof_list), y_dev, cv=inner, method="predict_proba")
            s = f1_score(y_dev, po.argmax(1), average="macro")
            if s > best[0]:
                best = (s, C, po)
        stacker = LogisticRegression(C=best[1], max_iter=3000).fit(_stack_X(oof_list), y_dev)
        STRAT["Ensemble: LR stacking"] = dict(oof=normalize(best[2]), test=normalize(stacker.predict_proba(_stack_X(test_list))))

    sel = {k: acc_f1(y_dev, v["oof"]) for k, v in STRAT.items()}
    final = max(sel, key=lambda k: sel[k][1])
    for k, (a, f) in sorted(sel.items(), key=lambda kv: -kv[1][1]):
        print(f"  OOF  {k:28s} acc {a:.4f}  macro-F1 {f:.4f}")
    print("final model (chosen on OOF macro-F1, test unseen):", final)

    T = fit_temperature(y_dev, STRAT[final]["oof"], n_cls)
    final_T = final + " (+T)"
    STRAT[final_T] = dict(oof=apply_temperature(STRAT[final]["oof"], T), test=apply_temperature(STRAT[final]["test"], T))
    print(f"temperature T = {T:.3f}")

    ens = dict(BB=BB, BETA=BETA, beta_curves=beta_curves, gwo_w=gwo_w, gwo_curve=gwo_curve, stacker=stacker,
               final=final, final_T=final_T, T=T, STRAT=STRAT,
               hist={bb: R[bb]["hist"] for bb in BB},
               test_folds={bb: R[bb]["test_cls_folds"] for bb in BB})
    joblib.dump(ens, cfg.paper_dir.parent / "ensemble.joblib")
    return ens


def combine_final(ens, per_bb):
    """per_bb: {backbone: crop-consistent probabilities} -> calibrated final probabilities (same rule as on test)."""
    plist = [normalize(per_bb[b]) for b in ens["BB"]]
    f = ens["final"]
    if f in ens["BB"]:
        p = plist[ens["BB"].index(f)]
    elif f == "Ensemble: equal weights":
        p = weighted(plist, np.ones(len(plist)))
    elif f == "Ensemble: GWO weights":
        p = weighted(plist, ens["gwo_w"])
    else:
        p = normalize(ens["stacker"].predict_proba(_stack_X(plist)))
    return apply_temperature(p, ens["T"])


def load_ensemble(cfg):
    return joblib.load(cfg.paper_dir.parent / "ensemble.joblib")
