"""PlantDoc: crop-aware attention ensemble — full research pipeline.

Usage (from the project folder, inside your virtual environment):
    python src/main.py prepare        # find/download data, clean, de-duplicate, cache denoised images, make folds
    python src/main.py benchmark      # time a few real training steps and estimate total run time
    python src/main.py train          # k-fold CV of every backbone (proposed model)       [resumable]
    python src/main.py ablation       # baseline variants of the primary backbone            [resumable]
    python src/main.py ensemble       # hierarchical inference, GWO / stacking, calibration (OOF only)
    python src/main.py robustness     # corruption benchmark on the test set                 [resumable]
    python src/main.py report         # all research tables and figures
    python src/main.py all            # everything above in order (add --skip-ablation to save time)
    python src/main.py predict --image "path/to/leaf.jpg"
Extended experiments (baselines, robustness, external validation, explainability; see docs/RUNNING.md):
    python src/main.py rev-stats | rev-baselines | rev-robust | rev-external | rev-xai | rev-seeds | rev-report
    python src/main.py rev-all        # rev-stats -> rev-baselines -> rev-robust -> rev-external -> rev-xai -> rev-report
Options: --smoke (tiny end-to-end check)   --profile cpu|gpu|auto
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8"); self.out = sys.stdout

    def write(self, s):
        self.out.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.out.flush(); self.f.flush()


def setup(args):
    from config import Config
    cfg = Config(args.profile, args.smoke)
    sys.stdout = Tee(cfg.out_dir / "run_log.txt")
    torch.set_num_threads(cfg.torch_threads)
    cv2.setNumThreads(0)
    print(f"\n######## {time.strftime('%Y-%m-%d %H:%M:%S')} | command: {args.command} | profile {cfg.profile} | device {cfg.device}")
    (cfg.out_dir / "config_used.json").write_text(cfg.to_json())
    return cfg


def load_data(cfg):
    from data import build_index, label_spaces
    df = build_index(cfg)
    classes, crops, crop_of = label_spaces(df)
    df["y"] = df.label.map({c: i for i, c in enumerate(classes)})
    return df, classes, crops, crop_of


def cmd_benchmark(cfg, df, classes, crops):
    from engine import estimate_time
    estimate_time(cfg, int((df.src == "train").sum()), int((df.src == "test").sum()), len(classes), len(crops))


def cmd_train(cfg, df, classes, crop_of, crops, variants, backbones):
    from engine import run_cv
    for v in variants:
        for bb in backbones:
            print(f"\n==== training variant '{v}' | backbone {bb} ====")
            run_cv(cfg, v, bb, df, classes, crop_of, len(crops))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "benchmark", "train", "ablation", "ensemble", "robustness", "report", "all", "predict",
                                       "rev-stats", "rev-baselines", "rev-robust", "rev-external", "rev-xai", "rev-seeds", "rev-report", "rev-all"])
    ap.add_argument("--profile", default="auto", choices=["auto", "cpu", "gpu"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--image", type=str)
    args = ap.parse_args()
    cfg = setup(args)
    df, classes, crops, crop_of = load_data(cfg)
    print(f"{len(classes)} classes, {len(crops)} crops | dev {int((df.src == 'train').sum())} | test {int((df.src == 'test').sum())}")
    c = args.command

    if c in ("benchmark", "all"):
        cmd_benchmark(cfg, df, classes, crops)
    if c in ("train", "all"):
        cmd_train(cfg, df, classes, crop_of, crops, ["full"], list(cfg.backbones))
    if c == "ablation" or (c == "all" and not args.skip_ablation):
        cmd_train(cfg, df, classes, crop_of, crops, cfg.ablation_variants, [cfg.primary])
    if c in ("ensemble", "all"):
        from ensemble import build_ensemble
        build_ensemble(cfg, df, classes, crop_of)
    if c in ("robustness", "all"):
        from ensemble import load_ensemble
        from robustness import run_robustness
        run_robustness(cfg, df, classes, crop_of, load_ensemble(cfg))
    if c in ("report", "all"):
        from ensemble import load_ensemble
        from report import make_report
        f_rob = cfg.paper_dir.parent / "robustness.csv"
        make_report(cfg, df, classes, crops, crop_of, load_ensemble(cfg), pd.read_csv(f_rob) if f_rob.exists() else None)
    if c == "predict":
        predict_image(cfg, args.image, classes, crops, crop_of)
    if c.startswith("rev-"):
        import revision as rv
        steps = {"rev-stats": rv.rev_stats, "rev-baselines": rv.rev_baselines, "rev-robust": rv.rev_robust,
                 "rev-external": rv.rev_external, "rev-xai": rv.rev_xai, "rev-seeds": rv.rev_seeds}
        order = ["rev-stats", "rev-baselines", "rev-robust", "rev-external", "rev-xai"] if c == "rev-all" else ([c] if c in steps else [])
        for s in order:
            t0 = time.time(); print(f"\n######## {s} ########")
            steps[s](cfg, df, classes, crops, crop_of)
            print(f"######## {s} done in {(time.time() - t0) / 60:.1f} min")
        rv.rev_report(cfg)


def predict_image(cfg, path, classes, crops, crop_of, top_k=3):
    from data import preprocess_array, read_bgr
    from ensemble import combine_final, load_ensemble
    from robustness import _probs
    from engine import load_fold_model
    from stats import hier_combine
    if not path or not Path(path).exists():
        raise SystemExit("give an existing image with --image")
    ens = load_ensemble(cfg)
    img = preprocess_array(read_bgr(path), cfg.cache_max_side, cfg.denoise, cfg.denoise_h, cfg.clahe)
    per_bb = {}
    for bb in ens["BB"]:
        models = [load_fold_model(cfg, "full", bb, k, len(classes), len(crops)) for k in range(cfg.n_folds)]
        pc, pr = _probs(cfg, models, [img], cfg.backbones[bb]["img"])
        per_bb[bb] = hier_combine(pc, pr, crop_of, ens["BETA"][bb])
    p = combine_final(ens, per_bb)[0]
    print(f"\n{path}")
    for i in p.argsort()[::-1][:top_k]:
        print(f"  {p[i]:.3f}  {classes[i]}")


if __name__ == "__main__":       # required on Windows (DataLoader / multiprocessing use 'spawn')
    main()
