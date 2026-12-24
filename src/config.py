"""Central configuration. Edit DATA_ROOT if your dataset lives somewhere else."""
import json
import os
from pathlib import Path

import torch

# ----------------------------------------------------------------------------------------------
# 1. PATHS
# ----------------------------------------------------------------------------------------------
# Folder that contains PlantDoc (anything below it with train/ and test/ class folders is found).
# If it does not exist, the dataset is downloaded with kagglehub ("nirmalsankalana/plantdoc-dataset").
DATA_ROOT = os.environ.get("PLANTDOC_DATA", str(Path(__file__).resolve().parents[1] / "data" / "PlantDoc"))
KAGGLE_DATASET = "nirmalsankalana/plantdoc-dataset"
OUT_DIR = Path(os.environ.get("PLANTDOC_OUT", Path(__file__).resolve().parents[1] / "outputs"))

# ----------------------------------------------------------------------------------------------
# 2. HARDWARE PROFILES  (chosen automatically: "gpu" if CUDA is available, else "cpu")
# ----------------------------------------------------------------------------------------------
# kind "timm": timm backbone + CBAM;  kind "fpn": ResNet50-FPN-v2 backbone of a COCO Faster R-CNN v2
# freeze_frac: fraction of the earliest backbone parameter tensors that stay frozen (saves CPU time)
CPU_BACKBONES = {
    "ConvNeXt-N": dict(kind="timm", name="convnext_nano.in12k_ft_in1k", img=224, bs=32, epochs=15,
                       lr_bb=2e-4, freeze_frac=0.25),
    "EffNet-B0": dict(kind="timm", name="efficientnet_b0.ra_in1k", img=224, bs=32, epochs=15,
                      lr_bb=3e-4, freeze_frac=0.25),
}
GPU_BACKBONES = {
    "ConvNeXt-S": dict(kind="timm", name="convnext_small.fb_in22k_ft_in1k_384", img=384, bs=16, epochs=20,
                       lr_bb=1e-4, freeze_frac=0.0),
    "EffNetV2-S": dict(kind="timm", name="tf_efficientnetv2_s.in21k_ft_in1k", img=384, bs=16, epochs=20,
                       lr_bb=2e-4, freeze_frac=0.0),
    "FRCNN-R50-FPN": dict(kind="fpn", img=384, bs=12, epochs=20, lr_bb=1e-4, freeze_frac=0.0),
}
# Optional: add the detection-pretrained FPN backbone on CPU as well (≈2x the cost of ConvNeXt-N):
# CPU_BACKBONES["FRCNN-R50-FPN"] = dict(kind="fpn", img=224, bs=16, epochs=12, lr_bb=1e-4, freeze_frac=0.3)

# ----------------------------------------------------------------------------------------------
# 3. METHOD VARIANTS  ("full" = proposed model; the others are trained by `python main.py ablation`)
# ----------------------------------------------------------------------------------------------
VARIANTS = {
    "full":     dict(use_cbam=True,  use_crop_head=True,  hier_smooth=True),   # proposed
    "baseline": dict(use_cbam=True,  use_crop_head=False, hier_smooth=False),  # plain CE + uniform LS
    "crophead": dict(use_cbam=True,  use_crop_head=True,  hier_smooth=False),  # + auxiliary crop head
    "no_cbam":  dict(use_cbam=False, use_crop_head=True,  hier_smooth=True),   # attention removed
}
ABLATION_VARIANTS = ["baseline", "crophead"]      # add "no_cbam" if you have the time budget

# ----------------------------------------------------------------------------------------------
# 3b. EXTENDED EXPERIMENTS (python src/main.py rev-...; see docs/RUNNING.md)
# ----------------------------------------------------------------------------------------------
# Reference architectures trained with the identical protocol (variant "baseline": CBAM, uniform label smoothing)
REV_BASELINES = {
    "ResNet-50": dict(kind="timm", name="resnet50.a1_in1k", img=384, bs=16, epochs=20, lr_bb=2e-4, freeze_frac=0.0),
    "ViT-B/16": dict(kind="timm", name="vit_base_patch16_224.augreg2_in21k_ft_in1k", img=224, bs=32, epochs=20, lr_bb=5e-5, freeze_frac=0.0),
}
# External datasets. If a folder does not exist it is downloaded automatically.
PLANTVILLAGE_DIR = os.environ.get("PLANTVILLAGE_DATA", str(Path(__file__).resolve().parents[1] / "data" / "PlantVillage"))
PLANTVILLAGE_KAGGLE = "abdallahalidev/plantvillage-dataset"          # kagglehub, ~2 GB
PP2021_DIR = os.environ.get("PP2021_DATA", str(Path(__file__).resolve().parents[1] / "data" / "plant-pathology-2021-fgvc8"))
PP2021_HF = "timm/plant-pathology-2021"                              # streamed if PP2021_DIR has no train.csv
PV_PER_CLASS = 100        # PlantVillage images per mapped class (zero-shot test)
PP_PER_CLASS = 300        # Plant Pathology 2021 single-label images per class (300 keeps the download to ~4-5 GB)
PP_EPOCHS = 12            # epochs for the protocol re-run on Plant Pathology 2021

# Corruptions for the robustness benchmark (applied to the raw image, before our preprocessing)
CORRUPTIONS = ["gaussian_noise", "gaussian_blur", "motion_blur", "jpeg", "brightness",
               "low_light", "contrast", "occlusion", "rotation"]


class Config:
    def __init__(self, profile="auto", smoke=False):
        cuda = torch.cuda.is_available()
        self.profile = ("gpu" if cuda else "cpu") if profile == "auto" else profile
        self.device = "cuda" if cuda else "cpu"
        gpu = self.profile == "gpu"

        self.data_root = DATA_ROOT
        self.kaggle_dataset = KAGGLE_DATASET
        self.out_dir = OUT_DIR
        self.seed = 42
        self.pretrained = os.environ.get("PLANTDOC_PRETRAINED", "1") == "1"   # ImageNet / COCO weights (downloaded once, then cached)

        # data
        self.cache_max_side = 512 if gpu else 384
        self.denoise, self.denoise_h, self.clahe = True, 5, True
        self.min_per_class = 5
        self.test_frac = 0.15                    # only if the dataset has no test folder
        self.n_folds = 5 if gpu else 3

        # models / training
        self.backbones = {k: dict(v) for k, v in (GPU_BACKBONES if gpu else CPU_BACKBONES).items()}
        self.primary = next(iter(self.backbones))    # backbone used for ablations, t-SNE, Grad-CAM
        self.lr_head = 1e-3
        self.wd = 0.05
        self.label_smooth = 0.1
        self.hier_smooth_frac = 0.5                  # share of smoothing mass given to same-crop classes
        self.crop_loss_w = 0.3
        self.mix_prob = 0.5
        self.ema_decay = 0.998 if gpu else 0.99      # fewer optimizer steps on CPU -> shorter EMA horizon
        self.tta_views = ("orig", "hflip", "vflip") if gpu else ("orig", "hflip")
        self.multi_gpu = gpu and torch.cuda.device_count() > 1
        self.amp = cuda

        n_cpu = os.cpu_count() or 4
        self.torch_threads = max(1, n_cpu - (1 if n_cpu > 4 else 0))
        self.num_workers = min(4, max(0, n_cpu // 4)) if not gpu else min(4, n_cpu)

        # ensemble / statistics / robustness
        self.gwo_wolves, self.gwo_iters = 15, 40
        self.n_boot = 2000
        self.betas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
        self.corruptions = list(CORRUPTIONS)
        self.severities = [1, 2, 3, 4, 5] if gpu else [1, 3, 5]
        self.variants = VARIANTS
        self.ablation_variants = list(ABLATION_VARIANTS)

        self.smoke = smoke
        if smoke:   # tiny end-to-end check
            self.n_folds = 2
            for s in self.backbones.values():
                s.update(img=96, epochs=1, bs=8)
            self.gwo_wolves, self.gwo_iters, self.n_boot = 4, 3, 50
            self.severities = [3]
            self.corruptions = ["gaussian_noise", "occlusion"]

        # output folders
        self.cache_dir = self.out_dir / "cache"
        self.meta_dir = self.out_dir / "meta"
        self.run_dir = self.out_dir / "runs"
        self.paper_dir = self.out_dir / "paper"
        self.fig_dir = self.paper_dir / "figures"
        self.tab_dir = self.paper_dir / "tables"
        for d in (self.cache_dir, self.meta_dir, self.run_dir, self.fig_dir, self.tab_dir):
            d.mkdir(parents=True, exist_ok=True)

    def to_json(self):
        d = {k: (str(v) if isinstance(v, Path) else v) for k, v in self.__dict__.items()}
        return json.dumps(d, indent=2, default=str)
