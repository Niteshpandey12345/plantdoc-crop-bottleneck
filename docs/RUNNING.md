# Reproducing every result

All commands are run from the repository root. Every stage is **resumable**: if it is interrupted (power loss, Ctrl+C), run the same command again and finished folds or conditions are skipped. Outputs go to `outputs/` (ignored by git).

## 1. Install

```bash
python -m venv .venv
source .venv/bin/activate            # Windows (PowerShell): .venv\Scripts\activate
pip install -r requirements.txt
```

* Python 3.10–3.12.
* **NVIDIA GPU:** install the CUDA build of `torch`/`torchvision` first (command from <https://pytorch.org/get-started/locally/>); the GPU profile is then selected automatically. Without a GPU a lighter CPU profile (ConvNeXt-N, EfficientNet-B0, 224 px) is used.
* Windows: if PowerShell blocks `activate`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## 2. Data

Put PlantDoc in `data/PlantDoc/` (any layout with `train/` and `test/` class folders), or let `prepare` download it with `kagglehub` (needs a Kaggle account and `kaggle.json`). Other locations can be set with the environment variables `PLANTDOC_DATA`, `PLANTVILLAGE_DATA` and `PP2021_DATA`. See [`../data/README.md`](../data/README.md).

## 3. Main pipeline

```bash
python src/main.py prepare      # audit, clean, remove train–test leaks, cache denoised images, make folds
python src/main.py benchmark    # times a few training steps and prints the expected total run time
python src/main.py all          # train -> ablation -> ensemble -> robustness -> report
```

| Command | What it does |
|---|---|
| `python src/main.py train` | 5-fold cross-validation of every backbone with the proposed method |
| `python src/main.py ablation` | baseline variants of the primary backbone (plain, + crop head) |
| `python src/main.py ensemble` | β tuning, equal / GWO / stacking ensembles, temperature scaling, all on out-of-fold data |
| `python src/main.py robustness` | 9 corruptions × 5 severities on the test set |
| `python src/main.py report` | all tables (CSV + LaTeX) and figures |
| `python src/main.py predict --image path/to/leaf.jpg` | single-image prediction with the trained final model |
| `python src/main.py all --smoke` | a few-minute dry run with tiny settings to check the installation |

Use `all --skip-ablation` to save time and run `ablation` and `report` later.

## 4. Extended experiments

These reuse the trained models in `outputs/runs/` and write to `outputs/revision/`.

| Command | What it produces | Needs | Time (RTX 4060 laptop) |
|---|---|---|---|
| `python src/main.py rev-stats` | calibration with intervals (OOF and test), nested GWO estimate, Holm-adjusted McNemar tests, per-class metrics with intervals, error decomposition, near-duplicate audit and sensitivity | CPU | ~2 min |
| `python src/main.py rev-baselines` | ResNet-50 and ViT-B/16 with the identical protocol | GPU | ~2 h |
| `python src/main.py rev-robust` | corruption benchmark with 3-view TTA, blur and low-contrast analysis, blur-aware fine-tuning (motion blur held out) | GPU | ~1.5 h |
| `python src/main.py rev-external` | zero-shot tests on PlantVillage and Plant Pathology 2021, full protocol re-run on Plant Pathology 2021 | GPU + download | ~1–1.5 h |
| `python src/main.py rev-xai` | Grad-CAM deletion/insertion faithfulness, saliency concentration, class-pair separability in embedding space | GPU | ~20 min |
| `python src/main.py rev-seeds` | optional: ConvNeXt-S retrained with two more seeds | GPU | ~3.5 h |
| `python src/main.py rev-report` | prints every number (also saved to `outputs/revision/numbers.json`) | — | seconds |
| `python src/main.py rev-all` | all of the above except `rev-seeds`, in order | GPU | ~5 h |

**External data.** PlantVillage is downloaded with `kagglehub` (`abdallahalidev/plantvillage-dataset`, about 2 GB). For Plant Pathology 2021, a local copy of the Kaggle competition files (`train.csv`, `train_images/`) in `data/plant-pathology-2021-fgvc8/` is used if present; otherwise 300 single-label images per class are streamed from the Hugging Face mirror `timm/plant-pathology-2021`.

**Out of memory** in `rev-baselines`: lower `bs` for that model in `REV_BASELINES` in `src/config.py` (e.g. 16 → 12) and run again.

## 5. Changing settings

Everything is in `src/config.py`: backbones per hardware profile, epochs, image size, frozen fraction, number of folds, ablation variants, corruptions and severities. After changing data settings (dataset path, preprocessing, folds, `min_per_class`), delete `outputs/meta/index.csv` and `outputs/cache/` so they are rebuilt.

## 6. Method summary

1. **Leakage-free protocol.** Exact duplicates between train and test removed, near duplicates audited, stratified 5-fold cross-validation; every model, ensemble and calibration choice is made on out-of-fold predictions, and the official test split is scored once.
2. **Crop-aware learning.** Auxiliary crop head; crop-aware label smoothing (half of the smoothing mass goes to other diseases of the same crop); hierarchical inference p(c|x) ∝ p(c|x) · q(crop(c)|x)^β with β tuned on out-of-fold log-loss.
3. **Attention backbones.** CBAM on ImageNet-pretrained CNNs (ConvNeXt-S, EfficientNetV2-S, ResNet-50) and on the ResNet50-FPN backbone of a COCO Faster R-CNN v2; ViT-B/16 as a transformer reference.
4. **Ensemble and calibration.** Grey Wolf Optimizer weights on out-of-fold log-loss, compared with equal weights and logistic-regression stacking; temperature scaling.
5. **Robustness.** Nine corruptions (noise, Gaussian blur, motion blur, JPEG, brightness, low light, low contrast, occlusion, rotation) at five severities, applied to the raw photograph *before* preprocessing, with a fixed seed per image.
