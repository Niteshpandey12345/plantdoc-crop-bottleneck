<p align="center">
  <img src="assets/banner.png" alt="Crop is not the bottleneck: leakage-free, calibrated and corruption-robust plant disease classification" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/timm-ConvNeXt%20%7C%20EfficientNetV2%20%7C%20ViT-0B7285" alt="timm">
  <img src="https://img.shields.io/badge/dataset-PlantDoc%20(27%20classes)-2F9E44" alt="PlantDoc">
  <img src="https://img.shields.io/badge/license-MIT-yellow" alt="MIT license">
  <a href="https://github.com/Niteshpandey12345/plantdoc-crop-bottleneck/actions/workflows/verify.yml"><img src="https://github.com/Niteshpandey12345/plantdoc-crop-bottleneck/actions/workflows/verify.yml/badge.svg" alt="Results verified"></a>
</p>

<p align="center">
  <a href="https://niteshpandey12345.github.io/plantdoc-crop-bottleneck/"><b>Explore the interactive results</b></a> ·
  <a href="assets/demo.mp4">Watch the 1-minute video</a> ·
  <a href="#verify-the-numbers-in-10-seconds-no-gpu">Verify the numbers</a>
</p>

<p align="center"><b>Deep learning recognises the crop almost every time.<br>
What it gets wrong is telling apart two diseases of the <i>same</i> crop.</b></p>

<p align="center">
  <img src="assets/demo.gif" alt="Animated overview: live predictions with Grad-CAM, error analysis, blur stress test, benchmark and external validation" width="88%">
  <br><sub><a href="assets/demo.mp4">Watch the full 1080p video (MP4, 1 min)</a></sub>
</p>

---

## Why this project

Plant disease classifiers reach almost 100% on laboratory images (one leaf, plain background), but farmers take photos in the field. **PlantDoc** contains exactly such web photographs (27 classes, 13 crops), and published results on it are hard to compare: different splits, no error bars, and, as this project found, **training images that are byte-identical copies of test images**.

This repository gives a **clean, fully reproducible benchmark** on PlantDoc and asks four questions:

1. How well do modern models work when the evaluation is leakage-free?
2. Where do they go wrong?
3. Does telling the model *which crop* it is looking at help?
4. Do the conclusions hold under image degradation and on independent datasets?

## Interactive results

The project page lets you click through real predictions and blend each photo with its heat map, blur a photo step by step and watch the diagnosis change, compare models by any metric, hover over the confusion matrix, sort the per-class results, find the hardest disease pairs and test every corruption: **[niteshpandey12345.github.io/plantdoc-crop-bottleneck](https://niteshpandey12345.github.io/plantdoc-crop-bottleneck/)**. Every number on it is read from the files in `results/`, and a GitHub Action re-computes the headline numbers from the shipped predictions on every change (badge above).

## Live predictions

Real output of the trained ConvNeXt-S model (5 fold models × 3 test-time views) on unseen PlantDoc test photographs. Heat maps show where the model looks (Grad-CAM).

<p align="center"><img src="assets/live_predictions.png" alt="Grid of real predictions: leaf photos with Grad-CAM heat maps, predicted disease, confidence and ground truth" width="100%"></p>

The model is confident and right across crops, and when it fails it almost always names the right crop with the wrong disease, as in the bottom-right cards (potato early vs late blight, tomato bacterial spot vs Septoria). Reproduce them for any photo with `python scripts/predict_with_gradcam.py <photo>` (prints the top-3 diagnosis and crop, saves the heat map; needs the trained weights).

## Key findings

| | Finding |
|---|---|
| **Leakage audit** | 6 exact and 7 near-duplicate train–test pairs in the official split (5 exact pairs with *different* labels). Exact copies removed; near duplicates change accuracy by ≤ 0.4 pt. |
| **Best model** | ConvNeXt-S + CBAM: **79.4 %** test accuracy (95 % CI 73.9–83.9), macro-F1 0.783, micro-AUC 0.992. ViT-B/16 ties (79.0 %), ResNet-50 lags (68.3 %). |
| **Crop is easy** | The final ensemble recognises the crop in **95.6 %** of photographs. **80.4 %** of its errors name the right crop but the wrong disease (69.2 % in cross-validation). |
| **Provable limit** | Re-weighting class scores by a crop head *cannot* change the order of two diseases of the same crop (short proof + ablation). |
| **Robustness** | Under 9 corruptions × 5 severities ConvNeXt-S keeps 91.7 % of its accuracy. Blur and low contrast hurt most; blur-aware fine-tuning recovers +3.9 pt. |
| **Transfer** | Without retraining: 68.7 % on PlantVillage, 86.6 % on Plant Pathology 2021 (crop right in 88.0 % / 99.6 %). Full protocol re-run on Plant Pathology 2021: **96.0 %**. |
| **Explainability** | Grad-CAM maps beat random saliency on deletion/insertion tests; same-crop classes overlap in embedding space (probe AUC 0.965 vs 0.999 across crops). |

## Results

**PlantDoc test set** (252 photographs, scored once; CV = out-of-fold on 2,662 development photographs)

| Model | CV acc | CV macro-F1 | Test acc [95 % CI] | Test macro-F1 | AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|
| **ConvNeXt-S + CBAM** | 82.6 | 0.820 | **79.4** [73.9, 83.9] | **0.783** | 0.992 | 0.054 |
| ViT-B/16 | 81.4 | 0.803 | 79.0 [73.5, 83.5] | **0.783** | 0.991 | 0.096 |
| EfficientNetV2-S + CBAM | 81.3 | 0.802 | 76.6 [71.0, 81.4] | 0.758 | 0.988 | 0.074 |
| FRCNN-R50-FPN + CBAM | 74.7 | 0.725 | 70.2 [64.3, 75.5] | 0.695 | 0.986 | 0.077 |
| ResNet-50 + CBAM | 74.9 | 0.733 | 68.3 [62.3, 73.7] | 0.676 | 0.985 | 0.118 |
| GWO-weighted ensemble (final) | **83.4** | **0.828** | 77.8 [72.2, 82.5] | 0.767 | 0.992 | **0.038**\* |

\* before temperature scaling; temperature scaling lowers NLL but not test ECE (see `results/tables/calibration.csv`).

<table>
<tr>
<td width="50%"><img src="results/figures/fig1_confusion_matrix_paper.png" alt="Confusion matrix grouped by crop"><br><sub>Errors stay inside crop blocks (corn, potato, tomato).</sub></td>
<td width="50%"><img src="results/figures/fig6_blur_paper.png" alt="Accuracy against retained high-frequency energy and blur-aware fine-tuning"><br><sub>Blur and low contrast remove lesion texture; blur-aware fine-tuning recovers part of the loss.</sub></td>
</tr>
</table>

**Robustness** (ConvNeXt-S, accuracy % averaged over 5 severities)

| Clean | Blur | Low contrast | Motion | Occlusion | Noise | Rotation | JPEG | Brightness | Low light | mCA | RR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 80.2 | 65.7 | 67.2 | 67.8 | 75.5 | 75.5 | 77.1 | 77.5 | 76.3 | 79.2 | 73.5 | 0.917 |

**External validation**

| Setting | Images | Crop right | Accuracy [95 % CI] |
|---|---:|---:|---:|
| PlantVillage, zero-shot, 27-way | 2,700 | 88.0 % | 68.7 [66.9, 70.4] |
| Plant Pathology 2021, zero-shot, 3 apple classes | 900 | — | 86.6 [84.2, 88.6] |
| Plant Pathology 2021, full protocol re-run | 300 test | — | 96.0 [93.1, 97.7] |

## Verify the numbers in 10 seconds (no GPU)

The fold-level predictions are included, so the headline numbers can be recomputed without images or a GPU:

```bash
pip install numpy pandas
python scripts/verify_results.py
```

```
ConvNeXt-S             acc  79.4%  [73.9%, 83.9%]   crop right  95.2%   errors within crop  76.9%
ResNet-50              acc  68.3%  [62.3%, 73.7%]   crop right  88.9%   errors within crop  65.0%
ViT-B/16               acc  79.0%  [73.5%, 83.5%]   crop right  94.8%   errors within crop  75.5%
GWO ensemble (final)   acc  77.8%  [72.2%, 82.5%]   crop right  95.6%   errors within crop  80.4%
```

## How it works

```mermaid
flowchart LR
    A[PlantDoc<br>official split] --> B[Leakage audit<br>MD5 + perceptual hash]
    B --> C[Preprocess<br>NLM denoise + CLAHE]
    C --> D[5-fold CV training<br>5 backbones + CBAM<br>class head + crop head]
    D --> E[Choices fixed on<br>out-of-fold data<br>β, GWO weights, T]
    E --> F[Test set<br>scored once]
    F --> G[Robustness<br>9 × 5 corruptions]
    F --> H[External validation<br>PlantVillage, PP2021]
    F --> I[Explainability<br>Grad-CAM + separability]
```

* **Backbones:** ConvNeXt-S, EfficientNetV2-S, ResNet50-FPN (from a COCO Faster R-CNN v2), ResNet-50, ViT-B/16 (via `timm` / `torchvision`).
* **Crop awareness:** auxiliary crop head, crop-aware label smoothing, hierarchical inference p(c)·q(crop)^β.
* **Ensemble & calibration:** Grey Wolf Optimizer weights, logistic-regression stacking, temperature scaling.
* **Statistics:** Wilson and bootstrap intervals, exact McNemar tests with Holm correction, nested selection estimate.

## Run the full pipeline

```bash
git clone https://github.com/Niteshpandey12345/plantdoc-crop-bottleneck.git
cd plantdoc-crop-bottleneck
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # GPU: install the CUDA build of torch first

python src/main.py prepare      # download PlantDoc, audit, clean, cache, make folds
python src/main.py all          # train, ablation, ensemble, robustness, report
python src/main.py rev-all      # baselines, extended robustness, external validation, explainability
```

The original runs took about 14 h on one NVIDIA RTX 4060 laptop GPU. Step-by-step details, options and expected outputs: [`docs/RUNNING.md`](docs/RUNNING.md).

## Repository structure

```
plantdoc-crop-bottleneck/
├── src/                 # full pipeline: data, models, training, ensemble, robustness, statistics, reports
├── scripts/             # verify_results.py (no-GPU check) · predict_with_gradcam.py (diagnose any photo)
├── data/                # split/fold index, duplicate list, class counts (no images; see data/README.md)
├── results/
│   ├── tables/          # every result table as CSV
│   ├── figures/         # all result figures
│   ├── predictions/     # out-of-fold and test probabilities of every fold model (.npz)
│   └── numbers.json     # all reported numbers in one machine-readable file
├── index.html           # interactive results page (GitHub Pages)
├── assets/              # banner, gallery, video, live-prediction images and the page's data
└── docs/RUNNING.md      # how to reproduce everything
```

## Data

Images are **not** redistributed here: PlantDoc consists of photographs collected from the web, some of which carry third-party copyright. `src/main.py prepare` downloads PlantDoc from a public Kaggle mirror (via `kagglehub`) if it is not already in `data/PlantDoc`, and [`data/plantdoc_splits.csv`](data/plantdoc_splits.csv) records the exact split, fold and MD5 hash of every image, so the evaluation is reproduced file by file. See [`data/README.md`](data/README.md).

| Dataset | Used for | Source |
|---|---|---|
| PlantDoc (Singh et al., 2020) | training and testing | [github.com/pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) (Kaggle mirror `nirmalsankalana/plantdoc-dataset`) |
| PlantVillage (Hughes & Salathé, 2015) | zero-shot external test | Kaggle mirror `abdallahalidev/plantvillage-dataset`, downloaded by the code |
| Plant Pathology 2021 – FGVC8 (Thapa et al., 2021) | zero-shot test and protocol re-run | Kaggle competition, or the Hugging Face mirror `timm/plant-pathology-2021` |

## Authors

Swapnil Dwivedi · Nitesh Pandey · Manish Patidar · Prateek Pandey · Ujjwal Tripathi
Jaypee University of Engineering and Technology, Guna, India

A research paper based on this work is currently under review.

## License

Code: [MIT](LICENSE). Datasets keep their own licences; result files in `results/` may be reused with attribution.
