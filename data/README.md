# Data

No images are stored in this repository. PlantDoc consists of photographs collected from the web, and some of them carry third-party copyright, so the images are downloaded from their public sources instead.

## Getting the images

* **PlantDoc** – `python src/main.py prepare` looks for it in `data/PlantDoc/` (any folder below it with `train/` and `test/` class folders works). If it is missing, it is downloaded with `kagglehub` from the Kaggle mirror `nirmalsankalana/plantdoc-dataset` (needs a free Kaggle account and `kaggle.json`). Original source: <https://github.com/pratikkayal/PlantDoc-Dataset>.
* **PlantVillage** (external test) – downloaded automatically with `kagglehub` (`abdallahalidev/plantvillage-dataset`, about 2 GB) or placed in `data/PlantVillage/`.
* **Plant Pathology 2021 – FGVC8** (external test) – place the Kaggle competition files (`train.csv`, `train_images/`) in `data/plant-pathology-2021-fgvc8/`, or let the code stream the Hugging Face mirror `timm/plant-pathology-2021`.

You can also point to other locations with the environment variables `PLANTDOC_DATA`, `PLANTVILLAGE_DATA` and `PP2021_DATA`.

## Files in this folder

| File | Content |
|---|---|
| `plantdoc_splits.csv` | Every image used: path relative to the PlantDoc root, label, crop, split (train/test), cross-validation fold, MD5 hash, width, height. Reproduces the exact evaluation file by file. |
| `duplicate_pairs.csv` | All exact and near-duplicate pairs found by the audit (perceptual hash, Hamming distance ≤ 6), with labels and whether they cross the train–test split or conflict in label. |
| `class_counts.csv` | Development and test photographs per class after cleaning. |
| `pp2021_subset.csv` | The Plant Pathology 2021 images (file names and labels) used for the protocol re-run. |

## What the audit changed

* 6 training photographs were byte-identical copies of test photographs (5 with a different label) and were removed from training; the test set was left unchanged.
* 7 near-duplicate train–test pairs and 45 near-duplicate pairs inside the training split were kept; removing them changes accuracy by at most 0.4 points (`results/tables/near_duplicate_sensitivity.csv`).
* One class with only two training images (tomato two-spotted spider mites) was removed, leaving 27 classes from 13 crops: 2,662 development and 252 test photographs.
