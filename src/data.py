"""Dataset discovery, cleaning, preprocessing cache, CV folds, transforms and corruptions.
Everything used by DataLoader workers lives at module level so it works with Windows 'spawn'."""
import hashlib
import io
import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Dataset
from torchvision import transforms as T
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------------- discovery
def list_images(d: Path):
    return [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXT]


def is_class_root(d: Path):
    try:
        subs = [s for s in d.iterdir() if s.is_dir()]
    except (PermissionError, OSError):
        return False
    if len(subs) < 2:
        return False
    return sum(1 for s in subs if list_images(s)) >= max(2, int(0.8 * len(subs)))


def resolve_data_root(cfg):
    root = Path(cfg.data_root)
    if root.exists() and any(is_class_root(Path(dp)) for dp, _, _ in os.walk(root)):
        return root
    print(f"Dataset not found at {root} -> downloading '{cfg.kaggle_dataset}' with kagglehub ...")
    try:
        import kagglehub
        return Path(kagglehub.dataset_download(cfg.kaggle_dataset))
    except Exception as e:
        raise RuntimeError(
            f"Could not find or download the dataset ({e}).\n"
            f"Either put PlantDoc at {root} or set up Kaggle credentials (kaggle.json) for kagglehub.")


def find_split_dirs(root: Path):
    roots = [Path(dp) for dp, _, _ in os.walk(root) if is_class_root(Path(dp))]
    if not roots:
        raise FileNotFoundError(f"No class-folder dataset under {root}")
    train = next((r for r in roots if "train" in r.name.lower()), None)
    test = next((r for r in roots if "test" in r.name.lower()), None)
    if train is None:
        train = max(roots, key=lambda r: sum(len(list_images(s)) for s in r.iterdir() if s.is_dir()))
    return train, test


def norm_name(s):
    return " ".join(s.replace("_", " ").split()).strip()


def crop_name(label):
    return label.split()[0].lower()


def inspect_image(path):
    try:
        with open(path, "rb") as fh:
            data = fh.read()
        im = Image.open(io.BytesIO(data)); im.load()
        return hashlib.md5(data).hexdigest(), im.size[0], im.size[1], True
    except Exception:
        return None, None, None, False


# ---------------------------------------------------------------------------------- preprocessing
def preprocess_array(img, max_side, denoise, h, clahe):
    """BGR uint8 -> resized (long side <= max_side), NLM-denoised, CLAHE on L channel."""
    hh, ww = img.shape[:2]
    s = max_side / max(hh, ww)
    if s < 1:
        img = cv2.resize(img, (max(1, round(ww * s)), max(1, round(hh * s))), interpolation=cv2.INTER_AREA)
    if denoise:
        img = cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
    if clahe:
        l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return img


def read_bgr(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)   # unicode-safe on Windows
    if img is None:
        img = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def write_jpg(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if ok:
        buf.tofile(str(path))
    return ok


def preprocess_file(job, max_side, denoise, h, clahe):
    src, dst = job
    if os.path.exists(dst):
        return True
    try:
        cv2.setNumThreads(1)
        return write_jpg(dst, preprocess_array(read_bgr(src), max_side, denoise, h, clahe))
    except Exception:
        return False


def preprocess_params(cfg):
    return dict(max_side=cfg.cache_max_side, denoise=cfg.denoise, h=cfg.denoise_h, clahe=cfg.clahe)


# ---------------------------------------------------------------------------------- index
def build_index(cfg, log=print):
    """Find, clean, de-duplicate, preprocess and fold-split the dataset. Cached in outputs/meta."""
    f_idx = cfg.meta_dir / "index.csv"
    if f_idx.exists():
        df = pd.read_csv(f_idx)
        log(f"loaded index: {len(df)} images")
        return df
    root = resolve_data_root(cfg)
    train_dir, test_dir = find_split_dirs(root)
    log(f"train dir: {train_dir}\ntest dir : {test_dir}")
    rows = []
    for split, d in (("train", train_dir), ("test", test_dir)):
        if d is None:
            continue
        for cdir in sorted(s for s in d.iterdir() if s.is_dir()):
            rows += [{"path": str(f), "label": norm_name(cdir.name), "src": split} for f in list_images(cdir)]
    df = pd.DataFrame(rows)
    log(f"found {len(df)} images: {df.src.value_counts().to_dict()}")

    with ThreadPoolExecutor(8) as ex:
        info = list(tqdm(ex.map(inspect_image, df.path), total=len(df), desc="integrity check"))
    df[["md5", "w", "h", "ok"]] = pd.DataFrame(info, index=df.index)
    stats = {"unreadable": int((~df.ok).sum())}
    df = df[df.ok].reset_index(drop=True)

    labels = sorted(df.loc[df.src == "train", "label"].unique())
    key = {l.lower(): l for l in labels}
    df["label"] = df.label.map(lambda l: key.get(l.lower(), l))
    stats["test_unknown_class"] = int(((df.src == "test") & ~df.label.isin(labels)).sum())
    df = df[df.label.isin(labels)]

    stats["label_conflict_hashes"] = int((df.groupby("md5").label.nunique() > 1).sum())
    n0 = len(df)
    df = df.drop_duplicates(["md5", "src"])
    stats["in_split_duplicates"] = n0 - len(df)
    leak = (df.src == "train") & df.md5.isin(set(df.loc[df.src == "test", "md5"]))
    stats["train_test_leaks_removed"] = int(leak.sum())
    df = df[~leak]

    cnt = df[df.src == "train"].label.value_counts()
    rare = cnt[cnt < cfg.min_per_class].index.tolist()
    stats["removed_rare_classes"] = {r: int(cnt[r]) for r in rare}
    df = df[~df.label.isin(rare)].reset_index(drop=True)
    log("cleaning: " + str(stats))

    df["cpath"] = df.md5.map(lambda m: str(cfg.cache_dir / f"{m}.jpg"))
    fn = partial(preprocess_file, **preprocess_params(cfg))
    with Pool(max(1, cfg.num_workers or 2)) as pool:
        ok = list(tqdm(pool.imap(fn, list(zip(df.path, df.cpath)), chunksize=8), total=len(df), desc="denoise + CLAHE cache"))
    df = df[np.array(ok)].reset_index(drop=True)

    if not (df.src == "test").any():
        tr, te = train_test_split(df.index, test_size=cfg.test_frac, stratify=df.label, random_state=cfg.seed)
        df.loc[te, "src"] = "test"
    df["crop"] = df.label.map(crop_name)
    df["fold"] = -1
    dev = df.index[df.src == "train"]
    skf = StratifiedKFold(cfg.n_folds, shuffle=True, random_state=cfg.seed)
    for f, (_, vi) in enumerate(skf.split(dev, df.loc[dev, "label"])):
        df.loc[dev[vi], "fold"] = f
    df.to_csv(f_idx, index=False)
    pd.Series(stats).to_json(cfg.meta_dir / "cleaning_stats.json")
    return df


def label_spaces(df):
    classes = sorted(df[df.src == "train"].label.unique())
    crops = sorted({crop_name(c) for c in classes})
    crop_of = np.array([crops.index(crop_name(c)) for c in classes])
    return classes, crops, crop_of


# ---------------------------------------------------------------------------------- torch data
def make_tfms(img, train):
    if train:
        return T.Compose([
            T.RandomResizedCrop(img, scale=(0.45, 1.0)),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(0.3),
            T.RandomApply([T.RandomRotation(25)], p=0.4),
            T.ColorJitter(0.25, 0.25, 0.2, 0.02),
            T.ToTensor(), T.Normalize(MEAN, STD),
            T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])
    return T.Compose([T.Resize((img, img)), T.ToTensor(), T.Normalize(MEAN, STD)])


class LeafDS(Dataset):
    def __init__(self, paths, ys, img, train):
        self.p, self.y, self.tfm = list(paths), list(ys), make_tfms(img, train)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tfm(Image.open(self.p[i]).convert("RGB")), int(self.y[i])


# ---------------------------------------------------------------------------------- corruptions
def corrupt(img, name, sev, seed=0):
    """Field-condition corruptions on a BGR uint8 image; severity 1 (mild) .. 5 (severe)."""
    rng = np.random.default_rng(seed)
    i = sev - 1
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    if name == "gaussian_noise":
        f += rng.normal(0, [8, 16, 24, 32, 48][i], f.shape)
    elif name == "gaussian_blur":
        return cv2.GaussianBlur(img, (0, 0), [1, 2, 3, 4, 6][i])
    elif name == "motion_blur":
        k = [5, 9, 13, 17, 25][i]
        ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1)
        ker = cv2.warpAffine(ker, rot, (k, k)); ker /= max(ker.sum(), 1e-6)
        return cv2.filter2D(img, -1, ker)
    elif name == "jpeg":
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, [60, 40, 25, 15, 8][i]])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif name == "brightness":
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 2] *= [1.2, 1.4, 1.6, 1.8, 2.0][i]
        return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    elif name == "low_light":
        f = 255 * (f / 255) ** [1.5, 2.0, 2.5, 3.0, 4.0][i]
    elif name == "contrast":
        m = f.mean(axis=(0, 1), keepdims=True)
        f = (f - m) * [0.75, 0.6, 0.45, 0.3, 0.2][i] + m
    elif name == "occlusion":
        out = img.copy(); target = [0.05, 0.1, 0.2, 0.3, 0.4][i] * h * w; covered = 0
        while covered < target:
            bh, bw = int(rng.uniform(0.1, 0.35) * h), int(rng.uniform(0.1, 0.35) * w)
            y0, x0 = rng.integers(0, max(1, h - bh)), rng.integers(0, max(1, w - bw))
            out[y0:y0 + bh, x0:x0 + bw] = rng.integers(0, 255, 3)
            covered += bh * bw
        return out
    elif name == "rotation":
        ang = [10, 20, 30, 45, 60][i] * (1 if rng.random() < 0.5 else -1)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    else:
        raise ValueError(name)
    return np.clip(f, 0, 255).astype(np.uint8)
