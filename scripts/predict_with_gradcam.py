"""Diagnose leaf photos with the trained ConvNeXt-S + CBAM model and save a Grad-CAM heat map.

This is how the live predictions in the README and the video were made:
five fold models x three test-time views (original, horizontal and vertical flip), class probabilities
re-weighted by the crop head with beta = 0.25, Grad-CAM of the fold-0 model on the CBAM output.

    python scripts/predict_with_gradcam.py path/to/leaf.jpg [more.jpg ...] [--out predictions/]

Needs the trained weights in outputs/runs/full/ConvNeXt-S/fold{0..4}.pt (made by `python src/main.py train`).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data as D          # noqa: E402
import models             # noqa: E402

SPEC = dict(kind="timm", name="convnext_small.fb_in22k_ft_in1k_384", img=384)
BETA = 0.25


def load(run_dir):
    sp = pd.read_csv(ROOT / "data" / "plantdoc_splits.csv")
    classes = sorted(sp.label.unique()); crops = sorted(sp.crop.unique())
    crop_of = np.array([crops.index(sp.loc[sp.label == c, "crop"].iloc[0]) for c in classes])
    nets = []
    for k in range(5):
        m = models.build_net(SPEC, dict(use_cbam=True, use_crop_head=True), len(classes), len(crops), pretrained=False)
        m.load_state_dict(torch.load(run_dir / f"fold{k}.pt", map_location="cpu", weights_only=True)); nets.append(m.eval())
    return nets, classes, crops, crop_of


def to_tensor(bgr, tfm):
    img = D.preprocess_array(bgr, 512, True, 5, True)                      # NLM denoising + CLAHE, as in training
    return tfm(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).unsqueeze(0)


@torch.no_grad()
def predict(nets, x, crop_of):
    pc = pr = 0
    for m in nets:
        for v in ("orig", "hflip", "vflip"):
            xv = x if v == "orig" else torch.flip(x, dims=[3] if v == "hflip" else [2])
            lc, lr = m(xv); pc = pc + lc.softmax(1); pr = pr + lr.softmax(1)
    pc, pr = (pc / 15)[0].numpy(), (pr / 15)[0].numpy()
    p = pc * pr[crop_of] ** BETA
    return p / p.sum(), pr


def gradcam(m, x, cls):
    acts, grads = {}, {}
    h1 = m.encoder.attn.register_forward_hook(lambda mod, i, o: acts.__setitem__("a", o))
    h2 = m.encoder.attn.register_full_backward_hook(lambda mod, gi, go: grads.__setitem__("g", go[0]))
    x = x.clone().requires_grad_(True); m.zero_grad(); lc, _ = m(x); lc[0, cls].backward(); h1.remove(); h2.remove()
    c = F.relu((grads["g"].mean((2, 3), keepdim=True) * acts["a"]).sum(1, keepdim=True))
    c = F.interpolate(c, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    return ((c - c.min()) / (c.max() - c.min() + 1e-8)).detach().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+"); ap.add_argument("--out", default="predictions")
    ap.add_argument("--weights", default=str(ROOT / "outputs" / "runs" / "full" / "ConvNeXt-S"))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    nets, classes, crops, crop_of = load(Path(a.weights)); tfm = D.make_tfms(384, False)
    for path in a.images:
        bgr = D.read_bgr(path); x = to_tensor(bgr, tfm)
        p, pr = predict(nets, x, crop_of); top = p.argsort()[::-1][:3]
        cam = cv2.resize(gradcam(nets[0], x, int(top[0])), (bgr.shape[1], bgr.shape[0]))
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cv2.imwrite(str(out / (Path(path).stem + "_gradcam.jpg")), (0.55 * bgr + 0.45 * heat).astype(np.uint8))
        print(f"\n{path}\n  crop: {crops[int(pr.argmax())]} ({pr.max():.1%})")
        for j in top:
            print(f"  {p[j]:6.1%}  {classes[j]}")


if __name__ == "__main__":
    main()
