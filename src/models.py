"""Encoders (timm + CBAM, detection-pretrained ResNet50-FPN + CBAM) and the crop-aware two-head network."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2


class CBAM(nn.Module):
    """Channel + spatial attention, applied residually (x + x*att) so pretrained features are preserved."""
    def __init__(self, c, r=16, k=7):
        super().__init__()
        h = max(c // r, 8)
        self.mlp = nn.Sequential(nn.Conv2d(c, h, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(h, c, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        xc = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([xc.mean(1, keepdim=True), xc.amax(1, keepdim=True)], 1)))
        return x + xc * sa


def avg_max(f):
    return torch.cat([F.adaptive_avg_pool2d(f, 1).flatten(1), F.adaptive_max_pool2d(f, 1).flatten(1)], 1)


class TimmEncoder(nn.Module):
    """timm CNN + CBAM + avg/max pooling.  Vision Transformers (name contains 'vit') return patch tokens instead of a
    feature map: they are mean-pooled over the patch tokens and CBAM is not used (it needs a spatial map)."""
    def __init__(self, name, pretrained, use_cbam):
        super().__init__()
        self.is_vit = "vit" in name
        kw = dict(dynamic_img_size=True) if self.is_vit else {}
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="", drop_path_rate=0.1, **kw)
        c = self.backbone.num_features
        self.attn = CBAM(c) if (use_cbam and not self.is_vit) else nn.Identity()
        self.embed_dim = c if self.is_vit else 2 * c

    def forward(self, x):
        f = self.backbone.forward_features(x)
        if self.is_vit:
            return f[:, getattr(self.backbone, "num_prefix_tokens", 1):].mean(1)
        return avg_max(self.attn(f))


class FPNEncoder(nn.Module):
    """Backbone + FPN of a COCO-trained Faster R-CNN v2; CBAM shared across levels; multi-scale concatenation."""
    LEVELS = ("0", "1", "2", "3")

    def __init__(self, pretrained, use_cbam):
        super().__init__()
        w = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
        det = fasterrcnn_resnet50_fpn_v2(weights=w, weights_backbone=None, trainable_backbone_layers=5)
        self.backbone = det.backbone
        del det
        for p in self.backbone.parameters():
            p.requires_grad = True
        c = self.backbone.out_channels
        self.attn = CBAM(c) if use_cbam else nn.Identity()
        self.embed_dim = 2 * c * len(self.LEVELS)

    def forward(self, x):
        feats = self.backbone(x)
        return torch.cat([avg_max(self.attn(feats[k])) for k in self.LEVELS], 1)


class CropAwareNet(nn.Module):
    """Shared encoder -> (disease/health class head, auxiliary crop head)."""
    def __init__(self, encoder, n_cls, n_crop, use_crop_head=True, drop=0.3):
        super().__init__()
        self.encoder = encoder
        self.norm = nn.LayerNorm(encoder.embed_dim)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(encoder.embed_dim, n_cls)
        self.crop_head = nn.Linear(encoder.embed_dim, n_crop) if use_crop_head else None

    def embed(self, x):
        return self.norm(self.encoder(x))

    def forward(self, x):
        e = self.drop(self.embed(x))
        crop = self.crop_head(e) if self.crop_head is not None else torch.zeros(e.size(0), 1, device=e.device, dtype=e.dtype)
        return self.head(e), crop


def build_net(spec, flags, n_cls, n_crop, pretrained=True):
    if spec["kind"] == "timm":
        enc = TimmEncoder(spec["name"], pretrained, flags["use_cbam"])
    else:
        enc = FPNEncoder(pretrained, flags["use_cbam"])
    return CropAwareNet(enc, n_cls, n_crop, flags["use_crop_head"])


def freeze_early(net, frac):
    """Freeze the earliest `frac` of backbone parameter tensors; returns BatchNorm layers to keep in eval mode."""
    bb = net.encoder.backbone
    params = list(bb.parameters())
    for p in params[: int(len(params) * frac)]:
        p.requires_grad = False
    return [m for m in bb.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
            and any(True for _ in m.parameters(recurse=False))
            and all(not p.requires_grad for p in m.parameters(recurse=False))]


def param_groups(net, lr_bb, lr_head):
    bb_ids = {id(p) for p in net.encoder.backbone.parameters()}
    bb = [p for p in net.parameters() if p.requires_grad and id(p) in bb_ids]
    rest = [p for p in net.parameters() if p.requires_grad and id(p) not in bb_ids]
    return [{"params": bb, "lr": lr_bb}, {"params": rest, "lr": lr_head}]
