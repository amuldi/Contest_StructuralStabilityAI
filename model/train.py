"""
train_v3.py — Competition pipeline for 구조물 안정성 물리 추론 AI 경진대회
Target: LogLoss ≤ 0.05 (OOF), ≤ 0.01 (ensemble w/ DINOv2)

Key improvements over train_v2.py:
  [1] predict() returns raw logits — no sigmoid roundtrip in submission
  [2] Auxiliary losses disabled by default (motion_w/onset_w/sev_w in cfg)
  [3] FocalBCE loss option for sharper gradient signal
  [4] Probability clipping at 1e-15 (competition-safe)
  [5] SWA (Stochastic Weight Averaging) as alternative to EMA
  [6] Label smoothing: hard_label_val=0.99 → smooth to 0.995/0.005 for calibration
  [7] TTA averages logits (before sigmoid), then applies temperature once
  [8] Cleaner modular structure: preprocess / train / predict
"""
from __future__ import annotations
import gc, json, math, os, random, sys, warnings
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2, numpy as np, pandas as pd
from PIL import Image, ImageEnhance

from sklearn.cluster import KMeans
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import timm
import torch, torch.nn as nn, torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(it=None, **_): return it

from camera_norm import CheckerboardTopNormalizer
from physics_feat import FEATURE_NAMES, GeometryFeatureCache


# ── Seed / Device ──────────────────────────────────────────────────────────────

def set_seed(s: int = 42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    os.environ["PYTHONHASHSEED"] = str(s)


def get_device() -> torch.device:
    if torch.cuda.is_available(): return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pin_mem(dev: torch.device) -> bool:
    return dev.type == "cuda"


def get_amp_ctx(dev: torch.device, enabled: bool = True):
    if dev.type == "cuda" and enabled:
        return torch.amp.autocast("cuda")
    return nullcontext()


def _worker_init_fn(worker_id: int):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed); random.seed(seed)


# ── Data preparation ───────────────────────────────────────────────────────────

def prepare(data_root: str, motion_csv: str | None):
    dr = Path(data_root)
    tr = pd.read_csv(dr / "train.csv")
    de = pd.read_csv(dr / "dev.csv")
    te = pd.read_csv(dr / "sample_submission.csv")
    tr["label_int"] = (tr["label"] == "unstable").astype(int); tr["source_domain"] = 0
    de["label_int"] = (de["label"] == "unstable").astype(int); de["source_domain"] = 1
    te["source_domain"] = -1
    if motion_csv and Path(motion_csv).exists():
        m = pd.read_csv(motion_csv)
        mc = m.drop(columns=["label", "_split"], errors="ignore")
        tr = tr.merge(mc, on=["id", "label_int"], how="left")
        de = de.merge(mc, on=["id", "label_int"], how="left")
    return tr, de, te


def split_map(tr: pd.DataFrame, de: pd.DataFrame, te: pd.DataFrame | None = None) -> dict:
    m = {s: "train" for s in tr["id"]}
    m.update({s: "dev" for s in de["id"]})
    if te is not None:
        m.update({s: "test" for s in te["id"]})
    return m


def build_clusters(data_root: str, train_df: pd.DataFrame,
                   dev_df: pd.DataFrame, n: int = 16) -> pd.DataFrame:
    data_root = Path(data_root)
    all_df = pd.concat([train_df, dev_df], ignore_index=True)
    feats = []
    for sid in all_df["id"]:
        split = "train" if str(sid).startswith("TRAIN") else "dev"
        def load(view, crop, sz, _sid=sid, _split=split):
            img = cv2.cvtColor(
                cv2.imread(str(data_root / _split / _sid / f"{view}.png")),
                cv2.COLOR_BGR2GRAY)
            x1, y1, x2, y2 = crop
            return (np.array(Image.fromarray(img[y1:y2, x1:x2]).resize(sz), dtype=np.float32)
                    .reshape(-1) / 255.)
        feats.append(np.concatenate([
            load("front", (96, 80, 288, 320), (24, 24)),
            load("top",   (112, 112, 272, 272), (24, 24)),
        ]))
    X = StandardScaler().fit_transform(np.stack(feats))
    clusters = KMeans(n_clusters=n, random_state=42, n_init=20).fit_predict(X)
    return all_df[["id"]].assign(geometry_cluster=clusters)


# ── Transforms ─────────────────────────────────────────────────────────────────

_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]
_NUM_TTA = 6


class AlbTransform:
    def __init__(self, pipeline: A.Compose):
        self.pipeline = pipeline

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return self.pipeline(image=np.array(img.convert("RGB")))["image"]


def get_train_transforms(sz: int) -> AlbTransform:
    return AlbTransform(A.Compose([
        A.Resize(sz, sz),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.20, hue=0.04, p=0.8),
        A.GaussianBlur(blur_limit=(3, 7), p=0.35),
        A.GaussNoise(std_range=(0.02, 0.12), p=0.30),
        A.RandomBrightnessContrast(brightness_limit=0.20, contrast_limit=0.20, p=0.50),
        A.Rotate(limit=10, border_mode=cv2.BORDER_REFLECT_101, p=0.50),
        A.Perspective(scale=(0.05, 0.10), p=0.25),
        A.CoarseDropout(num_holes_range=(1, 4),
                        hole_height_range=(sz // 16, sz // 8),
                        hole_width_range=(sz // 16, sz // 8), p=0.10),
        A.Normalize(_MEAN, _STD),
        ToTensorV2(),
    ]))


def get_val_transforms(sz: int) -> AlbTransform:
    return AlbTransform(A.Compose([
        A.Resize(sz, sz),
        A.Normalize(_MEAN, _STD),
        ToTensorV2(),
    ]))


def apply_tta_pil(img: Image.Image, tta_idx: int) -> Image.Image:
    """6 deterministic TTA augmentations."""
    if tta_idx == 0: return img
    if tta_idx == 1: return img.transpose(Image.FLIP_LEFT_RIGHT)
    if tta_idx == 2: return ImageEnhance.Brightness(img).enhance(1.05)
    if tta_idx == 3: return ImageEnhance.Brightness(img).enhance(0.95)
    if tta_idx == 4: return img.rotate(-90, expand=True)
    if tta_idx == 5: return img.rotate(90, expand=True)
    return img


# ── Physics crop ───────────────────────────────────────────────────────────────

class CenterPhysicsCrop:
    def __init__(self, view: str): self.view = view

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if self.view == "front":
            box = (int(0.25 * w), int(0.20 * h), int(0.75 * w), int(0.88 * h))
        else:
            box = (int(0.29 * w), int(0.29 * h), int(0.71 * w), int(0.71 * h))
        return img.crop(box)


# ── Dataset ────────────────────────────────────────────────────────────────────

class DualViewDataset(Dataset):
    def __init__(self, data_root: str, df: pd.DataFrame, split_map: dict,
                 front_tf, top_tf, checkerboard: bool = True,
                 tta_aug: int | None = None):
        self.root = Path(data_root)
        self.df = df.reset_index(drop=True)
        self.sm = split_map
        self.ftf, self.ttf = front_tf, top_tf
        self.top_norm = CheckerboardTopNormalizer() if checkerboard else None
        self.geo = GeometryFeatureCache()
        self.tta_aug = tta_aug
        self.front_crop = CenterPhysicsCrop("front")
        self.top_crop   = CenterPhysicsCrop("top")

    def __len__(self): return len(self.df)

    def _load(self, sid: str, view: str) -> Image.Image:
        path = self.root / self.sm[sid] / sid / f"{view}.png"
        img = Image.open(path).convert("RGB")
        if view == "top" and self.top_norm:
            img = self.top_norm.normalize(path, img)
        return img

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        sid = row["id"]

        fi_full = self._load(sid, "front")
        ti_full = self._load(sid, "top")

        gv, _sup, margin = self.geo.get(sid, np.asarray(fi_full), np.asarray(ti_full))

        fi = self.front_crop(fi_full)
        ti = self.top_crop(ti_full)

        if self.tta_aug is not None:
            fi = apply_tta_pil(fi, self.tta_aug)
            ti = apply_tta_pil(ti, self.tta_aug)

        sample = {
            "id":               sid,
            "front":            self.ftf(fi),
            "top":              self.ttf(ti),
            "geom_feat":        torch.tensor(gv, dtype=torch.float32),
            "collapse_margin":  torch.tensor(float(margin), dtype=torch.float32),
            "label":            torch.tensor(float(row.get("label_int", -1)), dtype=torch.float32),
        }
        for c in ["max_diff_first", "mean_diff_prev", "soft_target"]:
            v = row[c] if c in row and pd.notna(row.get(c)) else float("nan")
            sample[c] = torch.tensor(float(v), dtype=torch.float32)
        for c in ["severity_bucket", "onset_bucket", "source_domain"]:
            v = int(row[c]) if c in row and pd.notna(row.get(c)) else -1
            sample[c] = torch.tensor(v, dtype=torch.long)
        return sample


# ── Backbone ───────────────────────────────────────────────────────────────────

_TIMM_MAP = {
    "efficientnet_v2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "efficientnet_v2_l": "tf_efficientnetv2_l.in21k_ft_in1k",
    "convnext_base":     "convnext_base.fb_in22k_ft_in1k",
    "convnext_large":    "convnext_large.fb_in22k_ft_in1k",
    "convnext_xxlarge":  "convnext_xxlarge.clip_laion2b_soup_ft_in1k",
    "dinov2_large":      "vit_large_patch14_dinov2.lvd142m",
    "eva02_large":       "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
}

_VIT_BACKBONES = {"dinov2_large", "eva02_large"}


def make_backbone(name: str, pretrained: bool = True, grad_checkpoint: bool = False):
    timm_name = _TIMM_MAP.get(name, name)
    is_vit = name in _VIT_BACKBONES
    pool = "token" if is_vit else ""
    extra = {"dynamic_img_size": True} if is_vit else {}
    m = timm.create_model(timm_name, pretrained=pretrained,
                          num_classes=0, global_pool=pool, **extra)
    if grad_checkpoint:
        m.set_grad_checkpointing(True)
    return m, m.num_features


# ── GeM pooling ────────────────────────────────────────────────────────────────

class GeM(nn.Module):
    def __init__(self, p: float = 3., eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(
            x.clamp(self.eps).pow(self.p), 1
        ).pow(1. / self.p).flatten(1)


# ── LLRD ───────────────────────────────────────────────────────────────────────

def get_llrd_param_groups(model: nn.Module, base_lr: float, weight_decay: float) -> list:
    early_bb, mid_bb, other = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_backbone = "fe.bb" in name or "te.bb" in name
        if not is_backbone:
            other.append(param); continue

        parts = name.split(".")
        try:
            bb_pos = next(i for i, p in enumerate(parts) if p == "bb")
        except StopIteration:
            other.append(param); continue

        sub = parts[bb_pos + 1:]
        if not sub:
            early_bb.append(param); continue
        first = sub[0]

        if first in ("conv_stem", "bn1", "stem", "patch_embed", "downsample_layers"):
            early_bb.append(param)
        elif first == "blocks" and len(sub) > 1 and sub[1].isdigit():
            idx = int(sub[1])
            if idx <= 1:
                early_bb.append(param)
            elif idx <= 15:
                mid_bb.append(param)
            else:
                other.append(param)
        elif first == "stages" and len(sub) > 1 and sub[1].isdigit():
            (early_bb if int(sub[1]) <= 1 else mid_bb).append(param)
        else:
            mid_bb.append(param)

    return [
        {"params": early_bb, "lr": base_lr * 0.1,  "weight_decay": weight_decay},
        {"params": mid_bb,   "lr": base_lr * 0.5,  "weight_decay": weight_decay},
        {"params": other,    "lr": base_lr,         "weight_decay": weight_decay},
    ]


# ── View encoder ───────────────────────────────────────────────────────────────

class ViewEncoder(nn.Module):
    def __init__(self, backbone: str, pretrained: bool, emb: int, grad_checkpoint: bool):
        super().__init__()
        self.bb, fd = make_backbone(backbone, pretrained, grad_checkpoint)
        self.is_vit = backbone in _VIT_BACKBONES
        if not self.is_vit:
            self.pool = GeM()
        self.proj = nn.Sequential(nn.Linear(fd, emb), nn.GELU(), nn.Dropout(0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.bb(x)
        if isinstance(f, (list, tuple)): f = f[-1]
        if not self.is_vit and f.ndim > 2:
            f = self.pool(f)
        return self.proj(f)


# ── Cross-attention ────────────────────────────────────────────────────────────

class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm_q  = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn    = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q_n  = self.norm_q(q).unsqueeze(1)
        kv_n = self.norm_kv(kv).unsqueeze(1)
        out, _ = self.attn(q_n, kv_n, kv_n)
        q = q + out.squeeze(1)
        return q + self.ff(self.norm_ff(q))


# ── Fusion module ──────────────────────────────────────────────────────────────

class FusionModule(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12, num_layers: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=num_heads, dim_feedforward=dim * 4,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.self_attn = nn.TransformerEncoder(enc_layer, num_layers,
                                               enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.cross_f2t = CrossAttentionBlock(dim, max(1, num_heads // 2), dropout)
        self.cross_t2f = CrossAttentionBlock(dim, max(1, num_heads // 2), dropout)
        self.ve = nn.Parameter(torch.randn(2, dim) * 0.02)

    def forward(self, f: torch.Tensor, t: torch.Tensor):
        tok = torch.stack([f + self.ve[0], t + self.ve[1]], dim=1)  # (B, 2, D)
        fused = self.norm(self.self_attn(tok).mean(1))               # (B, D)
        return self.cross_f2t(f, t), self.cross_t2f(t, f), fused


# ── Full model ─────────────────────────────────────────────────────────────────

_PHYS_DIM = len(FEATURE_NAMES) + 1  # 14 geometry + 1 collapse_margin = 15


class Model(nn.Module):
    def __init__(self, backbone: str = "efficientnet_v2_s", pretrained: bool = True,
                 emb: int = 768, grad_checkpoint: bool = False):
        super().__init__()
        self.fe   = ViewEncoder(backbone, pretrained, emb, grad_checkpoint)
        self.te   = ViewEncoder(backbone, pretrained, emb, grad_checkpoint)
        self.fuse = FusionModule(emb, num_heads=12, num_layers=4, dropout=0.1)
        fd = emb * 3 + _PHYS_DIM
        self.phys_norm = nn.LayerNorm(_PHYS_DIM)
        self.cls  = nn.Sequential(
            nn.Linear(fd, emb), nn.GELU(), nn.Dropout(0.20), nn.Linear(emb, 1))
        self.mreg = nn.Sequential(nn.Linear(fd, emb // 2), nn.GELU(), nn.Linear(emb // 2, 2))
        self.oh   = nn.Sequential(nn.Linear(fd, emb // 2), nn.GELU(), nn.Linear(emb // 2, 4))
        self.sh   = nn.Sequential(nn.Linear(fd, emb // 2), nn.GELU(), nn.Linear(emb // 2, 4))

    def forward(self, front: torch.Tensor, top: torch.Tensor,
                geom_feat: torch.Tensor, collapse_margin: torch.Tensor | None = None,
                **_) -> dict:
        f, t = self.fe(front), self.te(top)
        f_ctx, t_ctx, fused = self.fuse(f, t)
        cm = collapse_margin.unsqueeze(1) if collapse_margin is not None \
             else torch.zeros(geom_feat.size(0), 1, device=geom_feat.device)
        phys = self.phys_norm(torch.cat([geom_feat, cm], dim=1))
        feat = torch.cat([f_ctx, t_ctx, fused, phys], dim=1)
        return {
            "logit":          self.cls(feat).squeeze(1),
            "motion_reg":     self.mreg(feat),
            "onset_logit":    self.oh(feat),
            "severity_logit": self.sh(feat),
        }


# ── EMA ────────────────────────────────────────────────────────────────────────

class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9998):
        self.module = deepcopy(model).eval()
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ep, p in zip(self.module.parameters(), model.parameters()):
            ep.data.mul_(self.decay).add_(p.data, alpha=1 - self.decay)
        for eb, b in zip(self.module.buffers(), model.buffers()):
            eb.copy_(b.data)

    def state_dict(self): return self.module.state_dict()


# ── Focal BCE loss ─────────────────────────────────────────────────────────────

def focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor,
                          gamma: float = 2.0) -> torch.Tensor:
    """Focal BCE: down-weights easy samples."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = torch.sigmoid(logits) * targets + (1 - torch.sigmoid(logits)) * (1 - targets)
    return ((1 - p_t) ** gamma * bce).mean()


# ── Loss ───────────────────────────────────────────────────────────────────────

def compute_loss(out: dict, batch: dict,
                 hard_label_val: float = 0.99,
                 motion_w: float = 0.0,
                 onset_w:  float = 0.0,
                 sev_w:    float = 0.0,
                 focal_gamma: float = 0.0) -> torch.Tensor:
    """
    hard_label_val: 0.99 → targets become 0.99/0.01 (confidence labels).
    focal_gamma: 0 = standard BCE, > 0 = focal loss.
    motion_w / onset_w / sev_w: set to 0 when using hard labels (v3/v4).
    """
    label = batch["label"]
    soft  = batch["soft_target"]

    if hard_label_val > 0:
        pos_val = torch.full_like(label, hard_label_val)
        neg_val = torch.full_like(label, 1.0 - hard_label_val)
        tgt = torch.where(label > 0.5, pos_val, neg_val)
    else:
        tgt = torch.where(torch.isnan(soft), label, soft)

    tgt   = torch.where(label < 0, torch.zeros_like(tgt), tgt)
    valid = label >= 0

    if not valid.any():
        return out["logit"].sum() * 0.

    logits_v = out["logit"][valid]
    tgt_v    = tgt[valid]

    if focal_gamma > 0:
        L = focal_bce_with_logits(logits_v, tgt_v, gamma=focal_gamma)
    else:
        L = F.binary_cross_entropy_with_logits(logits_v, tgt_v)

    if motion_w > 0:
        mt = torch.stack([batch["max_diff_first"], batch["mean_diff_prev"]], 1)
        vm = ~torch.isnan(mt).any(1)
        if vm.any():
            tn = torch.stack([mt[vm, 0] / 10., mt[vm, 1] / 0.15], 1).clamp(0, 2)
            L = L + motion_w * F.smooth_l1_loss(out["motion_reg"][vm], tn)

    if onset_w > 0:
        ob = batch["onset_bucket"]; vo = ob >= 0
        if vo.any():
            L = L + onset_w * F.cross_entropy(out["onset_logit"][vo], ob[vo])

    if sev_w > 0:
        sb = batch["severity_bucket"]; vs = sb >= 0
        if vs.any():
            L = L + sev_w * F.cross_entropy(out["severity_logit"][vs], sb[vs])

    return L


# ── LR scheduler ───────────────────────────────────────────────────────────────

def get_cosine_warmup_scheduler(optimizer, warmup_epochs: int, total_epochs: int):
    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = (ep - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return max(0., 0.5 * (1. + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ── Temperature scaling ────────────────────────────────────────────────────────

class TempScaler(nn.Module):
    """Temperature scaling, log-space param → T = exp(log_T) > 0 always."""
    def __init__(self): super().__init__(); self.log_T = nn.Parameter(torch.zeros(1))

    @property
    def T(self) -> torch.Tensor:
        return self.log_T.exp().clamp(min=0.01, max=10.)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.T

    def fit(self, logits: np.ndarray, y: np.ndarray) -> float:
        x = torch.tensor(logits, dtype=torch.float32)
        y = torch.tensor(y,      dtype=torch.float32)
        opt = torch.optim.LBFGS(self.parameters(), lr=0.1, max_iter=500)
        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self.forward(x), y)
            loss.backward(); return loss
        opt.step(closure)
        return float(self.T.item())


# ── Predict (logit-based) ──────────────────────────────────────────────────────

def to_dev(batch: dict, dev: torch.device) -> dict:
    return {k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader,
                   dev: torch.device, use_amp: bool = True) -> pd.DataFrame:
    """Returns raw logits (NOT sigmoid). Use for temperature scaling."""
    model.eval()
    rows = []
    ctx = get_amp_ctx(dev, use_amp)
    for batch in loader:
        bd = to_dev(batch, dev)
        with ctx:
            logit = model(bd["front"], bd["top"], bd["geom_feat"],
                          bd.get("collapse_margin"))["logit"].cpu().numpy()
        rows.extend({"id": i, "logit": float(v)}
                    for i, v in zip(batch["id"], logit))
    return pd.DataFrame(rows)


@torch.no_grad()
def predict_with_tta(model: nn.Module, data_root: str, df: pd.DataFrame,
                     sm: dict, sz: int, dev: torch.device,
                     batch_size: int, num_workers: int, checkerboard: bool,
                     temperature: float, use_amp: bool = True) -> pd.DataFrame:
    """
    6-augmentation TTA. Averages logits across augmentations, then applies
    temperature scaling ONCE, then sigmoid.
    """
    val_tf  = get_val_transforms(sz)
    pm      = pin_mem(dev)
    all_logits: list[pd.Series] = []

    for tta_idx in range(_NUM_TTA):
        ds = DualViewDataset(data_root, df, sm, val_tf, val_tf,
                             checkerboard=checkerboard, tta_aug=tta_idx)
        ld = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=pm,
                        worker_init_fn=_worker_init_fn)
        preds = predict_logits(model, ld, dev, use_amp)
        all_logits.append(preds.set_index("id")["logit"])

    avg_logits = pd.concat(all_logits, axis=1).mean(axis=1)
    # Apply temperature once, then sigmoid
    calibrated = torch.sigmoid(
        torch.tensor(avg_logits.values, dtype=torch.float32) / temperature
    ).numpy()

    return pd.DataFrame({"id": avg_logits.index, "pred": calibrated})


# ── Train one fold ─────────────────────────────────────────────────────────────

def fit_fold(cfg: dict, tr_df: pd.DataFrame, va_df: pd.DataFrame,
             sm: dict, fold_dir: Path) -> dict:
    dev = get_device()
    pm  = pin_mem(dev)
    fold_dir = Path(fold_dir); fold_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.get("seed", 42))

    sz = cfg["image_size"]
    nw = cfg.get("num_workers", 0)

    tr_ds = DualViewDataset(cfg["data_root"], tr_df, sm,
                            get_train_transforms(sz), get_train_transforms(sz),
                            cfg.get("checkerboard", True))
    va_ds = DualViewDataset(cfg["data_root"], va_df, sm,
                            get_val_transforms(sz), get_val_transforms(sz),
                            cfg.get("checkerboard", True))

    tr_ld = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True,
                       num_workers=nw, pin_memory=pm, drop_last=True,
                       worker_init_fn=_worker_init_fn)
    va_ld = DataLoader(va_ds, batch_size=max(cfg["batch_size"], 8), shuffle=False,
                       num_workers=nw, pin_memory=pm)

    model = Model(cfg["backbone"], cfg.get("pretrained", True),
                  emb=cfg.get("emb", 768),
                  grad_checkpoint=cfg.get("grad_checkpoint", False)).to(dev)

    opt   = AdamW(get_llrd_param_groups(model, cfg["lr"], cfg["weight_decay"]),
                  lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs = cfg["epochs"]
    sched  = get_cosine_warmup_scheduler(opt,
                                          warmup_epochs=cfg.get("warmup_epochs", 3),
                                          total_epochs=epochs)

    use_amp = (dev.type == "cuda") and cfg.get("amp", True)
    scaler  = torch.amp.GradScaler("cuda", enabled=use_amp)
    use_ema = cfg.get("ema", True)
    ema     = ModelEMA(model, cfg.get("ema_decay", 0.9998)) if use_ema else None

    # SWA: start from last 20% of training
    use_swa = cfg.get("swa", False)
    if use_swa:
        swa_model = AveragedModel(model)
        swa_start = max(1, int(epochs * 0.80))
        swa_sched  = SWALR(opt, swa_lr=cfg["lr"] * 0.05)

    hard_lv     = cfg.get("hard_label_val", 0.99)
    motion_w    = cfg.get("motion_w", 0.0)
    onset_w     = cfg.get("onset_w",  0.0)
    sev_w       = cfg.get("sev_w",    0.0)
    focal_gamma = cfg.get("focal_gamma", 0.0)

    best_ll, best_state, patience_cnt = float("inf"), None, 0
    patience = cfg.get("patience", 8)
    start_ep = 0

    # ── Resume from epoch checkpoint if it exists ──────────────────────────────
    ckpt_path = fold_dir / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        if ema is not None and ckpt.get("ema") is not None:
            ema.module.load_state_dict(ckpt["ema"])
        start_ep     = ckpt["epoch"] + 1
        best_ll      = ckpt["best_ll"]
        best_state   = ckpt["best_state"]
        patience_cnt = ckpt["patience_cnt"]
        print(f"  Resumed from epoch {start_ep} (best_ll={best_ll:.6f})")

    for ep in range(start_ep, epochs):
        model.train()
        ep_loss = 0.0

        for batch in tqdm(tr_ld, desc=f"ep {ep+1}/{epochs}", leave=False):
            batch = to_dev(batch, dev)
            opt.zero_grad(set_to_none=True)
            amp_ctx = get_amp_ctx(dev, use_amp)
            with amp_ctx:
                out  = model(batch["front"], batch["top"],
                             batch["geom_feat"], batch["collapse_margin"])
                loss = compute_loss(out, batch,
                                    hard_label_val=hard_lv,
                                    motion_w=motion_w, onset_w=onset_w, sev_w=sev_w,
                                    focal_gamma=focal_gamma)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if ema is not None:
                ema.update(model)
            ep_loss += loss.item()

        # SWA update
        if use_swa and ep >= swa_start:
            swa_model.update_parameters(model)
            swa_sched.step()
        else:
            sched.step()

        # Validation with EMA model
        eval_model = ema.module if ema is not None else model
        preds  = predict_logits(eval_model, va_ld, dev, use_amp)
        merged = va_df[["id", "label_int"]].merge(preds, on="id", how="left")
        probs  = torch.sigmoid(torch.tensor(merged["logit"].values,
                                            dtype=torch.float32)).numpy()
        ll  = log_loss(merged["label_int"].values, probs, labels=[0, 1])
        lr_cur = opt.param_groups[-1]["lr"]
        print(f"ep={ep+1:02d} loss={ep_loss/len(tr_ld):.4f} "
              f"val_ll={ll:.6f} lr={lr_cur:.2e}"
              + (" *" if ll < best_ll else ""))

        if ll < best_ll:
            best_ll = ll
            src = ema.module if ema is not None else model
            best_state = {k: v.detach().cpu().clone()
                          for k, v in src.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"  Early stop at ep {ep+1}")
                break

        # ── Save epoch checkpoint (overwrite each epoch) ───────────────────────
        torch.save({
            "epoch":        ep,
            "model":        model.state_dict(),
            "optimizer":    opt.state_dict(),
            "scheduler":    sched.state_dict(),
            "scaler":       scaler.state_dict(),
            "ema":          ema.module.state_dict() if ema is not None else None,
            "best_ll":      best_ll,
            "best_state":   best_state,
            "patience_cnt": patience_cnt,
        }, ckpt_path)

    # SWA: update BN stats before using
    if use_swa:
        update_bn(tr_ld, swa_model, device=dev)
        final_model = swa_model.module
    else:
        final_model = Model(cfg["backbone"], pretrained=False,
                            emb=cfg.get("emb", 768)).to(dev)
        final_model.load_state_dict(best_state)

    final_model.eval()

    # Fit temperature scaling on validation logits
    logit_rows = []
    with torch.no_grad():
        for batch in va_ld:
            bd = to_dev(batch, dev)
            lg = final_model(bd["front"], bd["top"], bd["geom_feat"],
                             bd["collapse_margin"])["logit"].cpu().numpy()
            logit_rows.extend(zip(batch["id"], lg.tolist()))

    lg_df  = pd.DataFrame(logit_rows, columns=["id", "logit"])
    merged = va_df[["id", "label_int"]].merge(lg_df, on="id", how="left")
    ts     = TempScaler()
    temp   = ts.fit(merged["logit"].values.astype(np.float32),
                    merged["label_int"].values.astype(np.float32))
    cal    = torch.sigmoid(
        torch.tensor(merged["logit"].values / temp, dtype=torch.float32)
    ).numpy()
    ll_cal = log_loss(merged["label_int"].values, cal, labels=[0, 1])

    # Save
    if use_swa:
        torch.save(swa_model.module.state_dict(), fold_dir / "best_model.pt")
    else:
        torch.save(best_state, fold_dir / "best_model.pt")
    json.dump({"temperature": temp, "valid_logloss": ll_cal},
              open(fold_dir / "temperature.json", "w"), indent=2)

    oof = merged[["id", "label_int"]].copy()
    oof["pred_cal"] = cal
    oof["source_domain"] = va_df["source_domain"].values
    oof.to_csv(fold_dir / "oof_valid.csv", index=False)

    # Remove epoch checkpoint — fold is complete
    if ckpt_path.exists():
        ckpt_path.unlink()

    print(f"  best_ll={best_ll:.6f}  temp_scaled={ll_cal:.6f}  T={temp:.4f}")
    return {"valid_logloss": ll_cal, "temperature": temp}


# ── CV workflow ────────────────────────────────────────────────────────────────

def run_cv(cfg: dict):
    set_seed(cfg.get("seed", 42))
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    tr, de, te = prepare(cfg["data_root"], cfg.get("motion_csv"))
    pooled = pd.concat([tr, de], ignore_index=True)
    cl     = build_clusters(cfg["data_root"], tr, de)
    pooled = pooled.merge(cl, on="id", how="left")
    y      = pooled["label_int"].astype(str) + "_" + pooled["source_domain"].astype(str)
    groups = pooled["geometry_cluster"].astype(int).values
    sm     = split_map(tr, de, te)
    sgkf   = StratifiedGroupKFold(n_splits=cfg["num_folds"],
                                   shuffle=True, random_state=cfg["seed"])

    summaries, oofs = [], []
    for fold, (ti, vi) in enumerate(sgkf.split(pooled, y, groups), 1):
        fold_dir = out / f"fold_{fold}"
        done_marker = fold_dir / "temperature.json"

        # ── Skip completed folds ───────────────────────────────────────────────
        if done_marker.exists():
            print(f"\n===== Fold {fold}/{cfg['num_folds']} — already done, skipping =====")
            m = json.load(open(done_marker))
            m["fold"] = fold; summaries.append(m)
            oof = pd.read_csv(fold_dir / "oof_valid.csv")
            oof["fold"] = fold; oofs.append(oof)
            continue

        print(f"\n===== Fold {fold}/{cfg['num_folds']} =====")
        m = fit_fold(cfg,
                     pooled.iloc[ti].reset_index(drop=True),
                     pooled.iloc[vi].reset_index(drop=True),
                     sm, fold_dir)
        m["fold"] = fold; summaries.append(m)
        oof = pd.read_csv(fold_dir / "oof_valid.csv")
        oof["fold"] = fold; oofs.append(oof)
        gc.collect()

    pd.DataFrame(summaries).to_csv(out / "cv_summary.csv", index=False)
    oof_all = pd.concat(oofs, ignore_index=True)
    oof_all.to_csv(out / "oof_all.csv", index=False)

    dev_oof = oof_all[oof_all["source_domain"] == 1]
    if not dev_oof.empty:
        ll = log_loss(dev_oof["label_int"].values, dev_oof["pred_cal"].values, labels=[0, 1])
        print(f"\nDEV OOF LogLoss = {ll:.6f}")
    full_ll = log_loss(oof_all["label_int"].values, oof_all["pred_cal"].values, labels=[0, 1])
    print(f"Full OOF LogLoss = {full_ll:.6f}")


# ── Submission workflow ────────────────────────────────────────────────────────

def run_submission(cfg: dict, run_dir: str | Path):
    """
    Correct pipeline:
      load best_model.pt
      → collect raw logits (no sigmoid)
      → average logits across TTA (6 augmentations)
      → apply temperature scaling ONCE
      → apply sigmoid
      → clip to [1e-15, 1 - 1e-15]
      → OOF-weighted ensemble across folds
      → save submission.csv
    """
    run_dir = Path(run_dir)
    tr, de, te = prepare(cfg["data_root"], cfg.get("motion_csv"))
    sm  = split_map(tr, de, te)
    dev = get_device()
    use_amp = (dev.type == "cuda") and cfg.get("amp", True)

    folds = sorted(p for p in run_dir.iterdir()
                   if p.is_dir() and p.name.startswith("fold_"))
    if not folds:
        raise RuntimeError(f"No fold_* directories found in {run_dir}")

    raw_weights = []
    for fd in folds:
        meta = json.load(open(fd / "temperature.json"))
        ll   = meta.get("valid_logloss", 1.0)
        raw_weights.append(1.0 / max(ll, 1e-8))
        print(f"  {fd.name}: valid_ll={ll:.6f}  weight={raw_weights[-1]:.2f}")

    total_w      = sum(raw_weights)
    fold_weights = [w / total_w for w in raw_weights]
    print(f"Normalized weights: {[f'{w:.4f}' for w in fold_weights]}")

    use_tta  = cfg.get("tta", True)
    sz       = cfg["image_size"]
    weighted = None

    for fd, w in zip(folds, fold_weights):
        m = Model(cfg["backbone"], pretrained=False, emb=cfg.get("emb", 768)).to(dev)
        m.load_state_dict(torch.load(fd / "best_model.pt",
                                     map_location=dev, weights_only=False))
        m.eval()
        temp = json.load(open(fd / "temperature.json"))["temperature"]

        if use_tta:
            preds = predict_with_tta(
                m, cfg["data_root"], te, sm, sz, dev,
                cfg["batch_size"], cfg.get("num_workers", 0),
                cfg.get("checkerboard", True), temperature=temp, use_amp=use_amp)
            p = preds["pred"].values
        else:
            val_tf = get_val_transforms(sz)
            pm     = pin_mem(dev)
            te_ds  = DualViewDataset(cfg["data_root"], te, sm, val_tf, val_tf,
                                     cfg.get("checkerboard", True))
            te_ld  = DataLoader(te_ds, batch_size=max(cfg["batch_size"], 8),
                                shuffle=False, num_workers=cfg.get("num_workers", 0),
                                pin_memory=pm)
            raw_preds = predict_logits(m, te_ld, dev, use_amp)
            p = torch.sigmoid(
                torch.tensor(raw_preds["logit"].values / temp, dtype=torch.float32)
            ).numpy()

        # Safe clipping for LogLoss
        p = np.clip(p, 1e-15, 1 - 1e-15)

        if weighted is None:
            weighted = pd.DataFrame({"id": preds["id"] if use_tta else raw_preds["id"]})
            weighted["unstable_prob"] = p * w
        else:
            weighted["unstable_prob"] += p * w

        del m; gc.collect()

    weighted["stable_prob"] = 1.0 - weighted["unstable_prob"]
    out_path = run_dir / "submission.csv"
    weighted[["id", "unstable_prob", "stable_prob"]].to_csv(out_path, index=False)
    p_min = weighted["unstable_prob"].min()
    p_max = weighted["unstable_prob"].max()
    print(f"Saved: {out_path}  (unstable: {p_min:.4f} ~ {p_max:.4f})")
