"""
run.py — Optimized runner targeting LogLoss ≤ 0.05 (OOF)

  - Logit-based inference (no sigmoid roundtrip)
  - Auxiliary losses DISABLED (motion_w=onset_w=sev_w=0)
    → hard labels + motion regression is contradictory
  - focal_gamma=1.0: stronger gradient on hard examples
  - Probability clipped at 1e-15 for safe LogLoss
  - SWA option: swa=True for better generalization (optional, slower)
  - Multi-seed ensemble: run this script with seed=42,123,777 then ensemble

Device-adaptive backbone (same as run_v3.py):
  CUDA ≥16GB → DINOv2 ViT-L/14 @ 518px  (best score)
  MPS (Apple) → EfficientNet-V2-L @ 224px (fastest on M-series)
  CPU         → EfficientNet-V2-S @ 224px
"""
import os, sys
import torch
from pathlib import Path

DATA_ROOT  = "/Users/jsh/Desktop/output/대회/구조물 안정성 물리 추론 AI 경진대회/open"
MOTION_CSV = "./motion_targets.csv"
OUT_DIR    = "./runs/main"

sys.path.insert(0, str(Path(__file__).parent))
from train import run_cv, run_submission, get_device, set_seed


def env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return default if v is None else int(v)


def env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return default if v is None else float(v)


def env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.lower() in {"1", "true", "yes", "y", "on"}

# ── Device-adaptive settings ───────────────────────────────────────────────────
_dev = get_device()

if _dev.type == "cuda":
    _BACKBONE   = "dinov2_large"
    _IMG_SIZE   = 518
    _BATCH      = 4
    _LR         = 5e-5
    _GRAD_CKPT  = True
    _EPOCHS     = 30
    _WARMUP     = 3
    _FOLDS      = 5
    _PATIENCE   = 10
    _WORKERS    = 4
elif _dev.type == "mps":
    _BACKBONE   = "efficientnet_v2_l"
    _IMG_SIZE   = 224
    _BATCH      = 16
    _LR         = 1e-4
    _GRAD_CKPT  = False
    _EPOCHS     = 20
    _WARMUP     = 2
    _FOLDS      = 5
    _PATIENCE   = 6
    _WORKERS    = 0
else:
    _BACKBONE   = "efficientnet_v2_s"
    _IMG_SIZE   = 224
    _BATCH      = 4
    _LR         = 2e-4
    _GRAD_CKPT  = False
    _EPOCHS     = 20
    _WARMUP     = 2
    _FOLDS      = 5
    _PATIENCE   = 6
    _WORKERS    = 0

_RUN_MODE = env_str("RUN_MODE", "full")
_IS_FAST  = _RUN_MODE == "fast"

cfg = {
    "data_root":      env_str("DATA_ROOT", DATA_ROOT),
    "out_dir":        env_str("OUT_DIR", OUT_DIR),
    "motion_csv":     env_str("MOTION_CSV", MOTION_CSV),

    # ── Model ─────────────────────────────────────────────────────────────────
    "backbone":       env_str("BACKBONE", _BACKBONE),
    "emb":            768,
    "pretrained":     True,
    "grad_checkpoint": env_bool("GRAD_CHECKPOINT", _GRAD_CKPT),

    # ── Input ─────────────────────────────────────────────────────────────────
    "image_size":     env_int("IMAGE_SIZE", _IMG_SIZE),

    # ── Training ──────────────────────────────────────────────────────────────
    "batch_size":     env_int("BATCH_SIZE", _BATCH),
    "num_workers":    env_int("NUM_WORKERS", 0 if _IS_FAST else _WORKERS),
    "epochs":         env_int("EPOCHS", 10 if _IS_FAST else _EPOCHS),
    "warmup_epochs":  env_int("WARMUP_EPOCHS", 1 if _IS_FAST else _WARMUP),
    "lr":             env_float("LR", _LR),
    "weight_decay":   1e-4,
    "num_folds":      env_int("NUM_FOLDS", 2 if _IS_FAST else _FOLDS),
    "seed":           env_int("SEED", 42),
    "patience":       env_int("PATIENCE", 3 if _IS_FAST else _PATIENCE),

    # ── Label strategy ────────────────────────────────────────────────────────
    # Motion analysis: TRAIN labels are 100% cleanly separable.
    # 0.99/0.01 hard labels give strong, consistent gradient signal.
    "hard_label_val": env_float("HARD_LABEL_VAL", 0.99),

    # ── Auxiliary losses: DISABLED ────────────────────────────────────────────
    # With hard_label_val=0.99, motion regression targets are meaningless.
    # DEV has no motion/onset/severity data → only adds gradient noise.
    "motion_w": env_float("MOTION_W", 0.0),
    "onset_w":  env_float("ONSET_W", 0.0),
    "sev_w":    env_float("SEV_W", 0.0),

    # ── Focal loss ────────────────────────────────────────────────────────────
    # gamma=1.0: mild focal weighting — emphasises uncertain examples
    # without over-suppressing easy samples (more stable than gamma=2).
    "focal_gamma": env_float("FOCAL_GAMMA", 1.0),

    # ── Stability ─────────────────────────────────────────────────────────────
    "amp":       env_bool("AMP", True),
    "ema":       env_bool("EMA", True),
    "ema_decay": env_float("EMA_DECAY", 0.9998),
    "swa":       env_bool("SWA", False),
    "checkerboard": env_bool("CHECKERBOARD", True),

    # ── Inference ─────────────────────────────────────────────────────────────
    "tta": env_bool("TTA", True),
}


if __name__ == "__main__":
    set_seed(cfg["seed"])
    print(f"Device  : {_dev}")
    print(f"Mode    : {_RUN_MODE}")
    print(f"Backbone: {cfg['backbone']}  @ {cfg['image_size']}px  bs={cfg['batch_size']}")
    print(f"Epochs  : {cfg['epochs']}  folds={cfg['num_folds']}  workers={cfg['num_workers']}")
    print(f"Labels  : hard {cfg['hard_label_val']}/{round(1-cfg['hard_label_val'],3)}")
    print(f"Aux loss: motion={cfg['motion_w']}  onset={cfg['onset_w']}  sev={cfg['sev_w']}")
    print(f"Focal γ : {cfg['focal_gamma']}")
    print(f"Data    : {cfg['data_root']}\n")

    print("▶ 5-Fold CV training ...")
    run_cv(cfg)

    print("\n▶ Generating submission ...")
    run_submission(cfg, cfg["out_dir"])

    print(f"\n✓ Done!  submission.csv → {cfg['out_dir']}/submission.csv")
    print("\nTo further improve: run with seed=123 and seed=777, then:")
    print("  python model/ensemble.py \\")
    print("      --runs runs/s42 runs/s123 runs/s777 \\")
    print("      --out  runs/ensemble_v4.csv")
