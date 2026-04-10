"""
run_kaggle.py — Kaggle 전용 실행 파일

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Kaggle 데이터셋 업로드 구조 (최초 1회 준비)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[Dataset 1] 대회 데이터 — 이름: "dacon-structural"
  open/
  ├── train/       ← 샘플별 front.png, top.png, simulation.mp4
  ├── dev/
  ├── test/
  ├── train.csv
  ├── dev.csv
  ├── sample_submission.csv
  └── motion_targets.csv   ← 로컬에서 생성한 파일 포함

[Dataset 2] 모델 코드 — 이름: "structural-code"
  model/
  ├── train.py
  ├── camera_norm.py
  ├── physics_feat.py
  └── ensemble.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Kaggle 노트북 설정
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Accelerator : GPU T4 x1 (또는 P100)
  Persistence : Files  ← 세션 끊겨도 /kaggle/working/ 유지
  Internet    : On     ← timm 사전학습 가중치 다운로드용

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
이 파일 실행 방법 (노트북 셀에 붙여넣기)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  !pip install -q timm albumentations
  !python /kaggle/input/structural-code/model/run_kaggle.py
"""
import os, sys
from pathlib import Path

# ── 경로 자동 탐지 ─────────────────────────────────────────────────────────────

def find_data_root() -> str:
    """train.csv + dev.csv + sample_submission.csv 가 있는 폴더를 자동으로 찾습니다."""
    import glob
    for csv_path in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        parent = Path(csv_path).parent
        if (parent / "dev.csv").exists() and (parent / "sample_submission.csv").exists():
            return str(parent)
    raise FileNotFoundError(
        "/kaggle/input/ 아래에서 train.csv / dev.csv / sample_submission.csv 를 찾지 못했습니다.\n"
        "데이터셋이 올바르게 추가됐는지 확인하세요: !ls /kaggle/input/"
    )

def find_motion_csv(data_root: str) -> str | None:
    """motion_targets.csv 위치를 자동으로 찾습니다 (없으면 None)."""
    import glob
    candidates = glob.glob("/kaggle/input/**/motion_targets.csv", recursive=True)
    if candidates:
        return candidates[0]
    # 데이터 루트와 같은 폴더에 있을 경우
    local = Path(data_root) / "motion_targets.csv"
    return str(local) if local.exists() else None

DATA_ROOT  = find_data_root()
MOTION_CSV = find_motion_csv(DATA_ROOT)
OUT_DIR    = "/kaggle/working/runs/main"

# 코드 경로를 Python 모듈 검색 경로에 추가 (이 파일 기준으로 자동 설정)
sys.path.insert(0, str(Path(__file__).parent))

from train import run_cv, run_submission, get_device, set_seed

import torch
_dev = get_device()

# ── 모델 설정 (T4/P100 16GB 기준) ─────────────────────────────────────────────
# DINOv2 ViT-L 메모리 사용량 (CUDA, grad_checkpoint=True 기준):
#   224px bs=8  → ~8GB   (빠름, 성능 다소 낮음)
#   336px bs=4  → ~12GB  (권장 ★)
#   448px bs=2  → ~15GB  (고성능, T4/P100 한계치)
#   518px bs=2  → ~18GB  → T4/P100 OOM 위험

cfg = {
    "data_root":       DATA_ROOT,
    "out_dir":         OUT_DIR,
    "motion_csv":      MOTION_CSV,

    # ── 모델 ──────────────────────────────────────────────────────────────────
    "backbone":        "dinov2_large",   # DINOv2 ViT-L/14
    "emb":             768,
    "pretrained":      True,
    "grad_checkpoint": True,             # 메모리 절약 필수

    # ── 입력 해상도 ────────────────────────────────────────────────────────────
    # VRAM 여유에 따라 조정:
    #   T4/P100 16GB → 336px 권장, 448px 가능 (아슬아슬)
    #   A100 40GB    → 518px 가능
    "image_size":      336,

    # ── 학습 ──────────────────────────────────────────────────────────────────
    "batch_size":      4,
    "num_workers":     2,               # Kaggle: CPU 2개 사용
    "epochs":          30,
    "warmup_epochs":   3,
    "lr":              5e-5,
    "weight_decay":    1e-4,
    "num_folds":       5,
    "seed":            42,
    "patience":        10,

    # ── 레이블 전략 ────────────────────────────────────────────────────────────
    "hard_label_val":  0.99,

    # ── 보조 손실 비활성화 ─────────────────────────────────────────────────────
    "motion_w": 0.0,
    "onset_w":  0.0,
    "sev_w":    0.0,

    # ── Focal loss ─────────────────────────────────────────────────────────────
    "focal_gamma": 1.0,

    # ── 안정성 ────────────────────────────────────────────────────────────────
    "amp":          True,
    "ema":          True,
    "ema_decay":    0.9998,
    "swa":          False,
    "checkerboard": True,

    # ── 추론 ──────────────────────────────────────────────────────────────────
    "tta": True,
}


if __name__ == "__main__":
    # 출력 디렉토리 생성
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    set_seed(cfg["seed"])

    print(f"Device     : {_dev}  ({torch.cuda.get_device_name() if _dev.type == 'cuda' else 'N/A'})")
    if _dev.type == "cuda":
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"VRAM       : {vram:.1f} GB")
        if vram < 14:
            print("  ※ VRAM < 14GB — image_size를 224px로 낮추는 것을 권장합니다.")
            cfg["image_size"] = 224
            cfg["batch_size"] = 8
    print(f"Backbone   : {cfg['backbone']}  @ {cfg['image_size']}px  bs={cfg['batch_size']}")
    print(f"Data       : {DATA_ROOT}")
    print(f"Output     : {OUT_DIR}\n")

    # 1. 5-Fold CV 학습 (완료된 폴드는 자동 스킵)
    print("▶ 5-Fold CV 학습 시작 ...")
    run_cv(cfg)

    # 2. 제출 파일 생성
    print("\n▶ 제출 파일 생성 중 ...")
    run_submission(cfg, OUT_DIR)

    sub_path = Path(OUT_DIR) / "submission.csv"
    print(f"\n✓ 완료!  →  {sub_path}")
    print("   Kaggle Output 탭에서 submission.csv를 다운로드하세요.")
