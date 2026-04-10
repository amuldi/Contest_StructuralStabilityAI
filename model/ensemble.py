"""
ensemble.py — 여러 run 디렉토리의 submission.csv를 가중 앙상블

사용법:
    python model/ensemble.py \
        --runs runs/v2 runs/v3 \
        --weights 0.3 0.7 \
        --out runs/ensemble_submission.csv

가중치 미지정 시: OOF logloss 기반 자동 계산 (1/logloss)
"""
import argparse, json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import log_loss


def load_oof_logloss(run_dir: Path) -> float:
    """해당 run의 OOF 전체 logloss 계산."""
    oof_path = run_dir / "oof_all.csv"
    if not oof_path.exists():
        return 1.0
    oof = pd.read_csv(oof_path)
    if "pred_cal" not in oof.columns or "label_int" not in oof.columns:
        return 1.0
    return log_loss(oof["label_int"], oof["pred_cal"], labels=[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs",    nargs="+", required=True, help="run 디렉토리 목록")
    ap.add_argument("--weights", nargs="+", type=float,    default=None,
                    help="각 run의 가중치 (미지정 시 1/OOF-logloss 자동)")
    ap.add_argument("--out",     default="runs/ensemble_submission.csv")
    args = ap.parse_args()

    run_dirs = [Path(r) for r in args.runs]

    # ── 가중치 결정 ────────────────────────────────────────────────────────────
    if args.weights:
        weights = np.array(args.weights, dtype=np.float64)
    else:
        oof_losses = []
        for rd in run_dirs:
            ll = load_oof_logloss(rd)
            print(f"  {rd.name}: OOF logloss = {ll:.6f}")
            oof_losses.append(ll)
        raw_w = 1.0 / np.array(oof_losses, dtype=np.float64)
        weights = raw_w / raw_w.sum()

    weights = weights / weights.sum()
    print(f"\n정규화 가중치: {[f'{w:.4f}' for w in weights]}")

    # ── 앙상블 ─────────────────────────────────────────────────────────────────
    weighted_unstable = None
    ref_ids = None

    for rd, w in zip(run_dirs, weights):
        sub_path = rd / "submission.csv"
        if not sub_path.exists():
            raise FileNotFoundError(f"submission.csv not found in {rd}")
        sub = pd.read_csv(sub_path)

        if ref_ids is None:
            ref_ids = sub["id"].values
            weighted_unstable = sub["unstable_prob"].values * w
        else:
            # ID 순서 정렬
            sub = sub.set_index("id").loc[ref_ids].reset_index()
            weighted_unstable += sub["unstable_prob"].values * w

    weighted_unstable = np.clip(weighted_unstable, 1e-15, 1 - 1e-15)
    out_df = pd.DataFrame({
        "id":            ref_ids,
        "unstable_prob": weighted_unstable,
        "stable_prob":   1.0 - weighted_unstable,
    })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"\n✓ 앙상블 완료: {out_path}")
    print(f"  unstable_prob 범위: {weighted_unstable.min():.4f} ~ {weighted_unstable.max():.4f}")


if __name__ == "__main__":
    main()
