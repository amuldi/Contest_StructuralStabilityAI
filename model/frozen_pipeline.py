from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from camera_norm import CheckerboardTopNormalizer
from physics_feat import FEATURE_NAMES, collapse_margin, extract_geometry_features


DATA_ROOT = Path("/Users/jsh/Desktop/output/대회/구조물 안정성 물리 추론 AI 경진대회/open")
RUN_DIR = Path("./runs/frozen_embed")
BACKBONE = "tf_efficientnetv2_s.in21k_ft_in1k"
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0

MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


@dataclass
class SplitBundle:
    name: str
    frame: pd.DataFrame


class EmbedDataset(Dataset):
    def __init__(self, root: Path, split: str, frame: pd.DataFrame):
        self.root = root
        self.split = split
        self.frame = frame.reset_index(drop=True)
        self.top_norm = CheckerboardTopNormalizer()

    def __len__(self) -> int:
        return len(self.frame)

    def _load_rgb(self, sid: str, view: str) -> np.ndarray:
        path = self.root / self.split / sid / f"{view}.png"
        img = Image.open(path).convert("RGB")
        if view == "top":
            img = self.top_norm.normalize(path, img)
        return np.asarray(img)

    def _tensorize(self, rgb: np.ndarray, view: str) -> torch.Tensor:
        if view == "front":
            rgb = rgb[80:320, 96:288]
        else:
            rgb = rgb[96:288, 96:288]
        rgb = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        ten = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return (ten - MEAN) / STD

    def __getitem__(self, idx: int) -> dict:
        row = self.frame.iloc[idx]
        sid = row["id"]

        front_rgb = self._load_rgb(sid, "front")
        top_rgb = self._load_rgb(sid, "top")
        geom = extract_geometry_features(front_rgb, top_rgb)
        geom_vec = np.array(
            [geom[name] for name in FEATURE_NAMES] + [collapse_margin(geom)],
            dtype=np.float32,
        )

        return {
            "id": sid,
            "front": self._tensorize(front_rgb, "front"),
            "top": self._tensorize(top_rgb, "top"),
            "geom": torch.from_numpy(geom_vec),
        }


def collate(batch: list[dict]) -> dict:
    return {
        "id": [item["id"] for item in batch],
        "front": torch.stack([item["front"] for item in batch]),
        "top": torch.stack([item["top"] for item in batch]),
        "geom": torch.stack([item["geom"] for item in batch]),
    }


def build_backbone() -> torch.nn.Module:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0, global_pool="avg")
    model.eval()
    return model


@torch.no_grad()
def extract_features(root: Path, split: str, frame: pd.DataFrame, out_dir: Path) -> tuple[np.ndarray, list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"{split}_{BACKBONE.replace('.', '_')}.npz"
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        return cached["features"], cached["ids"].tolist()

    ds = EmbedDataset(root, split, frame)
    ld = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate)
    model = build_backbone()

    feats = []
    ids = []
    for step, batch in enumerate(ld, start=1):
        front = model(batch["front"]).cpu().numpy()
        top = model(batch["top"]).cpu().numpy()
        geom = batch["geom"].cpu().numpy()
        feats.append(np.concatenate([front, top, geom], axis=1).astype(np.float32))
        ids.extend(batch["id"])
        if step % 10 == 0 or step == len(ld):
            print(f"[{split}] batch {step}/{len(ld)}", flush=True)

    feat_arr = np.concatenate(feats, axis=0)
    np.savez_compressed(cache_path, features=feat_arr, ids=np.array(ids, dtype=object))
    return feat_arr, ids


def build_models() -> dict[str, object]:
    return {
        "logreg": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=4000, C=1.0, solver="lbfgs")),
            ]
        ),
        "knn_pca": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=256, random_state=42)),
                ("clf", KNeighborsClassifier(n_neighbors=15, weights="distance")),
            ]
        ),
        "rf": RandomForestClassifier(
            n_estimators=600,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "et": ExtraTreesClassifier(
            n_estimators=1000,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        ),
    }


def evaluate_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
) -> tuple[dict[str, object], pd.DataFrame]:
    rows = []
    fitted = {}
    for name, model in build_models().items():
        print(f"fit {name}", flush=True)
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_valid)[:, 1]
        score = log_loss(y_valid, prob, labels=[0, 1])
        acc = accuracy_score(y_valid, prob >= 0.5)
        rows.append({"model": name, "logloss": score, "accuracy": acc})
        fitted[name] = model
        print(f"  {name}: logloss={score:.6f} acc={acc:.4f}", flush=True)
    metrics = pd.DataFrame(rows).sort_values("logloss").reset_index(drop=True)
    return fitted, metrics


def blend_predictions(models: dict[str, object], metrics: pd.DataFrame, X: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    weights = {}
    total = 0.0
    for row in metrics.itertuples(index=False):
        w = 1.0 / max(row.logloss, 1e-6)
        weights[row.model] = w
        total += w
    for name in weights:
        weights[name] /= total

    blended = np.zeros(len(X), dtype=np.float64)
    for name, model in models.items():
        blended += model.predict_proba(X)[:, 1] * weights[name]
    return np.clip(blended, 1e-6, 1 - 1e-6), weights


def fit_full_and_predict(
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_test: np.ndarray,
    selected_models: list[str],
) -> dict[str, np.ndarray]:
    preds = {}
    model_defs = build_models()
    for name in selected_models:
        model = model_defs[name]
        print(f"refit {name} on all labeled data", flush=True)
        model.fit(X_labeled, y_labeled)
        preds[name] = model.predict_proba(X_test)[:, 1]
    return preds


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_ROOT / "train.csv")
    dev_df = pd.read_csv(DATA_ROOT / "dev.csv")
    test_df = pd.read_csv(DATA_ROOT / "sample_submission.csv")

    X_train, ids_train = extract_features(DATA_ROOT, "train", train_df, RUN_DIR / "features")
    X_dev, ids_dev = extract_features(DATA_ROOT, "dev", dev_df, RUN_DIR / "features")
    X_test, ids_test = extract_features(DATA_ROOT, "test", test_df, RUN_DIR / "features")

    assert ids_train == train_df["id"].tolist()
    assert ids_dev == dev_df["id"].tolist()
    assert ids_test == test_df["id"].tolist()

    y_train = (train_df["label"] == "unstable").astype(int).values
    y_dev = (dev_df["label"] == "unstable").astype(int).values

    fitted, metrics = evaluate_models(X_train, y_train, X_dev, y_dev)
    metrics.to_csv(RUN_DIR / "dev_metrics.csv", index=False)

    dev_blend, weights = blend_predictions(fitted, metrics, X_dev)
    blend_ll = log_loss(y_dev, dev_blend, labels=[0, 1])
    blend_acc = accuracy_score(y_dev, dev_blend >= 0.5)
    print(f"blend: logloss={blend_ll:.6f} acc={blend_acc:.4f}", flush=True)

    selected = metrics.head(min(3, len(metrics)))["model"].tolist()
    test_parts = fit_full_and_predict(
        np.concatenate([X_train, X_dev], axis=0),
        np.concatenate([y_train, y_dev], axis=0),
        X_test,
        selected,
    )

    use_weights = {name: weights[name] for name in selected}
    norm = sum(use_weights.values())
    use_weights = {name: value / norm for name, value in use_weights.items()}

    test_pred = np.zeros(len(X_test), dtype=np.float64)
    for name in selected:
        test_pred += test_parts[name] * use_weights[name]
    test_pred = np.clip(test_pred, 1e-6, 1 - 1e-6)

    submission = pd.DataFrame(
        {
            "id": test_df["id"],
            "unstable_prob": test_pred,
            "stable_prob": 1.0 - test_pred,
        }
    )
    submission.to_csv(RUN_DIR / "submission.csv", index=False)

    with open(RUN_DIR / "summary.json", "w") as f:
        json.dump(
            {
                "backbone": BACKBONE,
                "dev_metrics": metrics.to_dict(orient="records"),
                "blend_logloss": blend_ll,
                "blend_accuracy": float(blend_acc),
                "selected_models": selected,
                "weights": use_weights,
            },
            f,
            indent=2,
        )

    print(f"saved {RUN_DIR / 'submission.csv'}", flush=True)


if __name__ == "__main__":
    main()
