"""Training, benchmarking, evaluation plotting, and inference for static hand gestures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import csv
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.dataset_bootstrap import ensure_baseline_dataset
from core.features import augment_feature_vector, mirror_features


@dataclass
class PredictionResult:
    """Static gesture classification output."""

    label: str
    confidence: float


def load_dataset_csv(csv_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load (X, y) from gestures CSV file."""
    csv_path = Path(csv_path)
    labels: List[str] = []
    features: List[List[float]] = []

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Dataset {csv_path} is empty.")
        for row in reader:
            if len(row) != 43:
                continue
            labels.append(row[0].strip())
            features.append([float(v) for v in row[1:]])

    if not features:
        raise ValueError(f"No valid 42-D gesture rows found in {csv_path}.")

    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=object)


def append_samples_to_csv(
    csv_path: str | Path,
    label: str,
    feature_vectors: List[np.ndarray],
    include_mirror: bool = True,
) -> int:
    """Append newly recorded webcam samples (and mirrored copies) to gestures.csv."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    rows: List[List] = []
    clean_label = label.strip().lower().replace(" ", "_")
    for vec in feature_vectors:
        rows.append([clean_label] + [round(float(v), 6) for v in vec])
        if include_mirror:
            mvec = mirror_features(vec)
            rows.append([clean_label] + [round(float(v), 6) for v in mvec])

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["label"] + [f"f{i}" for i in range(42)])
        writer.writerows(rows)

    return len(rows)


def get_dataset_summary(csv_path: str | Path) -> Dict[str, int]:
    """Return sample count per gesture class."""
    _, y = load_dataset_csv(csv_path)
    unique, counts = np.unique(y, return_counts=True)
    return {str(u): int(c) for u, c in zip(unique, counts)}


def _augment_training_split(
    X_train: np.ndarray, y_train: np.ndarray, copies_per_sample: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """Augment ONLY the training split to prevent train-test data leakage."""
    rng = np.random.default_rng(123)
    aug_x = [X_train]
    aug_y = [y_train]
    for _ in range(copies_per_sample):
        noisy_batch = np.stack([augment_feature_vector(x, rng) for x in X_train])
        aug_x.append(noisy_batch)
        aug_y.append(y_train)
    return np.concatenate(aug_x, axis=0), np.concatenate(aug_y, axis=0)


def _save_evaluation_plots(
    results: Dict[str, dict],
    best_name: str,
    y_test: np.ndarray,
    y_pred_best: np.ndarray,
    classes: List[str],
    models_dir: Path,
) -> None:
    """Generate warm charcoal & terracotta model comparison and confusion matrix PNG charts."""
    plt.style.use("dark_background")

    # 1. Model Comparison Bar Chart
    names = list(results.keys())
    accs = [results[n]["accuracy"] * 100.0 for n in names]
    f1s = [results[n]["f1_macro"] * 100.0 for n in names]

    x = np.arange(len(names))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=220)
    fig.patch.set_facecolor("#1c1c1a")
    ax.set_facecolor("#1c1c1a")

    b1 = ax.bar(x - width / 2, accs, width, label="Accuracy (%)", color="#e06c42")
    b2 = ax.bar(x + width / 2, f1s, width, label="Macro F1 (%)", color="#84a972")

    ax.set_ylabel("Score (%)", fontsize=10, color="#f5f4f0")
    ax.set_title("Classifier Benchmark on 42-D Normalized Landmarks", fontsize=12, fontweight="bold", pad=24, color="#f5f4f0")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, color="#d6d3cb")
    ax.tick_params(axis="y", colors="#a8a69e")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#4a4a42")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#3d3d37")
    ax.spines["bottom"].set_color("#3d3d37")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#f5f4f0",
        )

    fig.tight_layout()
    fig.savefig(models_dir / "model_comparison.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, y_pred_best, labels=classes)
    fig, ax = plt.subplots(figsize=(7.0, 5.8), dpi=220)
    fig.patch.set_facecolor("#1c1c1a")
    ax.set_facecolor("#1c1c1a")

    im = ax.imshow(cm, interpolation="nearest", cmap="Oranges")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#a8a69e")
    plt.setp(cbar.ax.get_yticklabels(), color="#d6d3cb")

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=9, color="#f5f4f0")
    ax.set_yticklabels(classes, fontsize=9, color="#f5f4f0")
    ax.set_xlabel("Predicted Gesture", fontsize=10, labelpad=8, color="#f5f4f0")
    ax.set_ylabel("True Gesture", fontsize=10, labelpad=8, color="#f5f4f0")
    ax.set_title(f"Confusion Matrix — Best Model ({best_name})", fontsize=12, fontweight="bold", pad=12, color="#f5f4f0")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#2c241e",
                fontsize=9,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(models_dir / "confusion_matrix.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def train_and_benchmark(
    csv_path: str | Path,
    models_dir: str | Path,
    augment_copies: int = 2,
) -> dict:
    """Train MLP, SVM, and Random Forest models, compare metrics, and save the best pipeline."""
    csv_path = ensure_baseline_dataset(csv_path)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset_csv(csv_path)
    classes = sorted(list(set(y.tolist())))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    if augment_copies > 0:
        X_train_aug, y_train_aug = _augment_training_split(X_train, y_train, augment_copies)
    else:
        X_train_aug, y_train_aug = X_train, y_train

    candidates = {
        "MLP Neural Net": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, early_stopping=True, random_state=42)),
        ]),
        "SVM (RBF Kernel)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(SVC(kernel="rbf", C=5.0, gamma="scale", random_state=42), ensemble=False)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=150, random_state=42)),
        ]),
    }

    benchmark: Dict[str, dict] = {}
    trained_pipelines: Dict[str, Pipeline] = {}
    predictions: Dict[str, np.ndarray] = {}

    for name, pipe in candidates.items():
        t0 = time.perf_counter()
        pipe.fit(X_train_aug, y_train_aug)
        train_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        infer_ms = ((time.perf_counter() - t1) * 1000.0) / max(1, len(X_test))

        benchmark[name] = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "train_time_ms": round(train_ms, 2),
            "infer_ms_per_sample": round(infer_ms, 4),
        }
        trained_pipelines[name] = pipe
        predictions[name] = y_pred

    # Prefer highest F1, then accuracy, then MLP on tie
    best_name = max(
        benchmark.keys(),
        key=lambda k: (benchmark[k]["f1_macro"], benchmark[k]["accuracy"], 1 if "MLP" in k else 0),
    )
    best_pipeline = trained_pipelines[best_name]

    _save_evaluation_plots(
        results=benchmark,
        best_name=best_name,
        y_test=y_test,
        y_pred_best=predictions[best_name],
        classes=classes,
        models_dir=models_dir,
    )

    summary = {
        "best_model": best_name,
        "num_samples_raw": int(len(X)),
        "num_train_augmented": int(len(X_train_aug)),
        "num_test": int(len(X_test)),
        "classes": classes,
        "models": benchmark,
    }

    joblib.dump(
        {"pipeline": best_pipeline, "model_name": best_name, "classes": classes, "summary": summary},
        models_dir / "best_gesture_model.joblib",
    )
    (models_dir / "evaluation_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


class GestureClassifier:
    """Inference wrapper around the trained scikit-learn gesture pipeline."""

    def __init__(self, csv_path: str | Path, models_dir: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self.models_dir = Path(models_dir)
        self.model_file = self.models_dir / "best_gesture_model.joblib"
        self.pipeline: Optional[Pipeline] = None
        self.model_name: str = ""
        self.classes: List[str] = []
        self.summary: dict = {}
        self.load_or_train()

    def load_or_train(self) -> None:
        """Load saved model artifact, or train a fresh one if absent."""
        ensure_baseline_dataset(self.csv_path)
        if self.model_file.exists():
            bundle = joblib.load(self.model_file)
            self.pipeline = bundle["pipeline"]
            self.model_name = bundle["model_name"]
            self.classes = bundle["classes"]
            self.summary = bundle.get("summary", {})
        else:
            self.retrain()

    def retrain(self) -> dict:
        """Retrain all 3 benchmark models on the current CSV dataset and reload best."""
        self.summary = train_and_benchmark(self.csv_path, self.models_dir)
        bundle = joblib.load(self.model_file)
        self.pipeline = bundle["pipeline"]
        self.model_name = bundle["model_name"]
        self.classes = bundle["classes"]
        return self.summary

    def predict(self, features_42: np.ndarray) -> PredictionResult:
        """Predict gesture class and probability confidence for a 42-D normalized vector."""
        if self.pipeline is None:
            return PredictionResult(label="unknown", confidence=0.0)
        x = features_42.reshape(1, -1)
        probs = self.pipeline.predict_proba(x)[0]
        idx = int(np.argmax(probs))
        return PredictionResult(
            label=str(self.pipeline.classes_[idx]),
            confidence=float(probs[idx]),
        )
