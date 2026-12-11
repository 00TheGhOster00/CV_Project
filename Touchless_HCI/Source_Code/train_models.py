"""CLI utility to train & benchmark MLP, SVM, and Random Forest models and generate charts."""

from __future__ import annotations

from pathlib import Path
import json

from core.gesture_classifier import train_and_benchmark


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    summary = train_and_benchmark(
        csv_path=base_dir / "data" / "gestures.csv",
        models_dir=base_dir / "models",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
