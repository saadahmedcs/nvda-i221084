from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import joblib
import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import canonical_sha256, load_and_validate_nvda
from src.features import build_causal_dataset

BRIER_TOLERANCE = 0.005
ACCURACY_TOLERANCE = 0.01


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_dvc_rev(csv_path: str | Path) -> str:
    dvc_meta = Path(f"{csv_path}.dvc")
    if dvc_meta.exists():
        return sha256_file(dvc_meta)
    return "untracked"


def baseline_brier(y_train: list[int], y_val: list[int]) -> float:
    if not y_train or not y_val:
        return 1.0
    up_frac = sum(y_train) / len(y_train)
    clipped_p = max(0.05, min(0.95, up_frac))
    return float(brier_score_loss(y_val, [clipped_p] * len(y_val)))


def should_promote(
    candidate_metrics: dict[str, float],
    incumbent_manifest: dict[str, Any] | None,
    y_train: list[int],
    y_val: list[int],
) -> tuple[bool, str]:
    cand_brier = candidate_metrics["brier_score"]
    cand_acc = candidate_metrics["accuracy"]

    if incumbent_manifest and "metrics" in incumbent_manifest:
        inc_metrics = incumbent_manifest["metrics"]
        inc_brier = float(inc_metrics.get("brier_score", 1.0))
        inc_acc = float(inc_metrics.get("accuracy", 0.0))
        brier_ok = cand_brier <= inc_brier + BRIER_TOLERANCE
        acc_ok = cand_acc >= inc_acc - ACCURACY_TOLERANCE
        if brier_ok and acc_ok:
            return True, f"passed_vs_incumbent(brier={cand_brier:.6f}<={inc_brier + BRIER_TOLERANCE:.6f},acc={cand_acc:.4f}>={inc_acc - ACCURACY_TOLERANCE:.4f})"
        return False, f"rejected_vs_incumbent(brier={cand_brier:.6f},inc_brier={inc_brier:.6f},acc={cand_acc:.4f},inc_acc={inc_acc:.4f})"

    base_brier = baseline_brier(y_train, y_val)
    if cand_brier <= base_brier + BRIER_TOLERANCE:
        return True, f"passed_initial_vs_baseline(brier={cand_brier:.6f}<={base_brier + BRIER_TOLERANCE:.6f})"
    return False, f"rejected_initial_vs_baseline(brier={cand_brier:.6f},base_brier={base_brier:.6f})"


def train_and_evaluate(
    input_csv: str | Path,
    model_version: str,
    c_value: float = 1.0,
    min_history: int = 20,
    manifest_path: str | Path = "evidence/model_manifest.json",
    models_dir: str | Path = "evidence/models",
    tracking_uri: str = "sqlite:///evidence/mlflow.db",
    experiment_name: str = "nvda_direction",
) -> dict[str, Any]:
    clean_bars, _, data_sha256 = load_and_validate_nvda(input_csv)
    X, y, dates = build_causal_dataset(clean_bars, min_history=min_history)
    if len(X) < 50:
        raise ValueError(f"Insufficient labeled samples ({len(X)}) to train and validate.")

    split_idx = max(1, int(len(X) * 0.8))
    X_train, X_val = np.asarray(X[:split_idx], dtype=float), np.asarray(X[split_idx:], dtype=float)
    y_train, y_val = y[:split_idx], y[split_idx:]
    trained_through = dates[split_idx - 1]

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c_value, max_iter=1000, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    val_probs = pipeline.predict_proba(X_val)[:, 1]
    val_preds = (val_probs > 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_val, val_preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val, val_preds)),
        "brier_score": float(brier_score_loss(y_val, val_probs)),
        "val_samples": float(len(y_val)),
        "train_samples": float(len(y_train)),
    }

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    candidate_artifact = models_path / f"{model_version}.joblib"
    joblib.dump(pipeline, candidate_artifact)
    model_sha256 = sha256_file(candidate_artifact)

    dvc_rev = get_dvc_rev(input_csv)
    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    incumbent_manifest: dict[str, Any] | None = None
    if manifest_file.exists():
        incumbent_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    promoted, gate_reason = should_promote(metrics, incumbent_manifest, y_train, y_val)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=model_version) as run:
        mlflow.log_params(
            {
                "model_family": "StandardScaler+LogisticRegression",
                "model_version": model_version,
                "C": c_value,
                "min_history": min_history,
                "trained_through": trained_through,
                "data_sha256": data_sha256,
                "dvc_rev": dvc_rev,
                "model_sha256": model_sha256,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(candidate_artifact), artifact_path="model")
        run_id = run.info.run_id

    candidate_record = {
        "model_version": model_version,
        "model_path": str(candidate_artifact),
        "model_sha256": model_sha256,
        "trained_through": trained_through,
        "dataset_path": str(input_csv),
        "data_sha256": data_sha256,
        "dvc_rev": dvc_rev,
        "mlflow_run_id": run_id,
        "metrics": metrics,
        "promoted": promoted,
        "gate_reason": gate_reason,
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    if promoted:
        active_path = models_path / "active_model.joblib"
        shutil.copy2(candidate_artifact, active_path)
        active_manifest = {
            **candidate_record,
            "active_model_path": str(active_path),
            "active_model_sha256": sha256_file(active_path),
        }
        manifest_file.write_text(json.dumps(active_manifest, indent=2), encoding="utf-8")
    else:
        if candidate_artifact.exists():
            candidate_artifact.unlink()

    return candidate_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate NVDA direction classifier.")
    parser.add_argument("--input", default="data/nvda.csv")
    parser.add_argument("--version", default="nvda-v1")
    parser.add_argument("--c-value", type=float, default=1.0)
    parser.add_argument("--min-history", type=int, default=20)
    parser.add_argument("--manifest", default="evidence/model_manifest.json")
    parser.add_argument("--tracking-uri", default="sqlite:///evidence/mlflow.db")
    args = parser.parse_args()

    result = train_and_evaluate(
        input_csv=args.input,
        model_version=args.version,
        c_value=args.c_value,
        min_history=args.min_history,
        manifest_path=args.manifest,
        tracking_uri=args.tracking_uri,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()