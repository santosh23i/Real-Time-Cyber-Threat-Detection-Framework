"""Model evaluation metrics: accuracy, precision, recall, FPR, latency, and confusion matrix."""

from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class EvaluationReport(BaseModel):
    """Structured classification metrics for a trained model."""

    model_name: str
    sample_count: int = Field(ge=0)
    class_names: list[str]
    accuracy: float = Field(ge=0.0, le=1.0)
    precision_macro: float = Field(ge=0.0, le=1.0)
    precision_weighted: float = Field(ge=0.0, le=1.0)
    recall_macro: float = Field(ge=0.0, le=1.0)
    recall_weighted: float = Field(ge=0.0, le=1.0)
    f1_macro: float = Field(ge=0.0, le=1.0)
    f1_weighted: float = Field(ge=0.0, le=1.0)
    false_positive_rate: float = Field(ge=0.0, le=1.0)
    detection_rate: float = Field(ge=0.0, le=1.0)
    avg_inference_latency_ms: float = Field(ge=0.0)
    p95_inference_latency_ms: float = Field(ge=0.0)
    confusion_matrix: list[list[int]]
    per_class_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)

    def to_flat_metrics(self) -> dict[str, float]:
        """Return scalar summary metrics suitable for ModelArtifactManifest.metrics."""
        return {
            "accuracy": round(self.accuracy, 6),
            "precision_macro": round(self.precision_macro, 6),
            "precision_weighted": round(self.precision_weighted, 6),
            "recall_macro": round(self.recall_macro, 6),
            "recall_weighted": round(self.recall_weighted, 6),
            "f1_macro": round(self.f1_macro, 6),
            "f1_weighted": round(self.f1_weighted, 6),
            "false_positive_rate": round(self.false_positive_rate, 6),
            "detection_rate": round(self.detection_rate, 6),
            "avg_inference_latency_ms": round(self.avg_inference_latency_ms, 4),
            "p95_inference_latency_ms": round(self.p95_inference_latency_ms, 4),
        }


def compute_binary_fpr_and_detection_rate(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    *,
    benign_index: int = 0,
) -> tuple[float, float]:
    """Compute attack-vs-benign false positive rate (FPR) and attack detection rate."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    true_attack = yt != benign_index
    pred_attack = yp != benign_index

    fp = int(np.sum((~true_attack) & pred_attack))
    tn = int(np.sum((~true_attack) & (~pred_attack)))
    tp = int(np.sum(true_attack & pred_attack))
    fn = int(np.sum(true_attack & (~pred_attack)))

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    detection_rate = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    return fpr, detection_rate


def evaluate_predictions(
    model_name: str,
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
    *,
    benign_label: str = "benign",
    latencies_ms: Sequence[float] | None = None,
) -> EvaluationReport:
    """Compute full classification, FPR, confusion matrix, and latency report."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    labels = list(range(len(class_names)))
    benign_idx = class_names.index(benign_label) if benign_label in class_names else 0

    cm = confusion_matrix(yt, yp, labels=labels)
    fpr, dr = compute_binary_fpr_and_detection_rate(yt, yp, benign_index=benign_idx)

    per_prec = precision_score(yt, yp, labels=labels, average=None, zero_division=0)
    per_rec = recall_score(yt, yp, labels=labels, average=None, zero_division=0)
    per_f1 = f1_score(yt, yp, labels=labels, average=None, zero_division=0)
    per_class = {
        name: {
            "precision": float(per_prec[idx]),
            "recall": float(per_rec[idx]),
            "f1": float(per_f1[idx]),
            "support": float(np.sum(yt == idx)),
        }
        for idx, name in enumerate(class_names)
    }

    if latencies_ms:
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        avg_lat = float(np.mean(lat_arr))
        p95_lat = float(np.percentile(lat_arr, 95))
    else:
        avg_lat = 0.0
        p95_lat = 0.0

    return EvaluationReport(
        model_name=model_name,
        sample_count=len(yt),
        class_names=list(class_names),
        accuracy=float(accuracy_score(yt, yp)),
        precision_macro=float(precision_score(yt, yp, average="macro", zero_division=0)),
        precision_weighted=float(precision_score(yt, yp, average="weighted", zero_division=0)),
        recall_macro=float(recall_score(yt, yp, average="macro", zero_division=0)),
        recall_weighted=float(recall_score(yt, yp, average="weighted", zero_division=0)),
        f1_macro=float(f1_score(yt, yp, average="macro", zero_division=0)),
        f1_weighted=float(f1_score(yt, yp, average="weighted", zero_division=0)),
        false_positive_rate=fpr,
        detection_rate=dr,
        avg_inference_latency_ms=avg_lat,
        p95_inference_latency_ms=p95_lat,
        confusion_matrix=cm.tolist(),
        per_class_metrics=per_class,
    )


def evaluate_classifier(
    model_name: str,
    model: Any,
    x_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Sequence[str],
    *,
    latency_probe_samples: int = 100,
) -> EvaluationReport:
    """Run batch predictions and measure single-flow inference latency."""
    y_pred = np.asarray(model.predict(x_test), dtype=int)

    probe_count = min(len(x_test), latency_probe_samples)
    latencies_ms: list[float] = []
    for idx in range(probe_count):
        row = x_test[idx : idx + 1]
        t0 = time.perf_counter()
        model.predict(row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return evaluate_predictions(
        model_name=model_name,
        y_true=y_test,
        y_pred=y_pred,
        class_names=class_names,
        latencies_ms=latencies_ms,
    )
