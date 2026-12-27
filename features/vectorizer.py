"""Feature alignment, scaling, and baseline calculation from model manifests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from schemas.telemetry import FlowFeatures, ModelArtifactManifest


@dataclass
class StandardFeatureScaler:
    """Lightweight NumPy standard scaler compatible with scikit-learn StandardScaler."""

    mean_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, matrix: np.ndarray) -> StandardFeatureScaler:
        """Fit per-column mean and standard deviation, clamping zero variance to 1.0."""
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("Cannot fit scaler on empty or non-2D feature matrix.")
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        scale = np.where(std < 1e-12, 1.0, std)
        return cls(mean_=mean, scale_=scale)

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        """Apply zero-mean unit-variance normalization."""
        arr = np.asarray(matrix, dtype=np.float64)
        return (arr - self.mean_) / self.scale_


def compute_feature_baselines(
    matrix: np.ndarray,
    feature_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Compute per-feature summary statistics for XAI baseline comparisons."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(feature_names):
        raise ValueError("Matrix shape does not match feature_names length.")
    if arr.shape[0] == 0:
        return {}

    baselines: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(feature_names):
        col = np.nan_to_num(arr[:, idx], nan=0.0, posinf=0.0, neginf=0.0)
        baselines[name] = {
            "mean": float(np.mean(col)),
            "std": float(np.std(col)),
            "p50": float(np.percentile(col, 50)),
            "p95": float(np.percentile(col, 95)),
            "min": float(np.min(col)),
            "max": float(np.max(col)),
        }
    return baselines


class FeatureVectorizer:
    """Aligns FlowFeatures or tabular DataFrames to a manifest's exact feature order."""

    def __init__(
        self,
        feature_names: Sequence[str] | None = None,
        scaler: Any | None = None,
    ) -> None:
        names = list(feature_names) if feature_names else list(FlowFeatures.NUMERIC_FEATURE_NAMES)
        if not names:
            raise ValueError("FeatureVectorizer requires at least one feature name.")
        if len(set(names)) != len(names):
            raise ValueError("FeatureVectorizer feature_names must be unique.")
        self.feature_names: list[str] = names
        self.scaler = scaler

    @classmethod
    def from_manifest(
        cls,
        manifest: ModelArtifactManifest,
        *,
        artifacts_dir: Path | None = None,
    ) -> FeatureVectorizer:
        """Construct a FeatureVectorizer locked to a trained ModelArtifactManifest."""
        scaler: Any | None = None
        if manifest.scaler_path:
            scaler_file = Path(manifest.scaler_path)
            if not scaler_file.is_absolute() and artifacts_dir is not None:
                scaler_file = artifacts_dir / scaler_file
            if not scaler_file.exists():
                raise FileNotFoundError(f"Scaler artifact not found: {scaler_file}")
            scaler = joblib.load(scaler_file)
        return cls(feature_names=manifest.feature_names, scaler=scaler)

    def extract_raw_row(
        self,
        flow: FlowFeatures | Mapping[str, Any],
    ) -> np.ndarray:
        """Extract an unscaled 2D row (1, n_features) aligned to self.feature_names."""
        feature_map = flow.to_feature_dict() if isinstance(flow, FlowFeatures) else dict(flow)
        missing = [name for name in self.feature_names if name not in feature_map]
        if missing:
            raise KeyError(f"Input flow is missing manifest features: {missing}")

        row = np.array(
            [float(feature_map[name]) for name in self.feature_names],
            dtype=np.float64,
        ).reshape(1, -1)
        return np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)

    def extract_raw_matrix(
        self,
        data: Sequence[FlowFeatures] | Sequence[Mapping[str, Any]] | pd.DataFrame,
    ) -> np.ndarray:
        """Extract an unscaled 2D matrix (n_samples, n_features) aligned to self.feature_names."""
        if isinstance(data, pd.DataFrame):
            missing = [name for name in self.feature_names if name not in data.columns]
            if missing:
                raise KeyError(f"DataFrame is missing manifest features: {missing}")
            matrix = data[self.feature_names].to_numpy(dtype=np.float64, copy=True)
            return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

        rows = [self.extract_raw_row(item)[0] for item in data]
        if not rows:
            return np.empty((0, len(self.feature_names)), dtype=np.float64)
        return np.vstack(rows)

    def fit(
        self,
        data: Sequence[FlowFeatures] | Sequence[Mapping[str, Any]] | pd.DataFrame,
    ) -> FeatureVectorizer:
        """Fit internal standard scaler on aligned training data."""
        matrix = self.extract_raw_matrix(data)
        self.scaler = StandardFeatureScaler.fit(matrix)
        return self

    def transform_flow(self, flow: FlowFeatures | Mapping[str, Any]) -> np.ndarray:
        """Align and scale a single FlowFeatures instance to shape (1, n_features)."""
        row = self.extract_raw_row(flow)
        if self.scaler is None:
            return row
        transformed = np.asarray(self.scaler.transform(row), dtype=np.float64)
        return np.nan_to_num(transformed, nan=0.0, posinf=0.0, neginf=0.0)

    def transform_batch(
        self,
        data: Sequence[FlowFeatures] | Sequence[Mapping[str, Any]] | pd.DataFrame,
    ) -> np.ndarray:
        """Align and scale a batch of flows or DataFrame rows."""
        matrix = self.extract_raw_matrix(data)
        if matrix.shape[0] == 0 or self.scaler is None:
            return matrix
        transformed = np.asarray(self.scaler.transform(matrix), dtype=np.float64)
        return np.nan_to_num(transformed, nan=0.0, posinf=0.0, neginf=0.0)

    def save_scaler(self, path: Path) -> Path:
        """Persist the fitted scaler with joblib."""
        if self.scaler is None:
            raise RuntimeError("Cannot save scaler before fitting FeatureVectorizer.")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, path)
        return path
