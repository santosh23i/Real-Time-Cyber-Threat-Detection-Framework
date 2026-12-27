"""SHAP feature attribution computation for flagged cyber threat flows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
from typing import Any

import numpy as np
import shap

logger = logging.getLogger(__name__)


@dataclass
class ShapAttributionResult:
    """Per-feature SHAP contributions and baseline expectation."""

    values: dict[str, float]
    base_value: float


class ShapExplainerService:
    """Computes SHAP feature attributions on-demand using TreeExplainer or KernelExplainer."""

    def __init__(
        self,
        feature_names: list[str],
        background_raw: np.ndarray,
        predict_threat_fn: Callable[[np.ndarray], np.ndarray],
        *,
        tree_model: Any | None = None,
        tree_scaler: Any | None = None,
        tree_class_names: list[str] | None = None,
        background_samples: int = 32,
    ) -> None:
        self.feature_names = list(feature_names)
        self.predict_threat_fn = predict_threat_fn
        self.tree_model = tree_model
        self.tree_scaler = tree_scaler
        self.tree_class_names = tree_class_names or []

        bg = np.asarray(background_raw, dtype=np.float64)
        if bg.ndim != 2 or bg.shape[0] == 0:
            bg = np.zeros((10, len(self.feature_names)), dtype=np.float64)
        self.background_raw = bg[: min(len(bg), max(5, background_samples))]

        self._tree_explainer: Any | None = None
        self._kernel_explainer: Any | None = None

        if self.tree_model is not None:
            try:
                self._tree_explainer = shap.TreeExplainer(self.tree_model)
            except Exception as exc:
                logger.debug("TreeExplainer unavailable; falling back to KernelExplainer: %s", exc)

    def _get_kernel_explainer(self) -> Any:
        if self._kernel_explainer is None:
            bg_summary = self.background_raw[: min(20, len(self.background_raw))]
            self._kernel_explainer = shap.KernelExplainer(self.predict_threat_fn, bg_summary)
        return self._kernel_explainer

    def explain_row(
        self,
        raw_row: np.ndarray,
        *,
        predicted_label: str | None = None,
    ) -> ShapAttributionResult:
        """Compute SHAP feature attributions for one raw feature vector (1, n_features)."""
        row = np.asarray(raw_row, dtype=np.float64).reshape(1, -1)

        if self._tree_explainer is not None:
            try:
                return self._explain_with_tree(row, predicted_label=predicted_label)
            except Exception as exc:
                logger.debug("TreeExplainer failed for row; using KernelExplainer: %s", exc)

        explainer = self._get_kernel_explainer()
        shap_vals = explainer.shap_values(row, nsamples=80, silent=True)
        arr = np.asarray(shap_vals, dtype=np.float64).reshape(-1)
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        return ShapAttributionResult(
            values={name: float(arr[idx]) for idx, name in enumerate(self.feature_names)},
            base_value=base_val,
        )

    def _explain_with_tree(
        self,
        raw_row: np.ndarray,
        *,
        predicted_label: str | None = None,
    ) -> ShapAttributionResult:
        scaled = self.tree_scaler.transform(raw_row) if self.tree_scaler is not None else raw_row
        shap_raw = self._tree_explainer.shap_values(scaled)
        expected = self._tree_explainer.expected_value

        target_idx = self._resolve_target_class_index(scaled, predicted_label)

        # Normalize SHAP output shapes across XGBoost / scikit-learn / SHAP versions
        if isinstance(shap_raw, list):
            vec = np.asarray(shap_raw[target_idx], dtype=np.float64).reshape(-1)
            base_val = float(np.asarray(expected).reshape(-1)[target_idx])
        else:
            arr = np.asarray(shap_raw, dtype=np.float64)
            if arr.ndim == 3:
                vec = arr[0, :, target_idx]
                exp_arr = np.asarray(expected, dtype=np.float64).reshape(-1)
                base_val = float(exp_arr[target_idx]) if target_idx < len(exp_arr) else float(exp_arr[0])
            elif arr.ndim == 2:
                vec = arr[0]
                base_val = float(np.asarray(expected).reshape(-1)[0])
            else:
                vec = arr.reshape(-1)
                base_val = float(np.asarray(expected).reshape(-1)[0])

        return ShapAttributionResult(
            values={name: float(vec[idx]) for idx, name in enumerate(self.feature_names)},
            base_value=base_val,
        )

    def _resolve_target_class_index(self, scaled_row: np.ndarray, predicted_label: str | None) -> int:
        if predicted_label and predicted_label in self.tree_class_names:
            return self.tree_class_names.index(predicted_label)
        if hasattr(self.tree_model, "predict_proba"):
            probs = np.asarray(self.tree_model.predict_proba(scaled_row)[0], dtype=np.float64)
            if "benign" in self.tree_class_names:
                benign_idx = self.tree_class_names.index("benign")
                non_benign = [
                    (idx, probs[idx]) for idx in range(len(probs)) if idx != benign_idx
                ]
                if non_benign:
                    return max(non_benign, key=lambda item: item[1])[0]
            return int(np.argmax(probs))
        return 0
