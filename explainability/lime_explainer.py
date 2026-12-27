"""LIME local surrogate explanations for flagged cyber threat flows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging

from lime.lime_tabular import LimeTabularExplainer
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LimeAttributionResult:
    """Per-feature LIME local linear weights and surrogate metadata."""

    weights: dict[str, float]
    intercept: float
    local_prediction: float


def _sanitize_background(background_raw: np.ndarray, n_features: int) -> np.ndarray:
    """Ensure LIME background matrix has non-zero column variance to prevent binning errors."""
    bg = np.asarray(background_raw, dtype=np.float64)
    if bg.ndim != 2 or bg.shape[0] < 10 or bg.shape[1] != n_features:
        rng = np.random.default_rng(42)
        return rng.normal(loc=0.5, scale=0.25, size=(40, n_features))

    rng = np.random.default_rng(42)
    out = bg.copy()
    stds = np.std(out, axis=0)
    for col_idx, std_val in enumerate(stds):
        if std_val < 1e-8:
            out[:, col_idx] = out[:, col_idx] + rng.normal(0.0, 1e-3, size=out.shape[0])
    return out


class LimeExplainerService:
    """Computes fast local LIME explanations over raw behavioral flow features."""

    def __init__(
        self,
        feature_names: list[str],
        background_raw: np.ndarray,
        predict_threat_fn: Callable[[np.ndarray], np.ndarray],
        *,
        num_samples: int = 250,
    ) -> None:
        self.feature_names = list(feature_names)
        self.predict_threat_fn = predict_threat_fn
        self.num_samples = max(50, num_samples)

        training_data = _sanitize_background(background_raw, len(self.feature_names))
        self._explainer = LimeTabularExplainer(
            training_data=training_data,
            feature_names=self.feature_names,
            class_names=["benign", "threat"],
            mode="classification",
            discretize_continuous=True,
            random_state=42,
        )

    def _binary_predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        p_threat = np.clip(self.predict_threat_fn(matrix), 0.0, 1.0)
        p_benign = 1.0 - p_threat
        return np.column_stack([p_benign, p_threat])

    def explain_row(
        self,
        raw_row: np.ndarray,
        *,
        num_features: int = 10,
    ) -> LimeAttributionResult:
        """Compute LIME local feature weights for a single unscaled flow vector."""
        row_1d = np.asarray(raw_row, dtype=np.float64).reshape(-1)
        explanation = self._explainer.explain_instance(
            data_row=row_1d,
            predict_fn=self._binary_predict_proba,
            labels=(1,),
            num_features=min(num_features, len(self.feature_names)),
            num_samples=self.num_samples,
        )

        # map_exp[1] contains [(feature_index, weight), ...]
        local_exp = explanation.local_exp.get(1, [])
        weights: dict[str, float] = {}
        for feat_idx, weight in local_exp:
            if 0 <= feat_idx < len(self.feature_names):
                weights[self.feature_names[feat_idx]] = float(weight)

        intercept = float(explanation.intercept.get(1, 0.0))
        local_pred_arr = getattr(explanation, "local_pred", None)
        local_pred = (
            float(local_pred_arr[0])
            if local_pred_arr is not None and len(local_pred_arr) > 0
            else 0.0
        )
        return LimeAttributionResult(
            weights=weights,
            intercept=intercept,
            local_prediction=local_pred,
        )
