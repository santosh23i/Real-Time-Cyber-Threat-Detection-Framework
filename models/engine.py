"""Unified hybrid DetectionEngine combining Isolation Forest, supervised ML, and rules."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np

from config.settings import Settings, get_settings
from features.vectorizer import FeatureVectorizer
from schemas.telemetry import (
    AlertSeverity,
    DetectionScores,
    FlowFeatures,
    ModelArtifactManifest,
    ThreatAlert,
    ThreatCategory,
)

logger = logging.getLogger(__name__)

_SUPERVISED_MODEL_FILES: tuple[str, ...] = (
    "xgboost_manifest.json",
    "random_forest_manifest.json",
    "hist_gradient_boosting_manifest.json",
    "lstm_manifest.json",
)


@dataclass
class LoadedModelEntry:
    """Pairs a loaded ML estimator with its exact manifest and aligned FeatureVectorizer."""

    manifest: ModelArtifactManifest
    model: Any
    vectorizer: FeatureVectorizer


@dataclass
class DetectionResult:
    """Inference outcome emitted by DetectionEngine.evaluate_flow()."""

    is_threat: bool
    scores: DetectionScores
    alert: ThreatAlert | None = None


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


class DetectionEngine:
    """Hybrid threat detector blending Isolation Forest, supervised ML, and rule thresholds."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.artifacts_dir: Path = self.settings.model.artifacts_dir

        self.baseline_entry: LoadedModelEntry | None = None
        self.classifiers: dict[str, LoadedModelEntry] = {}
        self.feature_names: list[str] = list(FlowFeatures.NUMERIC_FEATURE_NAMES)
        self.feature_baselines: dict[str, dict[str, float]] = {}
        self.background_matrix: np.ndarray | None = None

        self.reload_artifacts()

    def reload_artifacts(self) -> None:
        """Load Isolation Forest baseline and supervised models from manifest files."""
        self.baseline_entry = None
        self.classifiers.clear()
        self.feature_baselines = {}
        self.background_matrix = None

        if not self.artifacts_dir.exists():
            logger.warning("Artifacts directory %s does not exist; rules-only fallback active.", self.artifacts_dir)
            return

        baseline_manifest_path = self.artifacts_dir / "baseline_manifest.json"
        if baseline_manifest_path.exists() and self.settings.model.enable_isolation_forest:
            try:
                manifest = ModelArtifactManifest.model_validate_json(
                    baseline_manifest_path.read_text(encoding="utf-8")
                )
                model = joblib.load(self._resolve_artifact(manifest.model_path))
                vectorizer = FeatureVectorizer.from_manifest(
                    manifest,
                    artifacts_dir=self.artifacts_dir,
                )
                self.baseline_entry = LoadedModelEntry(
                    manifest=manifest,
                    model=model,
                    vectorizer=vectorizer,
                )
                self.feature_names = list(manifest.feature_names)
                self.feature_baselines = dict(manifest.feature_baselines)
            except Exception as exc:
                logger.warning("Failed to load Isolation Forest baseline: %s", exc)

        if self.settings.model.enable_supervised:
            for manifest_name in _SUPERVISED_MODEL_FILES:
                manifest_path = self.artifacts_dir / manifest_name
                if not manifest_path.exists():
                    continue
                if manifest_name.startswith("lstm") and not self.settings.model.enable_lstm:
                    continue
                try:
                    manifest = ModelArtifactManifest.model_validate_json(
                        manifest_path.read_text(encoding="utf-8")
                    )
                    model = joblib.load(self._resolve_artifact(manifest.model_path))
                    vectorizer = FeatureVectorizer.from_manifest(
                        manifest,
                        artifacts_dir=self.artifacts_dir,
                    )
                    self.classifiers[manifest.model_name] = LoadedModelEntry(
                        manifest=manifest,
                        model=model,
                        vectorizer=vectorizer,
                    )
                    if not self.feature_baselines and manifest.feature_baselines:
                        self.feature_baselines = dict(manifest.feature_baselines)
                        self.feature_names = list(manifest.feature_names)
                except Exception as exc:
                    logger.warning("Failed to load classifier %s: %s", manifest_name, exc)

        bg_path = self.artifacts_dir / "xai_background.npy"
        if bg_path.exists():
            try:
                self.background_matrix = np.load(bg_path)
            except Exception as exc:
                logger.warning("Failed to load XAI background matrix: %s", exc)

    def _resolve_artifact(self, path_str: str) -> Path:
        path = Path(path_str)
        return path if path.is_absolute() else (self.artifacts_dir / path)

    def active_classifier_names(self) -> list[str]:
        """Return names of loaded supervised classifiers eligible for inference."""
        if not self.classifiers:
            return []
        target = self.settings.model.active_classifier
        if target == "ensemble":
            return sorted(self.classifiers.keys())
        if target in self.classifiers:
            return [target]
        return sorted(self.classifiers.keys())

    def loaded_model_summary(self) -> list[dict[str, Any]]:
        """Summarize loaded baseline and supervised models for API / UI diagnostics."""
        summary: list[dict[str, Any]] = []
        if self.baseline_entry is not None:
            summary.append(
                {
                    "name": self.baseline_entry.manifest.model_name,
                    "type": self.baseline_entry.manifest.model_type,
                    "version": self.baseline_entry.manifest.version,
                    "features": len(self.baseline_entry.manifest.feature_names),
                    "metrics": self.baseline_entry.manifest.metrics,
                    "active": True,
                }
            )
        active_names = set(self.active_classifier_names())
        for name, entry in sorted(self.classifiers.items()):
            summary.append(
                {
                    "name": name,
                    "type": entry.manifest.model_type,
                    "version": entry.manifest.version,
                    "features": len(entry.manifest.feature_names),
                    "metrics": entry.manifest.metrics,
                    "active": name in active_names,
                }
            )
        return summary

    def predict_threat_probability(self, raw_matrix: np.ndarray) -> np.ndarray:
        """Return vectorized [0, 1] threat probability from raw unscaled features for XAI.

        Input matrix must follow `self.feature_names` column ordering.
        """
        arr = np.asarray(raw_matrix, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n_rows = arr.shape[0]
        if n_rows == 0:
            return np.empty(0, dtype=np.float64)

        active_names = self.active_classifier_names()
        if active_names:
            total_probs = np.zeros(n_rows, dtype=np.float64)
            for name in active_names:
                entry = self.classifiers[name]
                x_aligned = self._align_raw_to_entry(arr, entry)
                x_scaled = entry.vectorizer.scaler.transform(x_aligned) if entry.vectorizer.scaler else x_aligned
                probs = np.asarray(entry.model.predict_proba(x_scaled), dtype=np.float64)
                class_names = entry.manifest.class_names
                benign_idx = class_names.index("benign") if "benign" in class_names else 0
                attack_prob = 1.0 - probs[:, benign_idx]
                total_probs += attack_prob
            return np.clip(total_probs / len(active_names), 0.0, 1.0)

        if self.baseline_entry is not None:
            x_aligned = self._align_raw_to_entry(arr, self.baseline_entry)
            x_scaled = (
                self.baseline_entry.vectorizer.scaler.transform(x_aligned)
                if self.baseline_entry.vectorizer.scaler
                else x_aligned
            )
            decisions = np.asarray(self.baseline_entry.model.decision_function(x_scaled), dtype=np.float64)
            return np.array([_sigmoid(-4.0 * float(d)) for d in decisions], dtype=np.float64)

        return np.zeros(n_rows, dtype=np.float64)

    def _align_raw_to_entry(self, raw_matrix: np.ndarray, entry: LoadedModelEntry) -> np.ndarray:
        if entry.manifest.feature_names == self.feature_names:
            return raw_matrix
        index_by_name = {name: idx for idx, name in enumerate(self.feature_names)}
        col_indices = [index_by_name[name] for name in entry.manifest.feature_names]
        return raw_matrix[:, col_indices]

    def evaluate_flow(self, flow: FlowFeatures) -> DetectionResult:
        """Score a FlowFeatures snapshot using Isolation Forest, supervised ML, and rules."""
        started = time.perf_counter()

        if_score: float | None = None
        if_anomaly = False
        if self.baseline_entry is not None and self.settings.model.enable_isolation_forest:
            x_base = self.baseline_entry.vectorizer.transform_flow(flow)
            decision = float(self.baseline_entry.model.decision_function(x_base)[0])
            if_score = float(np.clip(_sigmoid(-4.0 * decision), 0.0, 1.0))
            if_anomaly = if_score >= self.settings.model.anomaly_threshold

        sup_label: ThreatCategory | None = None
        sup_confidence: float | None = None
        sup_probs: dict[str, float] = {}
        model_votes: dict[str, float] = {}

        active_names = self.active_classifier_names()
        if active_names and self.settings.model.enable_supervised:
            agg_probs: dict[str, float] = {}
            for name in active_names:
                entry = self.classifiers[name]
                x_sup = entry.vectorizer.transform_flow(flow)
                probs = np.asarray(entry.model.predict_proba(x_sup)[0], dtype=np.float64)
                class_names = entry.manifest.class_names
                benign_idx = class_names.index("benign") if "benign" in class_names else 0
                attack_prob = float(np.clip(1.0 - probs[benign_idx], 0.0, 1.0))
                model_votes[name] = round(attack_prob, 4)
                for cls_name, prob_val in zip(class_names, probs, strict=True):
                    agg_probs[cls_name] = agg_probs.get(cls_name, 0.0) + float(prob_val)

            sup_probs = {k: round(v / len(active_names), 4) for k, v in agg_probs.items()}
            attack_probs = {
                k: v for k, v in sup_probs.items() if k != ThreatCategory.BENIGN.value
            }
            if attack_probs:
                best_attack_name, best_attack_prob = max(
                    attack_probs.items(),
                    key=lambda item: item[1],
                )
                benign_prob = sup_probs.get(ThreatCategory.BENIGN.value, 0.0)
                total_attack_prob = float(np.clip(1.0 - benign_prob, 0.0, 1.0))
                sup_confidence = total_attack_prob
                if best_attack_prob > 0.0:
                    sup_label = ThreatCategory(best_attack_name)

        rule_score = 0.0
        rule_category: ThreatCategory | None = None
        triggered_rules: list[str] = []
        if self.settings.model.enable_rules:
            rule_score, rule_category, triggered_rules = self._evaluate_rules(flow)

        hybrid_score = self._combine_scores(
            if_score=if_score,
            sup_confidence=sup_confidence,
            rule_score=rule_score,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0

        scores = DetectionScores(
            isolation_forest_score=round(if_score, 4) if if_score is not None else None,
            isolation_forest_anomaly=if_anomaly,
            supervised_label=sup_label,
            supervised_confidence=round(sup_confidence, 4) if sup_confidence is not None else None,
            supervised_probabilities=sup_probs,
            model_votes=model_votes,
            rule_score=round(rule_score, 4),
            triggered_rules=triggered_rules,
            hybrid_score=round(hybrid_score, 4),
            inference_latency_ms=round(latency_ms, 3),
        )

        threshold = self.settings.model.combined_alert_threshold
        is_threat = (
            hybrid_score >= threshold
            or (bool(triggered_rules) and rule_score >= threshold)
            or (if_anomaly and (if_score or 0.0) >= 0.78)
        )
        if not is_threat:
            return DetectionResult(is_threat=False, scores=scores, alert=None)

        category = self._resolve_threat_category(
            sup_label=sup_label,
            sup_confidence=sup_confidence,
            rule_category=rule_category,
            rule_score=rule_score,
        )
        severity = self._map_severity(hybrid_score, category)
        alert = ThreatAlert(
            session_id=flow.session_id,
            flow_id=flow.flow_id,
            detected_at=flow.window_end,
            src_ip=flow.src_ip,
            dst_ip=flow.dst_ip,
            dst_port=flow.dominant_dst_port,
            protocol=flow.protocol,
            threat_category=category,
            severity=severity,
            confidence=round(hybrid_score, 4),
            scores=scores,
            flow_summary=flow,
            is_dry_run=self.settings.response.dry_run,
        )
        return DetectionResult(is_threat=True, scores=scores, alert=alert)

    def _combine_scores(
        self,
        *,
        if_score: float | None,
        sup_confidence: float | None,
        rule_score: float,
    ) -> float:
        w_if, w_sup, w_rule = self.settings.model.normalized_weights
        weighted_sum = 0.0
        active_weight = 0.0
        signals: list[float] = []

        if if_score is not None:
            weighted_sum += w_if * if_score
            active_weight += w_if
            signals.append(if_score)
        if sup_confidence is not None:
            weighted_sum += w_sup * sup_confidence
            active_weight += w_sup
            signals.append(sup_confidence)
        if self.settings.model.enable_rules:
            weighted_sum += w_rule * rule_score
            active_weight += w_rule
            if rule_score > 0.0:
                signals.append(rule_score)

        if active_weight <= 0.0:
            return 0.0

        blended = weighted_sum / active_weight
        max_signal = max(signals, default=0.0)
        if max_signal >= 0.85:
            return float(np.clip(max(blended, 0.88 * max_signal), 0.0, 1.0))
        return float(np.clip(blended, 0.0, 1.0))

    def _evaluate_rules(
        self,
        flow: FlowFeatures,
    ) -> tuple[float, ThreatCategory | None, list[str]]:
        rules = self.settings.rules
        candidates: list[tuple[float, ThreatCategory, str]] = []

        port_span = max(flow.unique_dst_ports, flow.unique_dst_ips)
        if port_span >= rules.port_scan_unique_ports:
            ratio = port_span / max(1, rules.port_scan_unique_ports)
            score = min(1.0, 0.68 + 0.16 * min(2.0, ratio - 1.0))
            candidates.append((score, ThreatCategory.PORT_SCAN, "rule_port_scan"))

        if (
            flow.syn_count >= rules.syn_flood_min_syn_packets
            and flow.syn_ack_ratio >= rules.syn_flood_syn_ack_ratio
        ):
            syn_factor = flow.syn_ack_ratio / max(0.5, rules.syn_flood_syn_ack_ratio)
            score = min(1.0, 0.72 + 0.14 * min(2.0, syn_factor - 1.0))
            candidates.append((score, ThreatCategory.SYN_FLOOD, "rule_syn_flood"))

        if (
            flow.packet_rate >= rules.ddos_packets_per_sec
            or flow.byte_rate >= rules.ddos_bytes_per_sec
        ):
            pkt_ratio = flow.packet_rate / max(1.0, rules.ddos_packets_per_sec)
            byte_ratio = flow.byte_rate / max(1.0, rules.ddos_bytes_per_sec)
            score = min(1.0, 0.74 + 0.13 * min(2.0, max(pkt_ratio, byte_ratio) - 1.0))
            candidates.append((score, ThreatCategory.DDOS, "rule_ddos_volume"))

        if (
            flow.dominant_dst_port in rules.ssh_brute_force_ports
            and flow.packet_count >= rules.ssh_brute_force_min_packets
            and flow.avg_packet_size <= rules.ssh_brute_force_max_avg_packet_bytes
            and flow.ssh_packet_ratio >= 0.60
        ):
            pkt_factor = flow.packet_count / max(1, rules.ssh_brute_force_min_packets)
            score = min(1.0, 0.70 + 0.15 * min(2.0, pkt_factor - 1.0))
            candidates.append((score, ThreatCategory.SSH_BRUTE_FORCE, "rule_ssh_brute_force"))

        if not candidates:
            return 0.0, None, []

        candidates.sort(key=lambda item: item[0], reverse=True)
        top_score, top_cat, _ = candidates[0]
        triggered = [item[2] for item in candidates]
        return top_score, top_cat, triggered

    def _resolve_threat_category(
        self,
        *,
        sup_label: ThreatCategory | None,
        sup_confidence: float | None,
        rule_category: ThreatCategory | None,
        rule_score: float,
    ) -> ThreatCategory:
        if (
            sup_label is not None
            and sup_confidence is not None
            and sup_confidence >= self.settings.model.supervised_threshold
        ):
            return sup_label
        if rule_category is not None and rule_score >= 0.65:
            return rule_category
        if sup_label is not None and (sup_confidence or 0.0) >= 0.45:
            return sup_label
        if rule_category is not None:
            return rule_category
        return ThreatCategory.ANOMALOUS_TRAFFIC

    @staticmethod
    def _map_severity(score: float, category: ThreatCategory) -> AlertSeverity:
        if score >= 0.90 or (category == ThreatCategory.DDOS and score >= 0.82):
            return AlertSeverity.CRITICAL
        if score >= 0.75:
            return AlertSeverity.HIGH
        if score >= 0.60:
            return AlertSeverity.MEDIUM
        if score >= 0.45:
            return AlertSeverity.LOW
        return AlertSeverity.INFO
