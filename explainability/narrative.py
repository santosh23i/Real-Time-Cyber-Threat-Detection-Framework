"""Plain-English SOC XAI narrative generator and on-demand SHAP/LIME coordinator."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from config.settings import Settings, get_settings
from explainability.lime_explainer import LimeAttributionResult, LimeExplainerService
from explainability.shap_explainer import ShapAttributionResult, ShapExplainerService
from models.engine import DetectionEngine
from schemas.telemetry import (
    FeatureAttribution,
    FlowFeatures,
    NormalComparison,
    ThreatAlert,
    ThreatCategory,
    XaiMethod,
    XaiReport,
)

logger = logging.getLogger(__name__)

# Human-readable metadata so both SOC analysts and non-experts understand each metric.
FEATURE_METADATA: dict[str, tuple[str, str, str]] = {
    "duration_seconds": ("Connection Duration", "s", "how long this activity lasted"),
    "packet_count": ("Total Packets Sent", "pkts", "total number of network messages sent"),
    "byte_count": ("Total Data Volume", "B", "total bytes transferred"),
    "packet_rate": ("Traffic Speed (Packets/sec)", "pkt/s", "how fast messages arrive each second"),
    "byte_rate": ("Bandwidth Usage (Bytes/sec)", "B/s", "how much data flows per second"),
    "avg_packet_size": ("Average Message Size", "B", "typical size of each network packet"),
    "min_packet_size": ("Smallest Packet Size", "B", "smallest packet observed"),
    "max_packet_size": ("Largest Packet Size", "B", "largest packet observed"),
    "std_packet_size": ("Packet Size Variation", "B", "how much packet sizes vary"),
    "iat_mean": ("Time Between Packets", "s", "average gap between consecutive packets"),
    "iat_std": ("Timing Jitter", "s", "variation in spacing between packets"),
    "iat_min": ("Shortest Packet Gap", "s", "fastest gap between two packets"),
    "iat_max": ("Longest Packet Gap", "s", "longest pause between packets"),
    "syn_count": ("New Connection Starts (SYN)", "pkts", "requests to open a new connection"),
    "ack_count": ("Completed Handshakes (ACK)", "pkts", "confirmed active connection replies"),
    "fin_count": ("Graceful Closes (FIN)", "pkts", "cleanly finished connections"),
    "rst_count": ("Abrupt Resets (RST)", "pkts", "connections rejected or cut short"),
    "psh_count": ("Immediate Data Pushes (PSH)", "pkts", "interactive payloads pushed right away"),
    "syn_ack_ratio": (
        "Half-Open Connection Ratio (SYN/ACK)",
        "x",
        "unanswered connection starts compared to normal replies",
    ),
    "syn_ratio": ("SYN Packet Share", "ratio", "fraction of packets trying to open connections"),
    "rst_ratio": ("Rejected Connection Share", "ratio", "fraction of packets ending in resets"),
    "unique_src_ports": ("Source Ports Used", "ports", "how many sender ports were opened"),
    "unique_dst_ports": (
        "Different Ports Checked",
        "ports",
        "how many different service doors were probed",
    ),
    "unique_dst_ips": ("Different Targets Contacted", "hosts", "how many destination devices were hit"),
    "port_entropy": ("Port Randomness (Entropy)", "bits", "how widely port checks were spread"),
    "ssh_packet_ratio": ("SSH Remote-Login Share", "ratio", "share of traffic hitting SSH port 22"),
    "well_known_port_ratio": (
        "System Port Share (<=1023)",
        "ratio",
        "share of traffic hitting core system ports",
    ),
}

_THREAT_PLAIN_EXPLANATIONS: dict[ThreatCategory, tuple[str, list[str]]] = {
    ThreatCategory.PORT_SCAN: (
        "network reconnaissance (Port Scan) — checking many service ports rapidly like testing locked doors",
        [
            "Block or temporarily quarantine the source IP in the firewall if unauthorized.",
            "Confirm whether an authorized vulnerability scanner or IT tool owns the source IP.",
            "Close unused network ports and restrict administrative services to internal allowlists.",
        ],
    ),
    ThreatCategory.SYN_FLOOD: (
        "a connection-exhaustion flood (SYN Flood) — sending repeated connection openings without completing handshakes",
        [
            "Block or rate-limit the offending source IP immediately to protect server connection slots.",
            "Verify TCP SYN cookies and backlog limits are enabled on the destination host.",
            "Monitor service latency and active half-open sockets until traffic stabilizes.",
        ],
    ),
    ThreatCategory.DDOS: (
        "a high-volume traffic flood (DDoS) — overwhelming network bandwidth and packet processing capacity",
        [
            "Enable rate limiting or upstream traffic scrubbing and block the highest-volume source IP.",
            "Check destination CPU, bandwidth saturation, and service availability.",
            "Correlate across nearby subnets in case multiple bot hosts are participating.",
        ],
    ),
    ThreatCategory.SSH_BRUTE_FORCE: (
        "automated password guessing on remote access (SSH Brute-Force on port 22)",
        [
            "Block the attacking source IP and review /var/log/auth.log or SSH login records for successful logins.",
            "Disable password-based SSH logins in favor of SSH keys and enforce Fail2Ban / rate limits.",
            "Restrict SSH port 22 access to VPN or trusted management IP ranges.",
        ],
    ),
    ThreatCategory.ANOMALOUS_TRAFFIC: (
        "unusual network behavior that sharply deviates from calibrated baseline traffic",
        [
            "Inspect the source and destination hosts to confirm whether a new service or script caused the spike.",
            "Keep the source under close monitoring or apply a temporary dry-run/active block if unrecognized.",
            "Capture additional packet context if anomalous patterns repeat.",
        ],
    ),
    ThreatCategory.BENIGN: (
        "normal network communication within expected baseline ranges",
        ["No defensive action required."],
    ),
}


def _format_value(value: float, unit: str) -> str:
    if unit == "ratio":
        return f"{value * 100:.1f}%"
    if unit in {"pkts", "ports", "hosts", "B"} and abs(value) >= 10:
        return f"{value:,.0f} {unit}".strip()
    if abs(value) >= 100:
        return f"{value:,.1f} {unit}".strip()
    return f"{value:.2f} {unit}".strip()


def _synthetic_fallback_background(
    feature_names: list[str],
    baselines: dict[str, dict[str, float]],
) -> np.ndarray:
    rng = np.random.default_rng(42)
    rows = np.zeros((32, len(feature_names)), dtype=np.float64)
    for idx, name in enumerate(feature_names):
        stats = baselines.get(name, {})
        mean = float(stats.get("mean", 1.0))
        std = max(0.05, float(stats.get("std", 0.5)))
        rows[:, idx] = np.clip(rng.normal(mean, std, size=32), 0.0, None)
    return rows


class ExplainabilityService:
    """Coordinates gated on-demand SHAP/LIME attribution and 4-part narrative reports."""

    def __init__(
        self,
        engine: DetectionEngine,
        settings: Settings | None = None,
    ) -> None:
        self.engine = engine
        self.settings = settings or get_settings()
        self._shap_service: ShapExplainerService | None = None
        self._lime_service: LimeExplainerService | None = None
        self._initialized_signature: tuple[int, str] | None = None

    def _ensure_explainers_ready(self) -> None:
        feature_names = self.engine.feature_names
        sig = (len(feature_names), self.settings.model.active_classifier)
        if self._initialized_signature == sig and (
            self._shap_service is not None or self._lime_service is not None
        ):
            return

        bg = self.engine.background_matrix
        if bg is None or bg.shape[1] != len(feature_names):
            bg = _synthetic_fallback_background(feature_names, self.engine.feature_baselines)

        # Prefer fast TreeExplainer when a tree classifier is loaded.
        # For ensemble mode, Random Forest spreads tree splits across correlated features cleanly.
        tree_entry = None
        preferred_order = (
            ("random_forest", "xgboost")
            if self.settings.model.active_classifier == "ensemble"
            else (self.settings.model.active_classifier, "random_forest", "xgboost")
        )
        for preferred in preferred_order:
            entry = self.engine.classifiers.get(preferred)
            if entry is not None and preferred in {"xgboost", "random_forest"}:
                tree_entry = entry
                break

        if self.settings.xai.enable_shap:
            self._shap_service = ShapExplainerService(
                feature_names=feature_names,
                background_raw=bg,
                predict_threat_fn=self.engine.predict_threat_probability,
                tree_model=tree_entry.model if tree_entry else None,
                tree_scaler=tree_entry.vectorizer.scaler if tree_entry else None,
                tree_class_names=tree_entry.manifest.class_names if tree_entry else None,
                background_samples=self.settings.xai.shap_background_samples,
            )
        if self.settings.xai.enable_lime:
            self._lime_service = LimeExplainerService(
                feature_names=feature_names,
                background_raw=bg,
                predict_threat_fn=self.engine.predict_threat_probability,
                num_samples=self.settings.xai.lime_num_samples,
            )
        self._initialized_signature = sig

    def explain_alert(
        self,
        alert: ThreatAlert,
        flow: FlowFeatures,
        *,
        force: bool = False,
    ) -> XaiReport | None:
        """Generate an XaiReport only when enabled and alert confidence meets threshold."""
        if not self.settings.xai.enabled:
            return None
        if not force and alert.confidence < self.settings.xai.trigger_threshold:
            return None

        started = time.perf_counter()
        self._ensure_explainers_ready()

        feature_names = self.engine.feature_names
        raw_row = np.array(flow.to_feature_vector(feature_names), dtype=np.float64).reshape(1, -1)

        shap_res: ShapAttributionResult | None = None
        lime_res: LimeAttributionResult | None = None

        if self._shap_service is not None:
            try:
                shap_res = self._shap_service.explain_row(
                    raw_row,
                    predicted_label=alert.threat_category.value,
                )
            except Exception as exc:
                logger.warning("SHAP explanation failed for %s: %s", alert.alert_id, exc)

        elapsed_so_far = time.perf_counter() - started
        if (
            self._lime_service is not None
            and elapsed_so_far < self.settings.xai.explanation_timeout_seconds
        ):
            try:
                lime_res = self._lime_service.explain_row(
                    raw_row,
                    num_features=max(self.settings.xai.top_k_features * 2, 8),
                )
            except Exception as exc:
                logger.warning("LIME explanation failed for %s: %s", alert.alert_id, exc)

        report = build_xai_report(
            alert=alert,
            flow=flow,
            feature_names=feature_names,
            baselines=self.engine.feature_baselines,
            shap_result=shap_res,
            lime_result=lime_res,
            top_k=self.settings.xai.top_k_features,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            dry_run=self.settings.response.dry_run,
        )
        return report


def build_xai_report(
    *,
    alert: ThreatAlert,
    flow: FlowFeatures,
    feature_names: list[str],
    baselines: dict[str, dict[str, float]],
    shap_result: ShapAttributionResult | None,
    lime_result: LimeAttributionResult | None,
    top_k: int = 5,
    elapsed_ms: float = 0.0,
    dry_run: bool = True,
) -> XaiReport:
    """Fuse SHAP/LIME scores and baseline stats into the 4-part plain-English XaiReport."""
    feature_values = flow.to_feature_dict()
    shap_vals = shap_result.values if shap_result else {}
    lime_vals = lime_result.weights if lime_result else {}

    attributions: list[FeatureAttribution] = []
    for name in feature_names:
        obs = float(feature_values[name])
        stats = baselines.get(name, {})
        base_mean = float(stats["mean"]) if "mean" in stats else None
        shap_v = shap_vals.get(name)
        lime_v = lime_vals.get(name)

        # Fallback deviation score if neither SHAP nor LIME returned this feature
        if shap_v is None and lime_v is None:
            if base_mean is not None:
                base_std = max(1e-3, float(stats.get("std", 1.0)))
                z_dev = abs(obs - base_mean) / base_std
                importance = float(min(1.0, z_dev * 0.05))
                signed = obs - base_mean
            else:
                importance = 0.0
                signed = 0.0
        else:
            s_val = float(shap_v) if shap_v is not None else 0.0
            l_val = float(lime_v) if lime_v is not None else 0.0
            s_abs = abs(s_val)
            l_abs = abs(l_val)
            if shap_v is None:
                importance = l_abs
                signed = l_val
            elif lime_v is None:
                importance = s_abs
                signed = s_val
            else:
                importance = float(0.6 * s_abs + 0.4 * l_abs)
                signed = float(0.6 * s_val + 0.4 * l_val) if s_abs > 1e-6 else l_val

        direction = (
            "increases_risk"
            if signed > 1e-6
            else ("decreases_risk" if signed < -1e-6 else "neutral")
        )
        display_name, unit, _ = FEATURE_METADATA.get(name, (name.replace("_", " ").title(), "", ""))
        attributions.append(
            FeatureAttribution(
                feature_name=name,
                display_name=display_name,
                observed_value=round(obs, 4),
                baseline_value=round(base_mean, 4) if base_mean is not None else None,
                shap_value=round(shap_v, 6) if shap_v is not None else None,
                lime_weight=round(lime_v, 6) if lime_v is not None else None,
                importance=round(importance, 6),
                direction=direction,
                unit=unit,
            )
        )

    risk_drivers = sorted(
        (a for a in attributions if a.direction == "increases_risk" and a.importance > 0),
        key=lambda item: item.importance,
        reverse=True,
    )
    if len(risk_drivers) < top_k:
        seen = {a.feature_name for a in risk_drivers}
        extras = sorted(
            (a for a in attributions if a.feature_name not in seen and a.importance > 0),
            key=lambda item: item.importance,
            reverse=True,
        )
        top_features = (risk_drivers + extras)[:top_k]
    else:
        top_features = risk_drivers[:top_k]

    comparisons: list[NormalComparison] = []
    comparison_sentences: list[str] = []
    for attr in top_features[:4]:
        stats = baselines.get(attr.feature_name, {})
        base_mean = stats.get("mean")
        base_p95 = stats.get("p95")
        obs_str = _format_value(attr.observed_value, attr.unit)
        if base_mean is not None:
            mean_str = _format_value(float(base_mean), attr.unit)
            if base_p95 is not None:
                norm_str = f"~{mean_str} (typical upper limit: {_format_value(float(base_p95), attr.unit)})"
            else:
                norm_str = f"~{mean_str}"
            denom = max(abs(float(base_mean)), 0.1)
            dev_factor = round(attr.observed_value / denom, 2)
            comparison_sentences.append(
                f"{attr.display_name}: observed {obs_str} vs normal {norm_str} ({dev_factor}x baseline)."
            )
        else:
            norm_str = "No calibrated baseline"
            dev_factor = None
            comparison_sentences.append(f"{attr.display_name}: observed {obs_str}.")

        comparisons.append(
            NormalComparison(
                feature_name=attr.feature_name,
                display_name=attr.display_name,
                normal_baseline=norm_str,
                observed_value=obs_str,
                deviation_factor=dev_factor,
            )
        )

    threat_desc, rec_steps = _THREAT_PLAIN_EXPLANATIONS.get(
        alert.threat_category,
        _THREAT_PLAIN_EXPLANATIONS[ThreatCategory.ANOMALOUS_TRAFFIC],
    )
    if dry_run:
        remediation_list = [
            *rec_steps,
            "Safe Simulation Mode is active: blocking actions are logged safely without modifying host firewall rules.",
        ]
    else:
        remediation_list = list(rec_steps)

    top_reason_parts: list[str] = []
    for attr in top_features[:3]:
        _, unit, plain_meaning = FEATURE_METADATA.get(
            attr.feature_name,
            (attr.display_name, attr.unit, "anomalous behavior"),
        )
        obs_str = _format_value(attr.observed_value, unit)
        top_reason_parts.append(f"{attr.display_name} ({obs_str} — {plain_meaning})")

    if alert.scores.triggered_rules:
        rules_text = ", ".join(r.replace("rule_", "").replace("_", " ") for r in alert.scores.triggered_rules)
        rule_clause = f" Deterministic safety rules also matched: {rules_text}."
    else:
        rule_clause = ""

    narrative = (
        f"Traffic from {alert.src_ip} toward {alert.dst_ip} "
        f"(port {alert.dst_port or flow.dominant_dst_port}/{alert.protocol.value}) "
        f"shows signs of {threat_desc}. "
        f"The hybrid AI engine rated this {alert.severity.value.upper()} risk with "
        f"{alert.confidence * 100:.0f}% confidence."
    )
    why_flagged = (
        "Flagged primarily because of: " + "; ".join(top_reason_parts) + "." + rule_clause
        if top_reason_parts
        else "Flagged due to combined anomaly and rule-threshold signals." + rule_clause
    )
    normal_vs_alert = " ".join(comparison_sentences)
    remediation = " ".join(f"{idx + 1}. {step}" for idx, step in enumerate(remediation_list))

    if shap_result is not None and lime_result is not None:
        method = XaiMethod.HYBRID
    elif shap_result is not None:
        method = XaiMethod.SHAP
    elif lime_result is not None:
        method = XaiMethod.LIME
    else:
        method = XaiMethod.RULE_ONLY

    return XaiReport(
        alert_id=alert.alert_id,
        method=method,
        computation_time_ms=round(elapsed_ms, 2),
        top_features=top_features,
        comparisons=comparisons,
        remediation_steps=remediation_list,
        shap_base_value=round(shap_result.base_value, 6) if shap_result else None,
        lime_intercept=round(lime_result.intercept, 6) if lime_result else None,
        lime_local_prediction=round(lime_result.local_prediction, 6) if lime_result else None,
        narrative=narrative,
        why_flagged=why_flagged,
        normal_vs_alert=normal_vs_alert,
        remediation=remediation,
    )
