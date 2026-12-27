"""Alert routing, severity/confidence evaluation, and time-window deduplication."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from config.settings import Settings, get_settings
from response.policy_engine import PolicyEngine
from schemas.telemetry import (
    SEVERITY_RANK,
    AlertSeverity,
    PolicyDecision,
    ThreatAlert,
    ThreatCategory,
    severity_at_least,
)

DedupKey = tuple[str, str, ThreatCategory]


@dataclass
class _DedupBucket:
    """Active deduplication window tracking a consolidated ThreatAlert."""

    window_start: datetime
    alert: ThreatAlert


@dataclass
class RouteOutcome:
    """Result of routing an alert through deduplication and policy enforcement."""

    alert: ThreatAlert
    is_duplicate: bool
    policy_decision: PolicyDecision | None = None
    should_notify: bool = False


class AlertRouter:
    """Deduplicates alerts over a sliding time window and triggers policy actions."""

    def __init__(
        self,
        policy_engine: PolicyEngine | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.policy_engine = policy_engine or PolicyEngine(self.settings)
        self._buckets: dict[DedupKey, _DedupBucket] = {}

    @property
    def dedup_window_seconds(self) -> float:
        return self.settings.response.dedup_window_seconds

    def active_bucket_count(self) -> int:
        return len(self._buckets)

    def route(self, alert: ThreatAlert) -> RouteOutcome:
        """Deduplicate incoming alert within time window and apply policy rules if new."""
        normalized = self._normalize_severity_and_confidence(alert)
        key: DedupKey = (normalized.src_ip, normalized.dst_ip, normalized.threat_category)
        existing = self._buckets.get(key)

        if existing is not None and self.dedup_window_seconds > 0.0:
            elapsed = (normalized.detected_at - existing.window_start).total_seconds()
            if 0.0 <= elapsed < self.dedup_window_seconds:
                merged = self._merge_alerts(existing.alert, normalized)
                existing.alert = merged
                return RouteOutcome(
                    alert=merged,
                    is_duplicate=True,
                    policy_decision=None,
                    should_notify=False,
                )

        # New deduplication window starts
        self._prune_expired_buckets(normalized.detected_at)
        self._buckets[key] = _DedupBucket(
            window_start=normalized.detected_at,
            alert=normalized,
        )

        decision: PolicyDecision | None = None
        if self._should_auto_block(normalized):
            decision = self.policy_engine.block_ip(
                normalized.src_ip,
                reason=f"Auto-mitigation for {normalized.threat_category.value} ({normalized.severity.value})",
                alert_id=normalized.alert_id,
            )
            normalized.policy_action = decision.action
            normalized.is_dry_run = decision.dry_run

        should_notify = severity_at_least(
            normalized.severity,
            self.settings.notifications.notify_min_severity,
        )
        return RouteOutcome(
            alert=normalized,
            is_duplicate=False,
            policy_decision=decision,
            should_notify=should_notify,
        )

    def _should_auto_block(self, alert: ThreatAlert) -> bool:
        resp = self.settings.response
        if not resp.auto_block_enabled:
            return False
        if alert.confidence < resp.auto_block_min_confidence:
            return False
        return severity_at_least(alert.severity, resp.auto_block_min_severity)

    @staticmethod
    def _normalize_severity_and_confidence(alert: ThreatAlert) -> ThreatAlert:
        """Ensure severity aligns monotonically with hybrid confidence scores."""
        conf = alert.confidence
        derived_sev = alert.severity
        if conf >= 0.90 and SEVERITY_RANK[derived_sev] < SEVERITY_RANK[AlertSeverity.CRITICAL]:
            derived_sev = AlertSeverity.CRITICAL
        elif conf >= 0.75 and SEVERITY_RANK[derived_sev] < SEVERITY_RANK[AlertSeverity.HIGH]:
            derived_sev = AlertSeverity.HIGH
        elif conf >= 0.60 and SEVERITY_RANK[derived_sev] < SEVERITY_RANK[AlertSeverity.MEDIUM]:
            derived_sev = AlertSeverity.MEDIUM

        if derived_sev == alert.severity:
            return alert
        return alert.model_copy(update={"severity": derived_sev})

    @staticmethod
    def _merge_alerts(existing: ThreatAlert, incoming: ThreatAlert) -> ThreatAlert:
        higher_sev = (
            incoming.severity
            if SEVERITY_RANK[incoming.severity] > SEVERITY_RANK[existing.severity]
            else existing.severity
        )
        higher_conf = max(existing.confidence, incoming.confidence)
        xai_report = existing.xai_report or incoming.xai_report
        flow_summary = incoming.flow_summary or existing.flow_summary
        return existing.model_copy(
            update={
                "dedup_count": existing.dedup_count + 1,
                "last_seen": max(existing.last_seen or existing.detected_at, incoming.detected_at),
                "severity": higher_sev,
                "confidence": higher_conf,
                "scores": incoming.scores if incoming.confidence >= existing.confidence else existing.scores,
                "flow_summary": flow_summary,
                "xai_report": xai_report,
            }
        )

    def _prune_expired_buckets(self, reference_time: datetime) -> None:
        if self.dedup_window_seconds <= 0.0:
            self._buckets.clear()
            return
        stale_keys = [
            key
            for key, bucket in self._buckets.items()
            if (reference_time - bucket.window_start).total_seconds() >= self.dedup_window_seconds
        ]
        for key in stale_keys:
            self._buckets.pop(key, None)
