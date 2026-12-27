"""Optional async webhook and SMTP email alert dispatchers."""

from __future__ import annotations

import asyncio
from email.message import EmailMessage
import logging
import smtplib
from typing import Any

import httpx

from config.settings import Settings, get_settings
from schemas.telemetry import ThreatAlert, severity_at_least

logger = logging.getLogger(__name__)


def format_alert_payload(alert: ThreatAlert) -> dict[str, Any]:
    """Serialize a ThreatAlert and plain-English XAI summary for webhook consumers."""
    payload: dict[str, Any] = {
        "alert_id": alert.alert_id,
        "detected_at": alert.detected_at.isoformat(),
        "src_ip": alert.src_ip,
        "dst_ip": alert.dst_ip,
        "dst_port": alert.dst_port,
        "protocol": alert.protocol.value,
        "threat_category": alert.threat_category.value,
        "severity": alert.severity.value,
        "confidence": alert.confidence,
        "policy_action": alert.policy_action.value,
        "is_dry_run": alert.is_dry_run,
    }
    if alert.xai_report is not None:
        payload["xai"] = {
            "narrative": alert.xai_report.narrative,
            "why_flagged": alert.xai_report.why_flagged,
            "normal_vs_alert": alert.xai_report.normal_vs_alert,
            "remediation": alert.xai_report.remediation,
        }
    return payload


class NotificationDispatcher:
    """Dispatches non-blocking webhook and email notifications for qualifying alerts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    async def notify(self, alert: ThreatAlert) -> dict[str, bool]:
        """Dispatch enabled notifications for an alert without raising on transport errors."""
        results = {"webhook": False, "email": False}
        cfg = self.settings.notifications

        if not severity_at_least(alert.severity, cfg.notify_min_severity):
            return results

        tasks = []
        if cfg.webhook_enabled and cfg.webhook_url:
            tasks.append(("webhook", self._send_webhook(alert)))
        if cfg.email_enabled and cfg.smtp_host and cfg.email_from and cfg.email_to:
            tasks.append(("email", self._send_email(alert)))

        if not tasks:
            return results

        outcomes = await asyncio.gather(*(coro for _, coro in tasks), return_exceptions=True)
        for (channel, _), outcome in zip(tasks, outcomes, strict=True):
            if isinstance(outcome, Exception):
                logger.warning("Notification %s failed for %s: %s", channel, alert.alert_id, outcome)
                results[channel] = False
            else:
                results[channel] = bool(outcome)
        return results

    async def _send_webhook(self, alert: ThreatAlert) -> bool:
        cfg = self.settings.notifications
        assert cfg.webhook_url is not None
        payload = format_alert_payload(alert)
        async with httpx.AsyncClient(timeout=cfg.webhook_timeout_seconds) as client:
            response = await client.post(cfg.webhook_url, json=payload)
            response.raise_for_status()
        return True

    async def _send_email(self, alert: ThreatAlert) -> bool:
        return await asyncio.to_thread(self._send_email_sync, alert)

    def _send_email_sync(self, alert: ThreatAlert) -> bool:
        cfg = self.settings.notifications
        assert cfg.smtp_host and cfg.email_from and cfg.email_to

        msg = EmailMessage()
        msg["Subject"] = (
            f"[{alert.severity.value.upper()}] {alert.threat_category.value} "
            f"from {alert.src_ip} -> {alert.dst_ip}"
        )
        msg["From"] = cfg.email_from
        msg["To"] = ", ".join(cfg.email_to)

        lines = [
            f"Alert ID: {alert.alert_id}",
            f"Threat: {alert.threat_category.value}",
            f"Severity: {alert.severity.value.upper()} ({alert.confidence * 100:.1f}% confidence)",
            f"Source -> Destination: {alert.src_ip} -> {alert.dst_ip}:{alert.dst_port or 0}/{alert.protocol.value}",
            f"Policy Action: {alert.policy_action.value} (dry_run={alert.is_dry_run})",
        ]
        if alert.xai_report is not None:
            lines.extend(
                [
                    "",
                    "Summary:",
                    alert.xai_report.narrative,
                    "",
                    "Why Flagged:",
                    alert.xai_report.why_flagged,
                    "",
                    "Normal vs Alert:",
                    alert.xai_report.normal_vs_alert,
                    "",
                    "Recommended Action:",
                    alert.xai_report.remediation,
                ]
            )
        msg.set_content("\n".join(lines))

        with smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=10.0) as server:
            if cfg.smtp_use_tls:
                server.starttls()
            if cfg.smtp_username and cfg.smtp_password:
                server.login(cfg.smtp_username, cfg.smtp_password)
            server.send_message(msg)
        return True
