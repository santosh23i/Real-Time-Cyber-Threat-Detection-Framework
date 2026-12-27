"""Unit tests for AlertRouter deduplication, PolicyEngine dry-run & cross-platform commands, and SQLiteStore."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

from config.settings import FirewallBackend, Settings
from response.policy_engine import PolicyEngine, build_block_command, build_unblock_command
from response.router import AlertRouter
from schemas.telemetry import (
    AlertSeverity,
    DetectionScores,
    PolicyActionType,
    ThreatAlert,
    ThreatCategory,
    TransportProtocol,
)
from storage.sqlite_store import SQLiteStore


def _make_alert(
    *,
    offset_seconds: float = 0.0,
    src_ip: str = "198.51.100.44",
    dst_ip: str = "10.0.0.5",
    category: ThreatCategory = ThreatCategory.PORT_SCAN,
    severity: AlertSeverity = AlertSeverity.MEDIUM,
    confidence: float = 0.72,
) -> ThreatAlert:
    base = datetime(2026, 6, 1, 14, 0, 0, tzinfo=UTC)
    return ThreatAlert(
        flow_id=f"flow_{int(offset_seconds * 100)}",
        detected_at=base + timedelta(seconds=offset_seconds),
        src_ip=src_ip,
        dst_ip=dst_ip,
        dst_port=22,
        protocol=TransportProtocol.TCP,
        threat_category=category,
        severity=severity,
        confidence=confidence,
        scores=DetectionScores(hybrid_score=confidence, rule_score=0.7),
    )


def test_alert_router_dedup_window_and_escalation(tmp_path: Path) -> None:
    settings = Settings()
    settings.response.dedup_window_seconds = 60.0
    settings.response.auto_block_enabled = True
    settings.response.auto_block_min_severity = "high"
    settings.response.auto_block_min_confidence = 0.85
    settings.response.dry_run = True
    settings.storage.sqlite_path = tmp_path / "test.sqlite3"

    router = AlertRouter(PolicyEngine(settings), settings)

    # First alert at t=0 (medium, 0.72) -> new alert, below auto-block threshold
    out1 = router.route(_make_alert(offset_seconds=0.0, severity=AlertSeverity.MEDIUM, confidence=0.72))
    assert out1.is_duplicate is False
    assert out1.alert.dedup_count == 1
    assert out1.policy_decision is None

    # Second alert at t=20s (same src, dst, category) -> deduplicated & severity escalated
    out2 = router.route(_make_alert(offset_seconds=20.0, severity=AlertSeverity.HIGH, confidence=0.88))
    assert out2.is_duplicate is True
    assert out2.alert.dedup_count == 2
    assert out2.alert.severity == AlertSeverity.HIGH
    assert out2.alert.confidence == 0.88

    # Different category within window -> NOT deduplicated
    out3 = router.route(
        _make_alert(
            offset_seconds=25.0,
            category=ThreatCategory.SSH_BRUTE_FORCE,
            severity=AlertSeverity.CRITICAL,
            confidence=0.92,
        )
    )
    assert out3.is_duplicate is False
    assert out3.policy_decision is not None
    assert out3.policy_decision.action == PolicyActionType.SIMULATED_BLOCK
    assert out3.policy_decision.dry_run is True

    # Same key after dedup window expires (t=65s) -> fresh alert bucket
    out4 = router.route(_make_alert(offset_seconds=65.0, severity=AlertSeverity.MEDIUM, confidence=0.70))
    assert out4.is_duplicate is False
    assert out4.alert.dedup_count == 1


def test_policy_engine_safe_dry_run_and_protected_ips() -> None:
    settings = Settings()
    assert settings.response.dry_run is True
    engine = PolicyEngine(settings)

    # Loopback and protected host IPs must never be blocked
    loopback_decision = engine.block_ip("127.0.0.1", reason="test")
    assert loopback_decision.action == PolicyActionType.ALLOW
    assert loopback_decision.executed is False

    # External lab attacker IP should simulate block cleanly without modifying host firewall
    sim_block = engine.block_ip("198.51.100.77", reason="Port scan test", ttl_seconds=10)
    assert sim_block.action == PolicyActionType.SIMULATED_BLOCK
    assert sim_block.dry_run is True
    assert sim_block.executed is False
    assert len(engine.list_active_blocks()) == 1

    # TTL expiration clears active simulated block
    expired = engine.expire_stale_blocks(now=datetime.now(UTC) + timedelta(seconds=30))
    assert len(expired) == 1
    assert expired[0].action == PolicyActionType.UNBLOCK
    assert len(engine.list_active_blocks()) == 0


def test_cross_platform_firewall_command_builders() -> None:
    assert build_block_command("203.0.113.5", FirewallBackend.NFTABLES)[:4] == [
        "nft",
        "add",
        "rule",
        "inet",
    ]
    assert build_block_command("203.0.113.5", FirewallBackend.IPTABLES) == [
        "iptables",
        "-I",
        "INPUT",
        "1",
        "-s",
        "203.0.113.5",
        "-j",
        "DROP",
    ]
    assert build_block_command("2001:db8::1", FirewallBackend.IPTABLES)[0] == "ip6tables"
    win_cmd = build_block_command("203.0.113.5", FirewallBackend.NETSH)
    assert win_cmd[:4] == ["netsh", "advfirewall", "firewall", "add"]
    assert "remoteip=203.0.113.5" in win_cmd
    win_unblock = build_unblock_command("203.0.113.5", FirewallBackend.NETSH)
    assert win_unblock[:4] == ["netsh", "advfirewall", "firewall", "delete"]


def test_sqlite_store_persistence_roundtrip(tmp_path: Path) -> None:
    async def _run() -> None:
        store = SQLiteStore(tmp_path / "soc.sqlite3")
        await store.initialize()
        try:
            alert = _make_alert(confidence=0.91, severity=AlertSeverity.CRITICAL)
            await store.upsert_alert(alert)
            fetched = await store.get_alert(alert.alert_id)
            assert fetched is not None
            assert fetched.alert_id == alert.alert_id
            assert fetched.severity == AlertSeverity.CRITICAL

            acked = await store.acknowledge_alert(alert.alert_id)
            assert acked is True
            fetched_ack = await store.get_alert(alert.alert_id)
            assert fetched_ack is not None and fetched_ack.acknowledged is True
        finally:
            await store.close()

    asyncio.run(_run())
