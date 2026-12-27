"""Async SQLite persistence store for sessions, alerts, XAI reports, blocked IPs, and traffic stats."""

from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any

import aiosqlite

from schemas.telemetry import (
    AlertSeverity,
    BlockedIpRecord,
    CaptureSession,
    DetectionScores,
    FeatureAttribution,
    FlowFeatures,
    NormalComparison,
    PolicyActionType,
    ThreatAlert,
    ThreatCategory,
    TrafficStatsSnapshot,
    TransportProtocol,
    XaiMethod,
    XaiReport,
)

MIGRATIONS_PATH = Path(__file__).resolve().parent / "migrations.sql"


class SQLiteStore:
    """Async SQLite repository backed by aiosqlite."""

    def __init__(self, db_path: Path, *, wal_mode: bool = True) -> None:
        self.db_path = db_path
        self.wal_mode = wal_mode
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """Open connection, apply pragmas, and run idempotent migrations."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA foreign_keys = ON;")
        if self.wal_mode:
            await self._conn.execute("PRAGMA journal_mode = WAL;")

        sql = MIGRATIONS_PATH.read_text(encoding="utf-8")
        await self._conn.executescript(sql)
        await self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            ("001_initial", datetime.now(UTC).isoformat()),
        )
        await self._conn.commit()

    async def close(self) -> None:
        """Close the active SQLite connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _db(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteStore has not been initialized. Call initialize() first.")
        return self._conn

    async def create_session(self, session: CaptureSession) -> CaptureSession:
        db = self._db()
        await db.execute(
            """
            INSERT INTO sessions (
                session_id, mode, interface, replay_source, started_at, ended_at,
                status, packets_processed, flows_evaluated, alerts_generated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session.session_id,
                session.mode,
                session.interface,
                session.replay_source,
                session.started_at.isoformat(),
                session.ended_at.isoformat() if session.ended_at else None,
                session.status,
                session.packets_processed,
                session.flows_evaluated,
                session.alerts_generated,
            ),
        )
        await db.commit()
        return session

    async def update_session(self, session: CaptureSession) -> None:
        db = self._db()
        await db.execute(
            """
            UPDATE sessions
            SET ended_at = ?, status = ?, packets_processed = ?,
                flows_evaluated = ?, alerts_generated = ?
            WHERE session_id = ?
            """,
            (
                session.ended_at.isoformat() if session.ended_at else None,
                session.status,
                session.packets_processed,
                session.flows_evaluated,
                session.alerts_generated,
                session.session_id,
            ),
        )
        await db.commit()

    async def list_sessions(self, limit: int = 25) -> list[CaptureSession]:
        db = self._db()
        cursor = await db.execute(
            "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            CaptureSession(
                session_id=row["session_id"],
                mode=row["mode"],
                interface=row["interface"],
                replay_source=row["replay_source"],
                started_at=datetime.fromisoformat(row["started_at"]),
                ended_at=datetime.fromisoformat(row["ended_at"]) if row["ended_at"] else None,
                status=row["status"],
                packets_processed=row["packets_processed"],
                flows_evaluated=row["flows_evaluated"],
                alerts_generated=row["alerts_generated"],
            )
            for row in rows
        ]

    async def upsert_alert(self, alert: ThreatAlert) -> None:
        """Persist a new ThreatAlert or update deduplicated counters/XAI if it exists."""
        db = self._db()
        await db.execute(
            """
            INSERT INTO alerts (
                alert_id, session_id, flow_id, detected_at, src_ip, dst_ip,
                src_port, dst_port, protocol, threat_category, severity, confidence,
                scores_json, flow_summary_json, dedup_count, first_seen, last_seen,
                policy_action, is_dry_run, acknowledged
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(alert_id) DO UPDATE SET
                severity = excluded.severity,
                confidence = excluded.confidence,
                scores_json = excluded.scores_json,
                flow_summary_json = COALESCE(excluded.flow_summary_json, alerts.flow_summary_json),
                dedup_count = excluded.dedup_count,
                last_seen = excluded.last_seen,
                policy_action = excluded.policy_action,
                is_dry_run = excluded.is_dry_run,
                acknowledged = excluded.acknowledged
            """,
            (
                alert.alert_id,
                alert.session_id,
                alert.flow_id,
                alert.detected_at.isoformat(),
                alert.src_ip,
                alert.dst_ip,
                alert.src_port,
                alert.dst_port,
                alert.protocol.value,
                alert.threat_category.value,
                alert.severity.value,
                alert.confidence,
                alert.scores.model_dump_json(),
                alert.flow_summary.model_dump_json() if alert.flow_summary else None,
                alert.dedup_count,
                (alert.first_seen or alert.detected_at).isoformat(),
                (alert.last_seen or alert.detected_at).isoformat(),
                alert.policy_action.value,
                int(alert.is_dry_run),
                int(alert.acknowledged),
            ),
        )
        if alert.xai_report is not None:
            await self._upsert_xai_report_conn(db, alert.xai_report)
        await db.commit()

    async def upsert_xai_report(self, report: XaiReport) -> None:
        db = self._db()
        await self._upsert_xai_report_conn(db, report)
        await db.commit()

    @staticmethod
    async def _upsert_xai_report_conn(db: aiosqlite.Connection, report: XaiReport) -> None:
        await db.execute(
            """
            INSERT INTO xai_explanations (
                report_id, alert_id, generated_at, method, computation_time_ms,
                top_features_json, comparisons_json, remediation_steps_json,
                shap_base_value, lime_intercept, lime_local_prediction,
                narrative, why_flagged, normal_vs_alert, remediation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(alert_id) DO UPDATE SET
                generated_at = excluded.generated_at,
                method = excluded.method,
                computation_time_ms = excluded.computation_time_ms,
                top_features_json = excluded.top_features_json,
                comparisons_json = excluded.comparisons_json,
                remediation_steps_json = excluded.remediation_steps_json,
                shap_base_value = excluded.shap_base_value,
                lime_intercept = excluded.lime_intercept,
                lime_local_prediction = excluded.lime_local_prediction,
                narrative = excluded.narrative,
                why_flagged = excluded.why_flagged,
                normal_vs_alert = excluded.normal_vs_alert,
                remediation = excluded.remediation
            """,
            (
                report.report_id,
                report.alert_id,
                report.generated_at.isoformat(),
                report.method.value,
                report.computation_time_ms,
                json.dumps([item.model_dump() for item in report.top_features]),
                json.dumps([item.model_dump() for item in report.comparisons]),
                json.dumps(report.remediation_steps),
                report.shap_base_value,
                report.lime_intercept,
                report.lime_local_prediction,
                report.narrative,
                report.why_flagged,
                report.normal_vs_alert,
                report.remediation,
            ),
        )

    async def get_alert(self, alert_id: str) -> ThreatAlert | None:
        db = self._db()
        cursor = await db.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,))
        row = await cursor.fetchone()
        if row is None:
            return None
        xai = await self.get_xai_report(alert_id)
        return self._row_to_alert(row, xai=xai)

    async def get_xai_report(self, alert_id: str) -> XaiReport | None:
        db = self._db()
        cursor = await db.execute(
            "SELECT * FROM xai_explanations WHERE alert_id = ?",
            (alert_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return XaiReport(
            report_id=row["report_id"],
            alert_id=row["alert_id"],
            generated_at=datetime.fromisoformat(row["generated_at"]),
            method=XaiMethod(row["method"]),
            computation_time_ms=row["computation_time_ms"],
            top_features=[
                FeatureAttribution.model_validate(item)
                for item in json.loads(row["top_features_json"])
            ],
            comparisons=[
                NormalComparison.model_validate(item)
                for item in json.loads(row["comparisons_json"])
            ],
            remediation_steps=json.loads(row["remediation_steps_json"]),
            shap_base_value=row["shap_base_value"],
            lime_intercept=row["lime_intercept"],
            lime_local_prediction=row["lime_local_prediction"],
            narrative=row["narrative"],
            why_flagged=row["why_flagged"],
            normal_vs_alert=row["normal_vs_alert"],
            remediation=row["remediation"],
        )

    async def list_alerts(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        severity: str | None = None,
        category: str | None = None,
        search_ip: str | None = None,
        include_xai: bool = False,
    ) -> list[ThreatAlert]:
        db = self._db()
        clauses: list[str] = []
        params: list[Any] = []
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if category:
            clauses.append("threat_category = ?")
            params.append(category)
        if search_ip:
            clauses.append("(src_ip LIKE ? OR dst_ip LIKE ?)")
            params.extend([f"%{search_ip}%", f"%{search_ip}%"])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM alerts {where_sql} ORDER BY last_seen DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        cursor = await db.execute(query, tuple(params))
        rows = await cursor.fetchall()

        alerts: list[ThreatAlert] = []
        for row in rows:
            xai = await self.get_xai_report(row["alert_id"]) if include_xai else None
            alerts.append(self._row_to_alert(row, xai=xai))
        return alerts

    async def acknowledge_alert(self, alert_id: str, *, acknowledged: bool = True) -> bool:
        db = self._db()
        cursor = await db.execute(
            "UPDATE alerts SET acknowledged = ? WHERE alert_id = ?",
            (int(acknowledged), alert_id),
        )
        await db.commit()
        return cursor.rowcount > 0

    async def upsert_blocked_ip(self, record: BlockedIpRecord) -> None:
        db = self._db()
        await db.execute(
            """
            INSERT INTO blocked_ips (
                ip, reason, blocked_at, expires_at, dry_run, backend, active, alert_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ip) DO UPDATE SET
                reason = excluded.reason,
                blocked_at = excluded.blocked_at,
                expires_at = excluded.expires_at,
                dry_run = excluded.dry_run,
                backend = excluded.backend,
                active = excluded.active,
                alert_id = excluded.alert_id
            """,
            (
                record.ip,
                record.reason,
                record.blocked_at.isoformat(),
                record.expires_at.isoformat() if record.expires_at else None,
                int(record.dry_run),
                record.backend,
                int(record.active),
                record.alert_id,
            ),
        )
        await db.commit()

    async def mark_ip_unblocked(self, ip: str) -> None:
        db = self._db()
        await db.execute("UPDATE blocked_ips SET active = 0 WHERE ip = ?", (ip,))
        await db.commit()

    async def list_blocked_ips(self, *, active_only: bool = True) -> list[BlockedIpRecord]:
        db = self._db()
        sql = (
            "SELECT * FROM blocked_ips WHERE active = 1 ORDER BY blocked_at DESC"
            if active_only
            else "SELECT * FROM blocked_ips ORDER BY blocked_at DESC"
        )
        cursor = await db.execute(sql)
        rows = await cursor.fetchall()
        return [
            BlockedIpRecord(
                ip=row["ip"],
                reason=row["reason"],
                blocked_at=datetime.fromisoformat(row["blocked_at"]),
                expires_at=datetime.fromisoformat(row["expires_at"]) if row["expires_at"] else None,
                dry_run=bool(row["dry_run"]),
                backend=row["backend"],
                active=bool(row["active"]),
                alert_id=row["alert_id"],
            )
            for row in rows
        ]

    async def insert_traffic_stats(self, snapshot: TrafficStatsSnapshot) -> None:
        db = self._db()
        await db.execute(
            """
            INSERT INTO traffic_stats (
                timestamp, session_id, packets_per_sec, bytes_per_sec, active_flows,
                total_packets, total_bytes, total_alerts, active_blocked_ips,
                dropped_packets, avg_inference_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snapshot.timestamp.isoformat(),
                snapshot.session_id,
                snapshot.packets_per_sec,
                snapshot.bytes_per_sec,
                snapshot.active_flows,
                snapshot.total_packets,
                snapshot.total_bytes,
                snapshot.total_alerts,
                snapshot.active_blocked_ips,
                snapshot.dropped_packets,
                snapshot.avg_inference_ms,
            ),
        )
        await db.commit()

    async def list_traffic_stats(self, *, limit: int = 120) -> list[TrafficStatsSnapshot]:
        db = self._db()
        cursor = await db.execute(
            "SELECT * FROM traffic_stats ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        rows = list(await cursor.fetchall())
        rows.reverse()
        return [
            TrafficStatsSnapshot(
                timestamp=datetime.fromisoformat(row["timestamp"]),
                session_id=row["session_id"],
                packets_per_sec=row["packets_per_sec"],
                bytes_per_sec=row["bytes_per_sec"],
                active_flows=row["active_flows"],
                total_packets=row["total_packets"],
                total_bytes=row["total_bytes"],
                total_alerts=row["total_alerts"],
                active_blocked_ips=row["active_blocked_ips"],
                dropped_packets=row["dropped_packets"],
                avg_inference_ms=row["avg_inference_ms"],
            )
            for row in rows
        ]

    async def get_summary_counts(self) -> dict[str, Any]:
        db = self._db()
        alert_total = await (await db.execute("SELECT COUNT(*) FROM alerts")).fetchone()
        blocked_total = await (
            await db.execute("SELECT COUNT(*) FROM blocked_ips WHERE active = 1")
        ).fetchone()
        sev_rows = await (
            await db.execute("SELECT severity, COUNT(*) AS cnt FROM alerts GROUP BY severity")
        ).fetchall()
        cat_rows = await (
            await db.execute(
                "SELECT threat_category, COUNT(*) AS cnt FROM alerts GROUP BY threat_category"
            )
        ).fetchall()

        return {
            "total_alerts": int(alert_total[0]) if alert_total else 0,
            "active_blocked_ips": int(blocked_total[0]) if blocked_total else 0,
            "by_severity": {row["severity"]: int(row["cnt"]) for row in sev_rows},
            "by_category": {row["threat_category"]: int(row["cnt"]) for row in cat_rows},
        }

    @staticmethod
    def _row_to_alert(row: aiosqlite.Row, *, xai: XaiReport | None = None) -> ThreatAlert:
        flow_json = row["flow_summary_json"]
        return ThreatAlert(
            alert_id=row["alert_id"],
            session_id=row["session_id"],
            flow_id=row["flow_id"],
            detected_at=datetime.fromisoformat(row["detected_at"]),
            src_ip=row["src_ip"],
            dst_ip=row["dst_ip"],
            src_port=row["src_port"],
            dst_port=row["dst_port"],
            protocol=TransportProtocol(row["protocol"]),
            threat_category=ThreatCategory(row["threat_category"]),
            severity=AlertSeverity(row["severity"]),
            confidence=float(row["confidence"]),
            scores=DetectionScores.model_validate_json(row["scores_json"]),
            flow_summary=FlowFeatures.model_validate_json(flow_json) if flow_json else None,
            xai_report=xai,
            dedup_count=int(row["dedup_count"]),
            first_seen=datetime.fromisoformat(row["first_seen"]),
            last_seen=datetime.fromisoformat(row["last_seen"]),
            policy_action=PolicyActionType(row["policy_action"]),
            is_dry_run=bool(row["is_dry_run"]),
            acknowledged=bool(row["acknowledged"]),
        )
