"""Domain-driven Pydantic telemetry, detection, XAI, response, and storage contracts."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
import ipaddress
from typing import ClassVar, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TransportProtocol(StrEnum):
    """Normalized Layer-4 transport protocols."""

    TCP = "TCP"
    UDP = "UDP"
    ICMP = "ICMP"
    OTHER = "OTHER"


class ThreatCategory(StrEnum):
    """Canonical traffic and attack classifications."""

    BENIGN = "benign"
    PORT_SCAN = "port_scan"
    SYN_FLOOD = "syn_flood"
    DDOS = "ddos"
    SSH_BRUTE_FORCE = "ssh_brute_force"
    ANOMALOUS_TRAFFIC = "anomalous_traffic"


class AlertSeverity(StrEnum):
    """SOC alert severity levels."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_RANK: dict[AlertSeverity, int] = {
    AlertSeverity.INFO: 0,
    AlertSeverity.LOW: 1,
    AlertSeverity.MEDIUM: 2,
    AlertSeverity.HIGH: 3,
    AlertSeverity.CRITICAL: 4,
}


def severity_at_least(severity: AlertSeverity | str, minimum: AlertSeverity | str) -> bool:
    """Return True if severity is at or above minimum threshold."""
    sev = AlertSeverity(severity)
    min_sev = AlertSeverity(minimum)
    return SEVERITY_RANK[sev] >= SEVERITY_RANK[min_sev]


class CaptureSource(StrEnum):
    """Provenance of ingested network telemetry."""

    LIVE_SCAPY = "live_scapy"
    REPLAY_CSV = "replay_csv"
    REPLAY_PCAP = "replay_pcap"
    SIMULATOR = "simulator"


class PolicyActionType(StrEnum):
    """Enforcement action selected or executed by the policy engine."""

    ALLOW = "allow"
    LOG_ONLY = "log_only"
    SIMULATED_BLOCK = "simulated_block"
    BLOCK = "block"
    UNBLOCK = "unblock"


class XaiMethod(StrEnum):
    """Explainable AI backend used to produce a report."""

    SHAP = "shap"
    LIME = "lime"
    HYBRID = "hybrid"
    RULE_ONLY = "rule_only"


_FIN_MASK = 0x01
_SYN_MASK = 0x02
_RST_MASK = 0x04
_PSH_MASK = 0x08
_ACK_MASK = 0x10

_PROTOCOL_ALIASES: dict[str, TransportProtocol] = {
    "tcp": TransportProtocol.TCP,
    "6": TransportProtocol.TCP,
    "udp": TransportProtocol.UDP,
    "17": TransportProtocol.UDP,
    "icmp": TransportProtocol.ICMP,
    "icmpv6": TransportProtocol.ICMP,
    "1": TransportProtocol.ICMP,
    "58": TransportProtocol.ICMP,
    "other": TransportProtocol.OTHER,
}


def _ensure_utc(value: datetime | float | int | str) -> datetime:
    """Convert epoch seconds, ISO strings, or naive datetimes to UTC-aware datetime."""
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=UTC)
    if isinstance(value, str):
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = f"{normalized[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError:
            dt = datetime.fromtimestamp(float(normalized), tz=UTC)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    raise TypeError(f"Unsupported timestamp value: {value!r}")


def _validate_ip(value: str) -> str:
    """Validate and canonicalize an IPv4 or IPv6 address."""
    return str(ipaddress.ip_address(value.strip()))


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:16]}"


class PacketEvent(BaseModel):
    """Normalized immutable network packet telemetry emitted by ingestion modules."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    timestamp: datetime = Field(default_factory=_utc_now)
    src_ip: str
    dst_ip: str
    src_port: int = Field(default=0, ge=0, le=65535)
    dst_port: int = Field(default=0, ge=0, le=65535)
    protocol: TransportProtocol = TransportProtocol.OTHER
    packet_size: int = Field(ge=0, le=1_048_576)
    payload_size: int = Field(default=0, ge=0, le=1_048_576)
    tcp_flags: int = Field(default=0, ge=0, le=255)
    syn_flag: bool = False
    ack_flag: bool = False
    fin_flag: bool = False
    rst_flag: bool = False
    psh_flag: bool = False
    ttl: int | None = Field(default=None, ge=0, le=255)
    interface: str | None = None
    source: CaptureSource = CaptureSource.REPLAY_CSV
    session_id: str | None = None
    label: str | None = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def _parse_timestamp(cls, value: datetime | float | int | str) -> datetime:
        return _ensure_utc(value)

    @field_validator("src_ip", "dst_ip")
    @classmethod
    def _parse_ip(cls, value: str) -> str:
        return _validate_ip(value)

    @field_validator("protocol", mode="before")
    @classmethod
    def _normalize_protocol(cls, value: TransportProtocol | str | int) -> TransportProtocol:
        if isinstance(value, TransportProtocol):
            return value
        key = str(value).strip().lower()
        return _PROTOCOL_ALIASES.get(key, TransportProtocol.OTHER)

    @model_validator(mode="after")
    def _sync_tcp_flags(self) -> PacketEvent:
        merged_flags = self.tcp_flags
        if self.fin_flag:
            merged_flags |= _FIN_MASK
        if self.syn_flag:
            merged_flags |= _SYN_MASK
        if self.rst_flag:
            merged_flags |= _RST_MASK
        if self.psh_flag:
            merged_flags |= _PSH_MASK
        if self.ack_flag:
            merged_flags |= _ACK_MASK

        object.__setattr__(self, "tcp_flags", merged_flags)
        object.__setattr__(self, "fin_flag", bool(merged_flags & _FIN_MASK))
        object.__setattr__(self, "syn_flag", bool(merged_flags & _SYN_MASK))
        object.__setattr__(self, "rst_flag", bool(merged_flags & _RST_MASK))
        object.__setattr__(self, "psh_flag", bool(merged_flags & _PSH_MASK))
        object.__setattr__(self, "ack_flag", bool(merged_flags & _ACK_MASK))
        return self


class FlowFeatures(BaseModel):
    """Sliding-window behavioral flow features emitted by FlowAggregator."""

    NUMERIC_FEATURE_NAMES: ClassVar[tuple[str, ...]] = (
        "duration_seconds",
        "packet_count",
        "byte_count",
        "packet_rate",
        "byte_rate",
        "avg_packet_size",
        "min_packet_size",
        "max_packet_size",
        "std_packet_size",
        "iat_mean",
        "iat_std",
        "iat_min",
        "iat_max",
        "syn_count",
        "ack_count",
        "fin_count",
        "rst_count",
        "psh_count",
        "syn_ack_ratio",
        "syn_ratio",
        "rst_ratio",
        "unique_src_ports",
        "unique_dst_ports",
        "unique_dst_ips",
        "port_entropy",
        "ssh_packet_ratio",
        "well_known_port_ratio",
    )

    flow_id: str = Field(default_factory=lambda: _new_id("flow"))
    session_id: str | None = None
    src_ip: str
    dst_ip: str
    protocol: TransportProtocol = TransportProtocol.TCP
    window_start: datetime
    window_end: datetime
    dominant_dst_port: int = Field(default=0, ge=0, le=65535)
    ground_truth_label: str | None = None

    # Volume & rate metrics
    duration_seconds: float = Field(ge=0.0)
    packet_count: int = Field(ge=0)
    byte_count: int = Field(ge=0)
    packet_rate: float = Field(ge=0.0)
    byte_rate: float = Field(ge=0.0)
    avg_packet_size: float = Field(ge=0.0)
    min_packet_size: int = Field(default=0, ge=0)
    max_packet_size: int = Field(default=0, ge=0)
    std_packet_size: float = Field(default=0.0, ge=0.0)

    # Inter-arrival timing metrics
    iat_mean: float = Field(default=0.0, ge=0.0)
    iat_std: float = Field(default=0.0, ge=0.0)
    iat_min: float = Field(default=0.0, ge=0.0)
    iat_max: float = Field(default=0.0, ge=0.0)

    # TCP flag dynamics
    syn_count: int = Field(default=0, ge=0)
    ack_count: int = Field(default=0, ge=0)
    fin_count: int = Field(default=0, ge=0)
    rst_count: int = Field(default=0, ge=0)
    psh_count: int = Field(default=0, ge=0)
    syn_ack_ratio: float = Field(default=0.0, ge=0.0)
    syn_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    rst_ratio: float = Field(default=0.0, ge=0.0, le=1.0)

    # Port and target diversity
    unique_src_ports: int = Field(default=0, ge=0)
    unique_dst_ports: int = Field(default=0, ge=0)
    unique_dst_ips: int = Field(default=0, ge=0)
    port_entropy: float = Field(default=0.0, ge=0.0)
    ssh_packet_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    well_known_port_ratio: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("src_ip", "dst_ip")
    @classmethod
    def _parse_ip(cls, value: str) -> str:
        return _validate_ip(value)

    @field_validator("window_start", "window_end", mode="before")
    @classmethod
    def _parse_window_ts(cls, value: datetime | float | int | str) -> datetime:
        return _ensure_utc(value)

    @model_validator(mode="after")
    def _validate_window(self) -> FlowFeatures:
        if self.window_end < self.window_start:
            raise ValueError("window_end must be greater than or equal to window_start.")
        return self

    def to_feature_dict(self) -> dict[str, float]:
        """Export all numeric behavioral features as a float dictionary."""
        return {name: float(getattr(self, name)) for name in self.NUMERIC_FEATURE_NAMES}

    def to_feature_vector(self, feature_names: Sequence[str] | None = None) -> list[float]:
        """Return ordered feature floats aligned to an optional model manifest feature list."""
        names = feature_names or self.NUMERIC_FEATURE_NAMES
        feature_map = self.to_feature_dict()
        missing = [name for name in names if name not in feature_map]
        if missing:
            raise KeyError(f"Unknown feature names requested from FlowFeatures: {missing}")
        return [feature_map[name] for name in names]


class FeatureAttribution(BaseModel):
    """Per-feature SHAP/LIME attribution explaining why a flow was flagged."""

    feature_name: str
    display_name: str
    observed_value: float
    baseline_value: float | None = None
    shap_value: float | None = None
    lime_weight: float | None = None
    importance: float = Field(ge=0.0)
    direction: Literal["increases_risk", "decreases_risk", "neutral"] = "increases_risk"
    unit: str = ""


class NormalComparison(BaseModel):
    """Structured baseline-vs-alert feature comparison for analyst review."""

    feature_name: str
    display_name: str
    normal_baseline: str
    observed_value: str
    deviation_factor: float | None = None


class XaiReport(BaseModel):
    """Explainable AI report with attributions and 4-part plain-English SOC summary."""

    report_id: str = Field(default_factory=lambda: _new_id("xai"))
    alert_id: str
    generated_at: datetime = Field(default_factory=_utc_now)
    method: XaiMethod = XaiMethod.HYBRID
    computation_time_ms: float = Field(default=0.0, ge=0.0)
    top_features: list[FeatureAttribution] = Field(default_factory=list)
    comparisons: list[NormalComparison] = Field(default_factory=list)
    remediation_steps: list[str] = Field(default_factory=list)
    shap_base_value: float | None = None
    lime_intercept: float | None = None
    lime_local_prediction: float | None = None

    # Required 4-part plain-English analyst explanation
    narrative: str
    why_flagged: str
    normal_vs_alert: str
    remediation: str

    @field_validator("generated_at", mode="before")
    @classmethod
    def _parse_generated_at(cls, value: datetime | float | int | str) -> datetime:
        return _ensure_utc(value)


class DetectionScores(BaseModel):
    """Transparent hybrid scoring breakdown across unsupervised, supervised, and rule layers."""

    isolation_forest_score: float | None = Field(default=None, ge=0.0, le=1.0)
    isolation_forest_anomaly: bool = False
    supervised_label: ThreatCategory | None = None
    supervised_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    supervised_probabilities: dict[str, float] = Field(default_factory=dict)
    model_votes: dict[str, float] = Field(default_factory=dict)
    rule_score: float = Field(default=0.0, ge=0.0, le=1.0)
    triggered_rules: list[str] = Field(default_factory=list)
    hybrid_score: float = Field(ge=0.0, le=1.0)
    inference_latency_ms: float = Field(default=0.0, ge=0.0)


class ThreatAlert(BaseModel):
    """Actionable security alert produced by DetectionEngine and routed by AlertRouter."""

    alert_id: str = Field(default_factory=lambda: _new_id("alert"))
    session_id: str | None = None
    flow_id: str
    detected_at: datetime = Field(default_factory=_utc_now)
    src_ip: str
    dst_ip: str
    src_port: int | None = Field(default=None, ge=0, le=65535)
    dst_port: int | None = Field(default=None, ge=0, le=65535)
    protocol: TransportProtocol = TransportProtocol.TCP
    threat_category: ThreatCategory
    severity: AlertSeverity
    confidence: float = Field(ge=0.0, le=1.0)
    scores: DetectionScores
    flow_summary: FlowFeatures | None = None
    xai_report: XaiReport | None = None
    dedup_count: int = Field(default=1, ge=1)
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    policy_action: PolicyActionType = PolicyActionType.LOG_ONLY
    is_dry_run: bool = True
    acknowledged: bool = False

    @field_validator("src_ip", "dst_ip")
    @classmethod
    def _parse_ip(cls, value: str) -> str:
        return _validate_ip(value)

    @field_validator("detected_at", mode="before")
    @classmethod
    def _parse_detected_at(cls, value: datetime | float | int | str) -> datetime:
        return _ensure_utc(value)

    @field_validator("first_seen", "last_seen", mode="before")
    @classmethod
    def _parse_optional_ts(cls, value: datetime | float | int | str | None) -> datetime | None:
        return None if value is None else _ensure_utc(value)

    @model_validator(mode="after")
    def _sync_seen_timestamps(self) -> ThreatAlert:
        if self.first_seen is None:
            self.first_seen = self.detected_at
        if self.last_seen is None:
            self.last_seen = self.detected_at
        return self


class PolicyDecision(BaseModel):
    """Result of evaluating or applying a host firewall policy action."""

    decision_id: str = Field(default_factory=lambda: _new_id("pol"))
    action: PolicyActionType
    target_ip: str
    reason: str
    dry_run: bool = True
    backend: str
    command: list[str] = Field(default_factory=list)
    executed: bool = False
    created_at: datetime = Field(default_factory=_utc_now)
    expires_at: datetime | None = None
    message: str = ""

    @field_validator("target_ip")
    @classmethod
    def _parse_target_ip(cls, value: str) -> str:
        return _validate_ip(value)


class BlockedIpRecord(BaseModel):
    """Persisted record of a blocked or simulated-blocked source IP."""

    ip: str
    reason: str
    blocked_at: datetime = Field(default_factory=_utc_now)
    expires_at: datetime | None = None
    dry_run: bool = True
    backend: str = "simulation"
    active: bool = True
    alert_id: str | None = None

    @field_validator("ip")
    @classmethod
    def _parse_ip(cls, value: str) -> str:
        return _validate_ip(value)


class TrafficStatsSnapshot(BaseModel):
    """Real-time telemetry summary broadcast over WebSocket and persisted to SQLite."""

    timestamp: datetime = Field(default_factory=_utc_now)
    session_id: str | None = None
    packets_per_sec: float = Field(default=0.0, ge=0.0)
    bytes_per_sec: float = Field(default=0.0, ge=0.0)
    active_flows: int = Field(default=0, ge=0)
    total_packets: int = Field(default=0, ge=0)
    total_bytes: int = Field(default=0, ge=0)
    total_alerts: int = Field(default=0, ge=0)
    active_blocked_ips: int = Field(default=0, ge=0)
    dropped_packets: int = Field(default=0, ge=0)
    avg_inference_ms: float = Field(default=0.0, ge=0.0)


class CaptureSession(BaseModel):
    """Metadata and counters for an ingestion/detection session."""

    session_id: str = Field(default_factory=lambda: _new_id("sess"))
    mode: Literal["replay", "live", "simulation"] = "replay"
    interface: str | None = None
    replay_source: str | None = None
    started_at: datetime = Field(default_factory=_utc_now)
    ended_at: datetime | None = None
    status: Literal["running", "completed", "stopped", "error"] = "running"
    packets_processed: int = Field(default=0, ge=0)
    flows_evaluated: int = Field(default=0, ge=0)
    alerts_generated: int = Field(default=0, ge=0)


class ModelArtifactManifest(BaseModel):
    """Versioned model artifact manifest ensuring strict feature alignment at inference."""

    model_name: str
    model_type: str
    version: str = "1.0.0"
    created_at: datetime = Field(default_factory=_utc_now)
    feature_names: list[str]
    class_names: list[str] = Field(default_factory=list)
    scaler_path: str | None = None
    model_path: str
    metrics: dict[str, float] = Field(default_factory=dict)
    feature_baselines: dict[str, dict[str, float]] = Field(default_factory=dict)

    @field_validator("feature_names")
    @classmethod
    def _validate_feature_names(cls, values: list[str]) -> list[str]:
        if not values:
            raise ValueError("ModelArtifactManifest.feature_names cannot be empty.")
        if len(set(values)) != len(values):
            raise ValueError("ModelArtifactManifest.feature_names contains duplicate entries.")
        return values
