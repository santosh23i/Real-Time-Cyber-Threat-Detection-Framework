"""Typed runtime configuration with cross-platform OS, capture, and firewall detection."""

from __future__ import annotations

import ctypes
from enum import StrEnum
from functools import lru_cache
import ipaddress
import os
from pathlib import Path
import platform
import shutil
import socket
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


class OperatingSystem(StrEnum):
    """Supported runtime operating system families."""

    LINUX = "linux"
    WINDOWS = "windows"
    DARWIN = "darwin"
    OTHER = "other"


class CaptureBackend(StrEnum):
    """Packet capture backends selected by platform and capture mode."""

    LIBPCAP = "libpcap"
    NPCAP = "npcap"
    REPLAY = "replay"


class FirewallBackend(StrEnum):
    """Firewall policy enforcement backends."""

    NFTABLES = "nftables"
    IPTABLES = "iptables"
    NETSH = "netsh"
    SIMULATION = "simulation"


class PlatformInfo(BaseModel):
    """Resolved runtime platform capabilities and active safety posture."""

    os: OperatingSystem
    os_release: str
    is_kali: bool
    capture_backend: CaptureBackend
    default_interface: str
    firewall_backend: FirewallBackend
    host_firewall_backend: FirewallBackend
    dry_run: bool
    is_privileged: bool


def detect_os() -> OperatingSystem:
    """Detect the current operating system family."""
    system = platform.system().strip().lower()
    if system == "linux":
        return OperatingSystem.LINUX
    if system == "windows":
        return OperatingSystem.WINDOWS
    if system == "darwin":
        return OperatingSystem.DARWIN
    return OperatingSystem.OTHER


def is_kali_linux() -> bool:
    """Return True when running on Kali Linux based on /etc/os-release."""
    if detect_os() != OperatingSystem.LINUX:
        return False
    os_release_path = Path("/etc/os-release")
    try:
        content = os_release_path.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False
    return "id=kali" in content or "kali gnu/linux" in content


def _detect_linux_default_interface() -> str:
    """Resolve the active Linux network interface without requiring elevated privileges."""
    route_path = Path("/proc/net/route")
    try:
        lines = route_path.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]
        for line in lines:
            fields = line.split()
            if len(fields) >= 4:
                iface, destination, _, flags_hex = fields[:4]
                if destination == "00000000" and (int(flags_hex, 16) & 0x2) and iface != "lo":
                    return iface
    except (OSError, ValueError):
        pass

    sys_net = Path("/sys/class/net")
    try:
        candidates = sorted(p.name for p in sys_net.iterdir() if p.name != "lo")
        for state in ("up", "unknown"):
            for iface in candidates:
                try:
                    operstate = (sys_net / iface / "operstate").read_text(
                        encoding="utf-8", errors="ignore"
                    ).strip().lower()
                    if operstate == state:
                        return iface
                except OSError:
                    continue
        if candidates:
            return candidates[0]
    except OSError:
        pass

    return "eth0"


def detect_default_interface(os_type: OperatingSystem | None = None) -> str:
    """Select a sensible default capture interface for the detected OS."""
    resolved_os = os_type or detect_os()
    if resolved_os == OperatingSystem.LINUX:
        return _detect_linux_default_interface()
    if resolved_os == OperatingSystem.WINDOWS:
        return "Ethernet"
    if resolved_os == OperatingSystem.DARWIN:
        return "en0"
    return "eth0"


def detect_firewall_backend(os_type: OperatingSystem | None = None) -> FirewallBackend:
    """Detect the host firewall CLI backend available on the current OS."""
    resolved_os = os_type or detect_os()
    if resolved_os == OperatingSystem.LINUX:
        if shutil.which("nft"):
            return FirewallBackend.NFTABLES
        if shutil.which("iptables"):
            return FirewallBackend.IPTABLES
        return FirewallBackend.SIMULATION
    if resolved_os == OperatingSystem.WINDOWS:
        if shutil.which("netsh"):
            return FirewallBackend.NETSH
        return FirewallBackend.SIMULATION
    return FirewallBackend.SIMULATION


def is_process_privileged(os_type: OperatingSystem | None = None) -> bool:
    """Return True if the current process runs with root or Administrator privileges."""
    resolved_os = os_type or detect_os()
    if resolved_os in (OperatingSystem.LINUX, OperatingSystem.DARWIN, OperatingSystem.OTHER):
        geteuid = getattr(os, "geteuid", None)
        return bool(geteuid is not None and geteuid() == 0)
    if resolved_os == OperatingSystem.WINDOWS:
        try:
            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                return bool(windll.shell32.IsUserAnAdmin() != 0)
        except Exception:
            return False
    return False


def discover_local_ips() -> set[str]:
    """Best-effort discovery of local host IP addresses to prevent self-lockout."""
    local_ips: set[str] = {"127.0.0.1", "::1"}
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None):
            addr = info[4][0].split("%")[0]
            local_ips.add(str(ipaddress.ip_address(addr)))
    except (OSError, ValueError):
        pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            local_ips.add(sock.getsockname()[0])
    except OSError:
        pass

    return local_ips


class AppSettings(BaseModel):
    """Top-level application metadata and logging settings."""

    name: str = "Real-Time Cyber Threat Detection Framework"
    environment: Literal["development", "staging", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    base_dir: Path = PROJECT_ROOT


class CaptureSettings(BaseModel):
    """Packet capture and deterministic replay configuration."""

    mode: Literal["replay", "live"] = "replay"
    interface: str | None = None
    bpf_filter: str = "ip or ip6"
    promiscuous: bool = True
    snaplen: int = Field(default=65535, ge=64, le=262144)
    replay_file: Path | None = None
    replay_speed: float = Field(default=1.0, ge=0.0, le=1000.0)


class PipelineSettings(BaseModel):
    """Bounded queues and sliding-window aggregation parameters."""

    packet_queue_maxsize: int = Field(default=10000, ge=64, le=1_000_000)
    flow_queue_maxsize: int = Field(default=2048, ge=32, le=100_000)
    alert_queue_maxsize: int = Field(default=1024, ge=32, le=100_000)
    drop_policy: Literal["drop_oldest", "drop_newest"] = "drop_newest"
    use_multiprocessing_inference: bool = False
    inference_workers: int = Field(default=2, ge=1, le=32)
    flow_window_seconds: float = Field(default=5.0, gt=0.1, le=300.0)
    flow_emit_interval_seconds: float = Field(default=1.0, gt=0.05, le=60.0)
    flow_idle_timeout_seconds: float = Field(default=15.0, gt=0.5, le=3600.0)
    max_active_flows: int = Field(default=50000, ge=100, le=1_000_000)


class ModelSettings(BaseModel):
    """Hybrid detection engine model selection and score blending weights."""

    artifacts_dir: Path = Path("models/artifacts")
    active_classifier: Literal[
        "xgboost",
        "random_forest",
        "hist_gradient_boosting",
        "lstm",
        "ensemble",
    ] = "ensemble"
    enable_isolation_forest: bool = True
    enable_supervised: bool = True
    enable_rules: bool = True
    enable_lstm: bool = False
    anomaly_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    supervised_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    combined_alert_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    isolation_forest_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    supervised_weight: float = Field(default=0.50, ge=0.0, le=1.0)
    rule_weight: float = Field(default=0.20, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_weights(self) -> ModelSettings:
        total = self.isolation_forest_weight + self.supervised_weight + self.rule_weight
        if total <= 0.0:
            raise ValueError(
                "At least one detection weight (isolation_forest, supervised, rule) must be > 0."
            )
        return self

    @property
    def normalized_weights(self) -> tuple[float, float, float]:
        """Return weights normalized to sum to 1.0 (isolation_forest, supervised, rule)."""
        total = self.isolation_forest_weight + self.supervised_weight + self.rule_weight
        return (
            self.isolation_forest_weight / total,
            self.supervised_weight / total,
            self.rule_weight / total,
        )


class RuleThresholds(BaseModel):
    """Configurable heuristic thresholds for the rule-based layer."""

    port_scan_unique_ports: int = Field(default=15, ge=2, le=65535)
    syn_flood_syn_ack_ratio: float = Field(default=4.0, gt=0.5, le=1000.0)
    syn_flood_min_syn_packets: int = Field(default=40, ge=5, le=1_000_000)
    ddos_packets_per_sec: float = Field(default=500.0, gt=1.0, le=10_000_000.0)
    ddos_bytes_per_sec: float = Field(default=500_000.0, gt=100.0, le=10_000_000_000.0)
    ssh_brute_force_ports: tuple[int, ...] = (22,)
    ssh_brute_force_min_packets: int = Field(default=25, ge=3, le=100_000)
    ssh_brute_force_max_avg_packet_bytes: float = Field(default=250.0, gt=20.0, le=65535.0)


class XaiSettings(BaseModel):
    """On-demand SHAP and LIME explanation settings."""

    enabled: bool = True
    trigger_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    enable_shap: bool = True
    enable_lime: bool = True
    top_k_features: int = Field(default=5, ge=1, le=27)
    lime_num_samples: int = Field(default=250, ge=50, le=5000)
    shap_background_samples: int = Field(default=50, ge=10, le=1000)
    explanation_timeout_seconds: float = Field(default=2.0, gt=0.1, le=30.0)


class ResponseSettings(BaseModel):
    """Alert deduplication and cross-platform firewall policy settings."""

    dry_run: bool = True
    firewall_backend: Literal["auto", "simulation", "iptables", "nftables", "netsh"] = "auto"
    auto_block_enabled: bool = False
    auto_block_min_severity: Literal["low", "medium", "high", "critical"] = "high"
    auto_block_min_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    dedup_window_seconds: float = Field(default=60.0, ge=0.0, le=86400.0)
    block_ttl_seconds: int = Field(default=900, ge=0, le=2_592_000)
    protected_ips: list[str] = Field(default_factory=lambda: ["127.0.0.1", "::1", "0.0.0.0"])
    protected_cidrs: list[str] = Field(default_factory=lambda: ["127.0.0.0/8", "::1/128"])
    allow_private_ip_blocking: bool = True

    @field_validator("protected_ips")
    @classmethod
    def _validate_protected_ips(cls, values: list[str]) -> list[str]:
        return [str(ipaddress.ip_address(item.strip())) for item in values if item.strip()]

    @field_validator("protected_cidrs")
    @classmethod
    def _validate_protected_cidrs(cls, values: list[str]) -> list[str]:
        return [
            str(ipaddress.ip_network(item.strip(), strict=False))
            for item in values
            if item.strip()
        ]


class NotificationSettings(BaseModel):
    """Optional webhook and SMTP email alert dispatchers."""

    webhook_enabled: bool = False
    webhook_url: str | None = None
    webhook_timeout_seconds: float = Field(default=5.0, gt=0.5, le=60.0)
    email_enabled: bool = False
    smtp_host: str | None = None
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str | None = None
    smtp_password: str | None = None
    smtp_use_tls: bool = True
    email_from: str | None = None
    email_to: list[str] = Field(default_factory=list)
    notify_min_severity: Literal["low", "medium", "high", "critical"] = "high"


class StorageSettings(BaseModel):
    """SQLite storage configuration."""

    sqlite_path: Path = Path("storage/ctdf.sqlite3")
    wal_mode: bool = True
    retention_days: int = Field(default=30, ge=1, le=3650)
    traffic_stats_flush_interval_seconds: float = Field(default=2.0, gt=0.2, le=60.0)


class ApiSettings(BaseModel):
    """FastAPI and WebSocket dashboard settings."""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ]
    )
    ws_telemetry_interval_seconds: float = Field(default=1.0, gt=0.1, le=30.0)
    max_ws_clients: int = Field(default=50, ge=1, le=1000)


class Settings(BaseSettings):
    """Root typed application configuration loaded from environment and .env."""

    model_config = SettingsConfigDict(
        env_prefix="CTDF_",
        env_nested_delimiter="__",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app: AppSettings = Field(default_factory=AppSettings)
    capture: CaptureSettings = Field(default_factory=CaptureSettings)
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    rules: RuleThresholds = Field(default_factory=RuleThresholds)
    xai: XaiSettings = Field(default_factory=XaiSettings)
    response: ResponseSettings = Field(default_factory=ResponseSettings)
    notifications: NotificationSettings = Field(default_factory=NotificationSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    api: ApiSettings = Field(default_factory=ApiSettings)

    def resolve_path(self, path: Path) -> Path:
        """Resolve a path relative to app.base_dir when non-absolute."""
        return path if path.is_absolute() else (self.app.base_dir / path).resolve()

    @model_validator(mode="after")
    def _resolve_relative_paths(self) -> Settings:
        self.model.artifacts_dir = self.resolve_path(self.model.artifacts_dir)
        self.storage.sqlite_path = self.resolve_path(self.storage.sqlite_path)
        if self.capture.replay_file is not None:
            self.capture.replay_file = self.resolve_path(self.capture.replay_file)
        return self

    def effective_interface(self) -> str:
        """Return configured interface or runtime OS-detected default interface."""
        if self.capture.interface and self.capture.interface.strip():
            return self.capture.interface.strip()
        return detect_default_interface()

    def effective_capture_backend(self) -> CaptureBackend:
        """Return the capture backend for current capture mode and OS."""
        if self.capture.mode == "replay":
            return CaptureBackend.REPLAY
        if detect_os() == OperatingSystem.WINDOWS:
            return CaptureBackend.NPCAP
        return CaptureBackend.LIBPCAP

    def configured_host_firewall_backend(self) -> FirewallBackend:
        """Return the underlying host firewall backend independent of dry-run."""
        if self.response.firewall_backend == "auto":
            return detect_firewall_backend()
        return FirewallBackend(self.response.firewall_backend)

    def effective_firewall_backend(self) -> FirewallBackend:
        """Return the active policy backend (always SIMULATION when dry_run is True)."""
        if self.response.dry_run or self.response.firewall_backend == "simulation":
            return FirewallBackend.SIMULATION
        return self.configured_host_firewall_backend()

    def resolve_platform_info(self) -> PlatformInfo:
        """Compute runtime platform capabilities and active enforcement mode."""
        os_type = detect_os()
        return PlatformInfo(
            os=os_type,
            os_release=platform.release(),
            is_kali=is_kali_linux(),
            capture_backend=self.effective_capture_backend(),
            default_interface=self.effective_interface(),
            firewall_backend=self.effective_firewall_backend(),
            host_firewall_backend=self.configured_host_firewall_backend(),
            dry_run=self.response.dry_run,
            is_privileged=is_process_privileged(os_type),
        )

    def ensure_runtime_directories(self) -> None:
        """Create required artifact and storage parent directories if absent."""
        self.model.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.storage.sqlite_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime Settings instance."""
    return Settings()


def reload_settings() -> Settings:
    """Clear the cached Settings instance and reload from environment/.env."""
    get_settings.cache_clear()
    return get_settings()
