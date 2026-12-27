"""Cross-platform firewall policy engine with safe dry-run simulation default."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import ipaddress
import logging
import subprocess

from config.settings import (
    FirewallBackend,
    OperatingSystem,
    Settings,
    detect_os,
    discover_local_ips,
    get_settings,
    is_process_privileged,
)
from schemas.telemetry import BlockedIpRecord, PolicyActionType, PolicyDecision

logger = logging.getLogger(__name__)


def _sanitize_rule_suffix(ip_str: str) -> str:
    return ip_str.replace(":", "_").replace(".", "_")


def build_block_command(ip: str, backend: FirewallBackend) -> list[str]:
    """Build the OS-appropriate firewall command for blocking an IP address."""
    ip_obj = ipaddress.ip_address(ip)
    canonical_ip = str(ip_obj)

    if backend == FirewallBackend.NFTABLES:
        family_match = "ip6" if ip_obj.version == 6 else "ip"
        return ["nft", "add", "rule", "inet", "ctdf", "input", family_match, "saddr", canonical_ip, "drop"]

    if backend == FirewallBackend.IPTABLES:
        binary = "ip6tables" if ip_obj.version == 6 else "iptables"
        return [binary, "-I", "INPUT", "1", "-s", canonical_ip, "-j", "DROP"]

    if backend == FirewallBackend.NETSH:
        rule_name = f"CTDF_Block_{_sanitize_rule_suffix(canonical_ip)}"
        return [
            "netsh",
            "advfirewall",
            "firewall",
            "add",
            "rule",
            f"name={rule_name}",
            "dir=in",
            "action=block",
            f"remoteip={canonical_ip}",
            "enable=yes",
        ]

    return ["simulate", "block", canonical_ip]


def build_unblock_command(ip: str, backend: FirewallBackend) -> list[str]:
    """Build the OS-appropriate firewall command for removing an IP block."""
    ip_obj = ipaddress.ip_address(ip)
    canonical_ip = str(ip_obj)

    if backend == FirewallBackend.NFTABLES:
        return ["nft", "flush", "chain", "inet", "ctdf", "input"]

    if backend == FirewallBackend.IPTABLES:
        binary = "ip6tables" if ip_obj.version == 6 else "iptables"
        return [binary, "-D", "INPUT", "-s", canonical_ip, "-j", "DROP"]

    if backend == FirewallBackend.NETSH:
        rule_name = f"CTDF_Block_{_sanitize_rule_suffix(canonical_ip)}"
        return [
            "netsh",
            "advfirewall",
            "firewall",
            "delete",
            "rule",
            f"name={rule_name}",
            f"remoteip={canonical_ip}",
        ]

    return ["simulate", "unblock", canonical_ip]


class PolicyEngine:
    """Applies or safely simulates IP containment actions with host anti-lockout guards."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._active_blocks: dict[str, BlockedIpRecord] = {}
        self._protected_ips: set[str] = set(self.settings.response.protected_ips) | discover_local_ips()
        self._protected_networks = [
            ipaddress.ip_network(cidr, strict=False)
            for cidr in self.settings.response.protected_cidrs
        ]

    def is_ip_protected(self, ip: str) -> tuple[bool, str | None]:
        """Return (True, reason) if blocking this IP is disallowed to protect host access."""
        ip_obj = ipaddress.ip_address(ip.strip())
        canonical = str(ip_obj)

        if canonical in self._protected_ips:
            return True, f"IP {canonical} is in protected host/loopback allowlist."
        if ip_obj.is_loopback or ip_obj.is_unspecified or ip_obj.is_multicast:
            return True, f"IP {canonical} is a non-routable/loopback address."
        for net in self._protected_networks:
            if ip_obj in net:
                return True, f"IP {canonical} falls inside protected CIDR {net}."
        if not self.settings.response.allow_private_ip_blocking and ip_obj.is_private:
            return True, f"Private IP blocking is disabled ({canonical})."
        return False, None

    def list_active_blocks(self) -> list[BlockedIpRecord]:
        """Return currently active block records."""
        return [rec for rec in self._active_blocks.values() if rec.active]

    def seed_active_blocks(self, records: list[BlockedIpRecord]) -> None:
        """Restore active block state from persistent storage on startup."""
        self._active_blocks = {rec.ip: rec for rec in records if rec.active}

    def block_ip(
        self,
        ip: str,
        *,
        reason: str,
        alert_id: str | None = None,
        ttl_seconds: int | None = None,
        force_dry_run: bool | None = None,
    ) -> PolicyDecision:
        """Block or simulate-block a source IP with anti-lockout and privilege checks."""
        canonical_ip = str(ipaddress.ip_address(ip.strip()))
        dry_run = self.settings.response.dry_run if force_dry_run is None else force_dry_run
        effective_backend = (
            FirewallBackend.SIMULATION
            if dry_run
            else self.settings.effective_firewall_backend()
        )
        host_backend = self.settings.configured_host_firewall_backend()

        protected, guard_reason = self.is_ip_protected(canonical_ip)
        if protected:
            return PolicyDecision(
                action=PolicyActionType.ALLOW,
                target_ip=canonical_ip,
                reason=reason,
                dry_run=dry_run,
                backend=effective_backend.value,
                command=[],
                executed=False,
                message=guard_reason or "Target IP is protected.",
            )

        effective_ttl = (
            self.settings.response.block_ttl_seconds if ttl_seconds is None else ttl_seconds
        )
        now = datetime.now(UTC)
        expires_at = now + timedelta(seconds=effective_ttl) if effective_ttl > 0 else None

        preview_backend = host_backend if host_backend != FirewallBackend.SIMULATION else effective_backend
        cmd = build_block_command(canonical_ip, preview_backend)

        if dry_run or effective_backend == FirewallBackend.SIMULATION:
            record = BlockedIpRecord(
                ip=canonical_ip,
                reason=reason,
                blocked_at=now,
                expires_at=expires_at,
                dry_run=True,
                backend=FirewallBackend.SIMULATION.value,
                active=True,
                alert_id=alert_id,
            )
            self._active_blocks[canonical_ip] = record
            return PolicyDecision(
                action=PolicyActionType.SIMULATED_BLOCK,
                target_ip=canonical_ip,
                reason=reason,
                dry_run=True,
                backend=FirewallBackend.SIMULATION.value,
                command=cmd,
                executed=False,
                expires_at=expires_at,
                message=f"[DRY-RUN] Simulated firewall block for {canonical_ip} (command: {' '.join(cmd)}).",
            )

        if not is_process_privileged(detect_os()):
            return PolicyDecision(
                action=PolicyActionType.LOG_ONLY,
                target_ip=canonical_ip,
                reason=reason,
                dry_run=False,
                backend=effective_backend.value,
                command=cmd,
                executed=False,
                message="Insufficient privileges to modify host firewall; run as root/Administrator or enable dry_run.",
            )

        try:
            if effective_backend == FirewallBackend.NFTABLES:
                self._ensure_nftables_chain()
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=5.0)
        except Exception as exc:
            logger.error("Failed to execute firewall block for %s: %s", canonical_ip, exc)
            return PolicyDecision(
                action=PolicyActionType.LOG_ONLY,
                target_ip=canonical_ip,
                reason=reason,
                dry_run=False,
                backend=effective_backend.value,
                command=cmd,
                executed=False,
                message=f"Firewall execution failed: {exc}",
            )

        record = BlockedIpRecord(
            ip=canonical_ip,
            reason=reason,
            blocked_at=now,
            expires_at=expires_at,
            dry_run=False,
            backend=effective_backend.value,
            active=True,
            alert_id=alert_id,
        )
        self._active_blocks[canonical_ip] = record
        return PolicyDecision(
            action=PolicyActionType.BLOCK,
            target_ip=canonical_ip,
            reason=reason,
            dry_run=False,
            backend=effective_backend.value,
            command=cmd,
            executed=True,
            expires_at=expires_at,
            message=f"Blocked {canonical_ip} using {effective_backend.value}.",
        )

    def unblock_ip(
        self,
        ip: str,
        *,
        reason: str = "Manual or TTL unblock",
        force_dry_run: bool | None = None,
    ) -> PolicyDecision:
        """Remove an active simulated or host firewall IP block."""
        canonical_ip = str(ipaddress.ip_address(ip.strip()))
        existing = self._active_blocks.get(canonical_ip)

        if existing is not None and existing.dry_run:
            dry_run = True
        elif force_dry_run is not None:
            dry_run = force_dry_run
        else:
            dry_run = self.settings.response.dry_run

        effective_backend = (
            FirewallBackend.SIMULATION
            if dry_run
            else self.settings.effective_firewall_backend()
        )
        host_backend = self.settings.configured_host_firewall_backend()
        cmd = build_unblock_command(
            canonical_ip,
            host_backend if host_backend != FirewallBackend.SIMULATION else effective_backend,
        )

        if dry_run or effective_backend == FirewallBackend.SIMULATION:
            self._active_blocks.pop(canonical_ip, None)
            return PolicyDecision(
                action=PolicyActionType.UNBLOCK,
                target_ip=canonical_ip,
                reason=reason,
                dry_run=True,
                backend=FirewallBackend.SIMULATION.value,
                command=cmd,
                executed=False,
                message=f"[DRY-RUN] Removed simulated block for {canonical_ip}.",
            )

        if not is_process_privileged(detect_os()):
            return PolicyDecision(
                action=PolicyActionType.LOG_ONLY,
                target_ip=canonical_ip,
                reason=reason,
                dry_run=False,
                backend=effective_backend.value,
                command=cmd,
                executed=False,
                message="Insufficient privileges to remove host firewall block.",
            )

        try:
            if effective_backend == FirewallBackend.NFTABLES:
                self._remove_nftables_ip_rules(canonical_ip)
            else:
                subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=5.0)
        except Exception as exc:
            logger.error("Failed to unblock %s: %s", canonical_ip, exc)
            return PolicyDecision(
                action=PolicyActionType.LOG_ONLY,
                target_ip=canonical_ip,
                reason=reason,
                dry_run=False,
                backend=effective_backend.value,
                command=cmd,
                executed=False,
                message=f"Firewall unblock failed: {exc}",
            )

        self._active_blocks.pop(canonical_ip, None)
        return PolicyDecision(
            action=PolicyActionType.UNBLOCK,
            target_ip=canonical_ip,
            reason=reason,
            dry_run=False,
            backend=effective_backend.value,
            command=cmd,
            executed=True,
            message=f"Unblocked {canonical_ip} using {effective_backend.value}.",
        )

    def expire_stale_blocks(self, *, now: datetime | None = None) -> list[PolicyDecision]:
        """Unblock any active entries whose TTL expires_at has passed."""
        current = now or datetime.now(UTC)
        expired_ips = [
            ip
            for ip, rec in self._active_blocks.items()
            if rec.active and rec.expires_at is not None and rec.expires_at <= current
        ]
        return [self.unblock_ip(ip, reason="Block TTL expired") for ip in expired_ips]

    @staticmethod
    def _ensure_nftables_chain() -> None:
        subprocess.run(["nft", "add", "table", "inet", "ctdf"], check=True, capture_output=True, timeout=5.0)
        subprocess.run(
            [
                "nft",
                "add",
                "chain",
                "inet",
                "ctdf",
                "input",
                "{ type filter hook input priority -10 ; policy accept ; }",
            ],
            check=True,
            capture_output=True,
            timeout=5.0,
        )

    @staticmethod
    def _remove_nftables_ip_rules(canonical_ip: str) -> None:
        listed = subprocess.run(
            ["nft", "-a", "list", "chain", "inet", "ctdf", "input"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        for line in listed.stdout.splitlines():
            if canonical_ip in line and "# handle " in line:
                handle = line.split("# handle ")[-1].strip()
                if handle.isdigit():
                    subprocess.run(
                        ["nft", "delete", "rule", "inet", "ctdf", "input", "handle", handle],
                        check=True,
                        capture_output=True,
                        timeout=5.0,
                    )

    @staticmethod
    def current_os_summary() -> dict[str, str | bool]:
        """Return runtime OS and firewall readiness diagnostics."""
        os_type = detect_os()
        return {
            "os": os_type.value,
            "is_windows": os_type == OperatingSystem.WINDOWS,
            "is_privileged": is_process_privileged(os_type),
        }
