"""Cross-platform Scapy live packet sniffer (libpcap on Linux/Kali, Npcap on Windows)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import queue as sync_queue
import threading
from typing import Any, Literal

from scapy.config import conf
from scapy.interfaces import get_if_list
from scapy.packet import Packet
from scapy.sendrecv import AsyncSniffer

from config.settings import (
    OperatingSystem,
    Settings,
    detect_os,
    get_settings,
    is_process_privileged,
)
from ingestion.replay_loader import put_bounded_async, put_bounded_sync, scapy_packet_to_event
from schemas.telemetry import CaptureSource, PacketEvent

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SnifferStats:
    """Runtime statistics collected during live capture."""

    captured_packets: int = 0
    enqueued_packets: int = 0
    non_ip_skipped: int = 0
    dropped_packets: int = 0
    errors: int = 0


def list_capture_interfaces() -> list[dict[str, str]]:
    """Return available capture interfaces across Linux/macOS and Windows."""
    os_type = detect_os()
    if os_type == OperatingSystem.WINDOWS:
        try:
            from scapy.arch.windows import get_windows_if_list

            win_ifs = get_windows_if_list()
            return [
                {
                    "name": str(item.get("name", "")),
                    "description": str(item.get("description", "")),
                    "guid": str(item.get("guid", "")),
                }
                for item in win_ifs
                if item.get("name")
            ]
        except Exception as exc:
            logger.debug("Windows interface enumeration fallback: %s", exc)

    try:
        return [{"name": iface, "description": iface} for iface in sorted(get_if_list())]
    except Exception as exc:
        logger.warning("Failed to list network interfaces: %s", exc)
        return []


def resolve_capture_interface(preferred: str | None = None) -> str:
    """Resolve a live capture interface name compatible with Scapy on the host OS."""
    available = list_capture_interfaces()
    if preferred and preferred.strip():
        target = preferred.strip()
        for entry in available:
            if entry["name"].lower() == target.lower() or target.lower() in entry.get("description", "").lower():
                return entry["name"]
        return target

    for entry in available:
        if entry["name"] != "lo":
            return entry["name"]
    return available[0]["name"] if available else "eth0"


class LiveSniffer:
    """Non-blocking Scapy capture bridge pushing PacketEvent items into bounded queues."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        interface: str | None = None,
        bpf_filter: str | None = None,
        session_id: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.os_type = detect_os()
        self.interface = resolve_capture_interface(interface or self.settings.effective_interface())
        self.bpf_filter = bpf_filter if bpf_filter is not None else self.settings.capture.bpf_filter
        self.session_id = session_id

        self.stats = SnifferStats()
        self._sniffer: AsyncSniffer | None = None
        self._lock = threading.Lock()
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def _configure_pcap_backend(self) -> None:
        # Prefer libpcap on Linux/Kali and Npcap on Windows when available.
        conf.use_pcap = True
        if self.os_type == OperatingSystem.WINDOWS:
            try:
                from scapy.arch.windows import load_npcap

                load_npcap()
            except Exception as exc:
                logger.debug("Npcap check note: %s", exc)

    def start_async(
        self,
        packet_queue: asyncio.Queue[PacketEvent | None],
        loop: asyncio.AbstractEventLoop,
        *,
        drop_policy: Literal["drop_oldest", "drop_newest"] | None = None,
    ) -> None:
        """Start live capture in Scapy's background thread and forward to an asyncio.Queue."""
        policy = drop_policy or self.settings.pipeline.drop_policy

        def _dispatch(event: PacketEvent) -> None:
            def _enqueue() -> None:
                if put_bounded_async(packet_queue, event, drop_policy=policy):
                    self.stats.enqueued_packets += 1
                else:
                    self.stats.dropped_packets += 1

            loop.call_soon_threadsafe(_enqueue)

        self._start_internal(_dispatch)

    def start_sync(
        self,
        packet_queue: sync_queue.Queue[PacketEvent | None],
        *,
        drop_policy: Literal["drop_oldest", "drop_newest"] | None = None,
    ) -> None:
        """Start live capture pushing into a thread-safe queue.Queue."""
        policy = drop_policy or self.settings.pipeline.drop_policy

        def _dispatch(event: PacketEvent) -> None:
            if put_bounded_sync(packet_queue, event, drop_policy=policy):
                self.stats.enqueued_packets += 1
            else:
                self.stats.dropped_packets += 1

        self._start_internal(_dispatch)

    def _start_internal(self, dispatch_fn: Any) -> None:
        with self._lock:
            if self._running:
                return

            self._configure_pcap_backend()

            def _on_packet(pkt: Packet) -> None:
                self.stats.captured_packets += 1
                try:
                    event = scapy_packet_to_event(
                        pkt,
                        source=CaptureSource.LIVE_SCAPY,
                        interface=self.interface,
                        session_id=self.session_id,
                    )
                except Exception as exc:
                    self.stats.errors += 1
                    logger.debug("Packet parse error on %s: %s", self.interface, exc)
                    return

                if event is None:
                    self.stats.non_ip_skipped += 1
                    return
                dispatch_fn(event)

            try:
                self._sniffer = AsyncSniffer(
                    iface=self.interface,
                    filter=self.bpf_filter or None,
                    prn=_on_packet,
                    store=False,
                    promisc=self.settings.capture.promiscuous,
                )
                self._sniffer.start()
                self._running = True
            except PermissionError as exc:
                hint = (
                    "Run as Administrator with Npcap installed."
                    if self.os_type == OperatingSystem.WINDOWS
                    else "Run with sudo or grant CAP_NET_RAW/CAP_NET_ADMIN, or use Replay Mode."
                )
                raise PermissionError(
                    f"Insufficient permissions to sniff on interface {self.interface!r}. {hint}"
                ) from exc
            except OSError as exc:
                if not is_process_privileged(self.os_type):
                    raise PermissionError(
                        f"Live capture failed on {self.interface!r} ({exc}). Use Replay Mode or run elevated."
                    ) from exc
                raise

    def stop(self) -> SnifferStats:
        """Stop live packet capture safely and return capture statistics."""
        with self._lock:
            if self._sniffer is not None and self._running:
                try:
                    self._sniffer.stop()
                except Exception as exc:
                    logger.debug("Error stopping AsyncSniffer: %s", exc)
                finally:
                    self._sniffer = None
                    self._running = False
        return self.stats
