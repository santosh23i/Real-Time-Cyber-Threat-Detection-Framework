"""Deterministic CSV and offline PCAP packet replay loader (no root/admin required)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Iterator
import csv
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
from pathlib import Path
import queue as sync_queue
from typing import Any, Literal

from scapy.layers.inet import ICMP, IP, TCP, UDP
from scapy.layers.inet6 import IPv6
from scapy.packet import Packet
from scapy.utils import PcapReader

from schemas.telemetry import CaptureSource, PacketEvent, TransportProtocol

logger = logging.getLogger(__name__)

# Fixed anchor used when CSV inputs contain relative timestamps (e.g., 0.0, 0.05).
_RELATIVE_EPOCH_ANCHOR = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
# Threshold separating relative offset seconds (< ~year 2001) from Unix epochs.
_UNIX_EPOCH_THRESHOLD = 1_000_000_000.0

_FLAG_LETTER_MAP: dict[str, int] = {
    "F": 0x01,
    "FIN": 0x01,
    "S": 0x02,
    "SYN": 0x02,
    "R": 0x04,
    "RST": 0x04,
    "P": 0x08,
    "PSH": 0x08,
    "A": 0x10,
    "ACK": 0x10,
    "U": 0x20,
    "URG": 0x20,
}

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "ts", "time", "frame_time", "datetime"),
    "src_ip": ("src_ip", "src", "source_ip", "ip_src", "source"),
    "dst_ip": ("dst_ip", "dst", "dest_ip", "destination_ip", "ip_dst", "destination"),
    "src_port": ("src_port", "sport", "source_port"),
    "dst_port": ("dst_port", "dport", "dest_port", "destination_port"),
    "protocol": ("protocol", "proto", "ip_proto", "l4_proto"),
    "packet_size": ("packet_size", "length", "len", "frame_len", "bytes", "size"),
    "payload_size": ("payload_size", "payload_len", "payload_bytes"),
    "tcp_flags": ("tcp_flags", "flags"),
    "syn_flag": ("syn_flag", "syn"),
    "ack_flag": ("ack_flag", "ack"),
    "fin_flag": ("fin_flag", "fin"),
    "rst_flag": ("rst_flag", "rst"),
    "psh_flag": ("psh_flag", "psh"),
    "ttl": ("ttl", "hop_limit"),
    "label": ("label", "attack", "attack_cat", "category"),
}


@dataclass(slots=True)
class ReplayStats:
    """Counters summarizing a deterministic replay run."""

    total_records: int = 0
    emitted_packets: int = 0
    skipped_records: int = 0
    dropped_packets: int = 0
    elapsed_seconds: float = 0.0


def put_bounded_async(
    target_queue: asyncio.Queue[Any],
    item: Any,
    drop_policy: Literal["drop_oldest", "drop_newest"] = "drop_newest",
) -> bool:
    """Push an item into a bounded asyncio.Queue without blocking.

    Returns True when the item is placed into the queue, or False if dropped.
    """
    if not target_queue.full():
        target_queue.put_nowait(item)
        return True

    if drop_policy == "drop_oldest":
        try:
            target_queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
        try:
            target_queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            return False

    return False


def put_bounded_sync(
    target_queue: sync_queue.Queue[Any],
    item: Any,
    drop_policy: Literal["drop_oldest", "drop_newest"] = "drop_newest",
) -> bool:
    """Push an item into a bounded thread-safe queue.Queue without blocking."""
    try:
        target_queue.put_nowait(item)
        return True
    except sync_queue.Full:
        if drop_policy != "drop_oldest":
            return False
        try:
            target_queue.get_nowait()
        except sync_queue.Empty:
            pass
        try:
            target_queue.put_nowait(item)
            return True
        except sync_queue.Full:
            return False


def _parse_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    text = str(raw).strip().lower()
    return text in {"1", "true", "yes", "y", "t"}


def _parse_int(raw: Any, default: int = 0) -> int:
    if raw is None or str(raw).strip() == "":
        return default
    return int(float(str(raw).strip()))


def _parse_tcp_flags(raw: Any) -> int:
    """Parse integer, hex string ('0x12'), or symbolic TCP flags ('SA', 'SYN,ACK')."""
    if raw is None:
        return 0
    text = str(raw).strip()
    if not text:
        return 0
    if text.lower().startswith("0x"):
        return int(text, 16)
    if text.isdigit():
        return int(text)

    mask = 0
    upper = text.upper()
    if "," in upper or " " in upper or "|" in upper:
        tokens = [tok.strip() for tok in upper.replace("|", ",").replace(" ", ",").split(",")]
        for tok in tokens:
            if tok in _FLAG_LETTER_MAP:
                mask |= _FLAG_LETTER_MAP[tok]
            else:
                for ch in tok:
                    mask |= _FLAG_LETTER_MAP.get(ch, 0)
        return mask

    if upper in _FLAG_LETTER_MAP:
        return _FLAG_LETTER_MAP[upper]

    for ch in upper:
        mask |= _FLAG_LETTER_MAP.get(ch, 0)
    return mask


def _parse_csv_timestamp(raw: Any, row_index: int) -> datetime:
    """Convert numeric epoch, relative offset, or ISO string to UTC datetime."""
    if raw is None or str(raw).strip() == "":
        return _RELATIVE_EPOCH_ANCHOR + timedelta(milliseconds=row_index * 10)

    text = str(raw).strip()
    try:
        numeric = float(text)
    except ValueError:
        normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
        dt = datetime.fromisoformat(normalized)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)

    if numeric < _UNIX_EPOCH_THRESHOLD:
        return _RELATIVE_EPOCH_ANCHOR + timedelta(seconds=numeric)
    return datetime.fromtimestamp(numeric, tz=UTC)


def _lookup_field(row: dict[str, str], canonical: str) -> str | None:
    for alias in _COLUMN_ALIASES[canonical]:
        if alias in row and row[alias] != "":
            return row[alias]
    return None


def scapy_packet_to_event(
    pkt: Packet,
    *,
    source: CaptureSource = CaptureSource.REPLAY_PCAP,
    interface: str | None = None,
    session_id: str | None = None,
) -> PacketEvent | None:
    """Convert a Scapy Packet into a normalized PacketEvent, or None for non-IP frames."""
    if pkt.haslayer(IP):
        ip_layer = pkt[IP]
        src_ip = str(ip_layer.src)
        dst_ip = str(ip_layer.dst)
        ttl = int(ip_layer.ttl)
    elif pkt.haslayer(IPv6):
        ip6_layer = pkt[IPv6]
        src_ip = str(ip6_layer.src)
        dst_ip = str(ip6_layer.dst)
        ttl = int(ip6_layer.hlim)
    else:
        return None

    src_port = 0
    dst_port = 0
    tcp_flags = 0
    payload_size = 0
    protocol = TransportProtocol.OTHER

    if pkt.haslayer(TCP):
        tcp = pkt[TCP]
        protocol = TransportProtocol.TCP
        src_port = int(tcp.sport)
        dst_port = int(tcp.dport)
        tcp_flags = int(tcp.flags)
        payload_size = len(tcp.payload) if tcp.payload else 0
    elif pkt.haslayer(UDP):
        udp = pkt[UDP]
        protocol = TransportProtocol.UDP
        src_port = int(udp.sport)
        dst_port = int(udp.dport)
        payload_size = len(udp.payload) if udp.payload else 0
    elif pkt.haslayer(ICMP):
        icmp = pkt[ICMP]
        protocol = TransportProtocol.ICMP
        payload_size = len(icmp.payload) if icmp.payload else 0
    else:
        # Handle ICMPv6 (protocol 58) without importing all IPv6 extensions eagerly
        next_hdr = getattr(pkt[IPv6], "nh", None) if pkt.haslayer(IPv6) else None
        if next_hdr == 58:
            protocol = TransportProtocol.ICMP

    pkt_time = float(getattr(pkt, "time", 0.0) or 0.0)
    ts = (
        datetime.fromtimestamp(pkt_time, tz=UTC)
        if pkt_time > 0.0
        else datetime.now(tz=UTC)
    )

    return PacketEvent(
        timestamp=ts,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        protocol=protocol,
        packet_size=len(pkt),
        payload_size=payload_size,
        tcp_flags=tcp_flags,
        ttl=ttl,
        interface=interface,
        source=source,
        session_id=session_id,
    )


def write_packets_csv(packets: Iterable[PacketEvent], output_path: Path) -> Path:
    """Persist PacketEvent records to deterministic CSV format for replay or fixtures."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "src_ip",
        "dst_ip",
        "src_port",
        "dst_port",
        "protocol",
        "packet_size",
        "payload_size",
        "tcp_flags",
        "syn_flag",
        "ack_flag",
        "fin_flag",
        "rst_flag",
        "psh_flag",
        "ttl",
        "label",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for pkt in packets:
            writer.writerow(
                {
                    "timestamp": pkt.timestamp.isoformat(),
                    "src_ip": pkt.src_ip,
                    "dst_ip": pkt.dst_ip,
                    "src_port": pkt.src_port,
                    "dst_port": pkt.dst_port,
                    "protocol": pkt.protocol.value,
                    "packet_size": pkt.packet_size,
                    "payload_size": pkt.payload_size,
                    "tcp_flags": pkt.tcp_flags,
                    "syn_flag": int(pkt.syn_flag),
                    "ack_flag": int(pkt.ack_flag),
                    "fin_flag": int(pkt.fin_flag),
                    "rst_flag": int(pkt.rst_flag),
                    "psh_flag": int(pkt.psh_flag),
                    "ttl": "" if pkt.ttl is None else pkt.ttl,
                    "label": "" if pkt.label is None else pkt.label,
                }
            )
    return output_path


class ReplayLoader:
    """Loads packet telemetry deterministically from CSV or PCAP/PCAPNG files."""

    def __init__(self, *, strict: bool = False) -> None:
        self.strict = strict

    def load_csv(
        self,
        path: Path,
        *,
        session_id: str | None = None,
        sort_by_timestamp: bool = True,
    ) -> list[PacketEvent]:
        """Load and validate PacketEvent rows deterministically from a CSV file."""
        if not path.exists():
            raise FileNotFoundError(f"Replay CSV file not found: {path}")

        events: list[tuple[datetime, int, PacketEvent]] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                return []

            for idx, raw_row in enumerate(reader):
                normalized_row = {
                    k.strip().lower(): (v.strip() if v is not None else "")
                    for k, v in raw_row.items()
                    if k is not None
                }
                try:
                    event = self._row_to_packet(normalized_row, idx, session_id=session_id)
                except Exception as exc:
                    if self.strict:
                        raise ValueError(f"Invalid CSV row {idx + 1} in {path}: {exc}") from exc
                    logger.debug("Skipping malformed CSV row %d in %s: %s", idx + 1, path, exc)
                    continue
                events.append((event.timestamp, idx, event))

        if sort_by_timestamp:
            events.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in events]

    def iter_pcap(
        self,
        path: Path,
        *,
        session_id: str | None = None,
    ) -> Iterator[PacketEvent]:
        """Stream IP/IPv6 packets from an offline PCAP/PCAPNG file without root privileges."""
        if not path.exists():
            raise FileNotFoundError(f"Replay PCAP file not found: {path}")

        with PcapReader(str(path)) as reader:
            for idx, pkt in enumerate(reader):
                try:
                    event = scapy_packet_to_event(
                        pkt,
                        source=CaptureSource.REPLAY_PCAP,
                        session_id=session_id,
                    )
                except Exception as exc:
                    if self.strict:
                        raise ValueError(f"Invalid PCAP packet {idx} in {path}: {exc}") from exc
                    logger.debug("Skipping unreadable PCAP packet %d in %s: %s", idx, path, exc)
                    continue
                if event is not None:
                    yield event

    def load(
        self,
        path: Path,
        *,
        session_id: str | None = None,
        sort_by_timestamp: bool = True,
    ) -> list[PacketEvent]:
        """Load all packets deterministically from CSV or PCAP/PCAPNG."""
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return self.load_csv(
                path,
                session_id=session_id,
                sort_by_timestamp=sort_by_timestamp,
            )
        if suffix in {".pcap", ".pcapng", ".cap"}:
            packets = list(self.iter_pcap(path, session_id=session_id))
            if sort_by_timestamp:
                packets.sort(key=lambda pkt: pkt.timestamp)
            return packets
        raise ValueError(f"Unsupported replay file extension {suffix!r} for {path}")

    async def stream_to_queue(
        self,
        path: Path,
        packet_queue: asyncio.Queue[PacketEvent | None],
        *,
        speed: float = 0.0,
        drop_policy: Literal["drop_oldest", "drop_newest"] = "drop_newest",
        session_id: str | None = None,
        stop_event: asyncio.Event | None = None,
        send_sentinel: bool = True,
        max_pacing_delay_seconds: float = 1.0,
    ) -> ReplayStats:
        """Stream packets asynchronously into a bounded queue with optional timing replay."""
        started = asyncio.get_running_loop().time()
        stats = ReplayStats()
        packets = self.load(path, session_id=session_id, sort_by_timestamp=True)
        stats.total_records = len(packets)

        prev_ts: datetime | None = None
        for idx, pkt in enumerate(packets):
            if stop_event is not None and stop_event.is_set():
                break

            if speed > 0.0 and prev_ts is not None:
                delta = (pkt.timestamp - prev_ts).total_seconds()
                if delta > 0.0:
                    delay = min(delta / speed, max_pacing_delay_seconds)
                    await asyncio.sleep(delay)
            elif idx % 256 == 0:
                await asyncio.sleep(0)

            prev_ts = pkt.timestamp
            if put_bounded_async(packet_queue, pkt, drop_policy=drop_policy):
                stats.emitted_packets += 1
            else:
                stats.dropped_packets += 1

        if send_sentinel:
            await packet_queue.put(None)

        stats.elapsed_seconds = asyncio.get_running_loop().time() - started
        return stats

    @staticmethod
    def _row_to_packet(
        row: dict[str, str],
        row_index: int,
        *,
        session_id: str | None = None,
    ) -> PacketEvent:
        src_ip = _lookup_field(row, "src_ip")
        dst_ip = _lookup_field(row, "dst_ip")
        if not src_ip or not dst_ip:
            raise ValueError("Row must contain src_ip and dst_ip.")

        ts_raw = _lookup_field(row, "timestamp")
        timestamp = _parse_csv_timestamp(ts_raw, row_index)

        packet_size = _parse_int(_lookup_field(row, "packet_size"), default=64)
        payload_size = _parse_int(_lookup_field(row, "payload_size"), default=0)
        ttl_raw = _lookup_field(row, "ttl")
        ttl = _parse_int(ttl_raw) if ttl_raw is not None else None

        tcp_flags = _parse_tcp_flags(_lookup_field(row, "tcp_flags"))
        return PacketEvent(
            timestamp=timestamp,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=_parse_int(_lookup_field(row, "src_port"), default=0),
            dst_port=_parse_int(_lookup_field(row, "dst_port"), default=0),
            protocol=_lookup_field(row, "protocol") or TransportProtocol.TCP,
            packet_size=max(0, packet_size),
            payload_size=max(0, payload_size),
            tcp_flags=tcp_flags,
            syn_flag=_parse_bool(_lookup_field(row, "syn_flag")),
            ack_flag=_parse_bool(_lookup_field(row, "ack_flag")),
            fin_flag=_parse_bool(_lookup_field(row, "fin_flag")),
            rst_flag=_parse_bool(_lookup_field(row, "rst_flag")),
            psh_flag=_parse_bool(_lookup_field(row, "psh_flag")),
            ttl=ttl,
            source=CaptureSource.REPLAY_CSV,
            session_id=session_id,
            label=_lookup_field(row, "label"),
        )
