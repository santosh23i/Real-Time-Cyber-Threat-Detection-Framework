"""Sliding-window behavioral flow aggregation from PacketEvent streams."""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
import math

from schemas.telemetry import FlowFeatures, PacketEvent, TransportProtocol

FlowKey = tuple[str, str, TransportProtocol]


@dataclass(slots=True)
class _PacketSample:
    """Compact per-packet sample held inside a sliding flow window."""

    timestamp: float
    packet_size: int
    src_port: int
    dst_port: int
    dst_ip: str
    syn: bool
    ack: bool
    fin: bool
    rst: bool
    psh: bool
    label: str | None


@dataclass(slots=True)
class _FlowWindowState:
    """Mutable sliding-window accumulator for a (src_ip, dst_ip, protocol) flow."""

    key: FlowKey
    session_id: str | None
    samples: deque[_PacketSample] = field(default_factory=deque)
    last_seen: float = 0.0
    last_emitted_at: float | None = None
    packets_since_emit: int = 0


def _compute_stats(values: Sequence[float]) -> tuple[float, float, float, float]:
    """Return (mean, population_std, min, max) for a non-empty sequence."""
    count = len(values)
    if count == 0:
        return 0.0, 0.0, 0.0, 0.0
    total = sum(values)
    mean = total / count
    min_v = min(values)
    max_v = max(values)
    if count == 1:
        return mean, 0.0, min_v, max_v
    variance = sum((v - mean) ** 2 for v in values) / count
    return mean, math.sqrt(max(0.0, variance)), min_v, max_v


def _shannon_entropy(counts: Iterable[int], total: int) -> float:
    """Compute base-2 Shannon entropy for discrete category counts."""
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts:
        if count > 0:
            prob = count / total
            entropy -= prob * math.log2(prob)
    return max(0.0, entropy)


def _resolve_window_label(samples: Iterable[_PacketSample]) -> str | None:
    """Determine dominant ground-truth label if packets carry labels."""
    labels = [s.label for s in samples if s.label]
    if not labels:
        return None
    non_benign = [lbl for lbl in labels if lbl.strip().lower() not in {"benign", "normal", "0"}]
    candidates = non_benign or labels
    return Counter(candidates).most_common(1)[0][0]


class FlowAggregator:
    """Maintains bounded sliding-window flow state and extracts FlowFeatures."""

    def __init__(
        self,
        *,
        window_seconds: float = 5.0,
        emit_interval_seconds: float = 1.0,
        idle_timeout_seconds: float = 15.0,
        max_active_flows: int = 50000,
        emit_packet_threshold: int = 50,
        ssh_ports: tuple[int, ...] = (22,),
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0.")
        if emit_interval_seconds <= 0:
            raise ValueError("emit_interval_seconds must be > 0.")
        if idle_timeout_seconds <= 0:
            raise ValueError("idle_timeout_seconds must be > 0.")
        if max_active_flows < 1:
            raise ValueError("max_active_flows must be >= 1.")

        self.window_seconds = window_seconds
        self.emit_interval_seconds = emit_interval_seconds
        self.idle_timeout_seconds = idle_timeout_seconds
        self.max_active_flows = max_active_flows
        self.emit_packet_threshold = max(1, emit_packet_threshold)
        self.ssh_ports = set(ssh_ports)

        self._flows: OrderedDict[FlowKey, _FlowWindowState] = OrderedDict()
        self._src_targets: dict[str, deque[tuple[float, str]]] = {}
        self.total_packets: int = 0
        self.total_bytes: int = 0
        self.evicted_flows: int = 0
        self.late_packets_ignored: int = 0
        self.latest_packet_time: float = 0.0

    def active_flow_count(self) -> int:
        """Return number of active flow states currently tracked."""
        return len(self._flows)

    def ingest_packet(self, packet: PacketEvent) -> FlowFeatures | None:
        """Update sliding-window state with one packet and emit FlowFeatures when due."""
        pkt_ts = packet.timestamp.timestamp()
        self.total_packets += 1
        self.total_bytes += packet.packet_size
        if pkt_ts > self.latest_packet_time:
            self.latest_packet_time = pkt_ts

        key: FlowKey = (packet.src_ip, packet.dst_ip, packet.protocol)
        state = self._flows.get(key)
        if state is None:
            if len(self._flows) >= self.max_active_flows:
                self._flows.popitem(last=False)
                self.evicted_flows += 1
            state = _FlowWindowState(key=key, session_id=packet.session_id)
            self._flows[key] = state
        else:
            self._flows.move_to_end(key)
            if packet.session_id and state.session_id is None:
                state.session_id = packet.session_id

        # Guard against severely out-of-order packets older than the active window.
        if state.last_seen > 0.0 and pkt_ts < (state.last_seen - self.window_seconds):
            self.late_packets_ignored += 1
            return None

        sample = _PacketSample(
            timestamp=pkt_ts,
            packet_size=packet.packet_size,
            src_port=packet.src_port,
            dst_port=packet.dst_port,
            dst_ip=packet.dst_ip,
            syn=packet.syn_flag,
            ack=packet.ack_flag,
            fin=packet.fin_flag,
            rst=packet.rst_flag,
            psh=packet.psh_flag,
            label=packet.label,
        )

        # Keep samples sorted chronologically when minor out-of-order jitter occurs.
        if not state.samples or pkt_ts >= state.samples[-1].timestamp:
            state.samples.append(sample)
        else:
            inserted = False
            temp = list(state.samples)
            for idx in range(len(temp) - 1, -1, -1):
                if temp[idx].timestamp <= pkt_ts:
                    temp.insert(idx + 1, sample)
                    inserted = True
                    break
            if not inserted:
                temp.insert(0, sample)
            state.samples = deque(temp)

        state.last_seen = max(state.last_seen, pkt_ts)
        state.packets_since_emit += 1
        if state.last_emitted_at is None:
            state.last_emitted_at = pkt_ts

        self._record_src_target(packet.src_ip, packet.dst_ip, pkt_ts)
        self._prune_flow(state, state.last_seen)

        should_emit = (
            (state.last_seen - state.last_emitted_at) >= self.emit_interval_seconds
            or state.packets_since_emit >= self.emit_packet_threshold
        )
        if not should_emit:
            return None

        return self._build_and_mark_emitted(state, reference_ts=state.last_seen)

    def emit_ready_flows(
        self,
        *,
        reference_time: datetime | None = None,
        force: bool = False,
    ) -> list[FlowFeatures]:
        """Emit FlowFeatures for flows with unemitted activity whose interval has elapsed."""
        ref_ts = (
            reference_time.timestamp() if reference_time is not None else self.latest_packet_time
        )
        emitted: list[FlowFeatures] = []
        for state in self._flows.values():
            self._prune_flow(state, ref_ts)
            if not state.samples or state.packets_since_emit == 0:
                continue
            elapsed = (
                ref_ts - state.last_emitted_at
                if state.last_emitted_at is not None
                else self.emit_interval_seconds
            )
            if force or elapsed >= self.emit_interval_seconds:
                feature_row = self._build_and_mark_emitted(state, reference_ts=ref_ts)
                if feature_row is not None:
                    emitted.append(feature_row)
        return emitted

    def flush_expired(self, *, reference_time: datetime | None = None) -> list[FlowFeatures]:
        """Emit any pending packets on idle flows past idle_timeout_seconds and remove them."""
        ref_ts = (
            reference_time.timestamp() if reference_time is not None else self.latest_packet_time
        )
        if ref_ts <= 0.0:
            return []

        expired_keys: list[FlowKey] = []
        emitted: list[FlowFeatures] = []
        for key, state in self._flows.items():
            if (ref_ts - state.last_seen) >= self.idle_timeout_seconds:
                if state.samples and state.packets_since_emit > 0:
                    feature_row = self._build_and_mark_emitted(state, reference_ts=state.last_seen)
                    if feature_row is not None:
                        emitted.append(feature_row)
                expired_keys.append(key)

        for key in expired_keys:
            self._flows.pop(key, None)

        self._prune_all_src_targets(ref_ts)
        return emitted

    def flush_all(self) -> list[FlowFeatures]:
        """Emit final FlowFeatures snapshots for all active flows with unseen packets and clear."""
        emitted: list[FlowFeatures] = []
        for state in self._flows.values():
            self._prune_flow(state, state.last_seen)
            if state.samples and state.packets_since_emit > 0:
                feature_row = self._build_and_mark_emitted(state, reference_ts=state.last_seen)
                if feature_row is not None:
                    emitted.append(feature_row)
        self._flows.clear()
        self._src_targets.clear()
        return emitted

    def _record_src_target(self, src_ip: str, dst_ip: str, timestamp: float) -> None:
        targets = self._src_targets.get(src_ip)
        if targets is None:
            targets = deque()
            self._src_targets[src_ip] = targets
        if not targets or timestamp >= targets[-1][0]:
            targets.append((timestamp, dst_ip))
        else:
            targets.append((timestamp, dst_ip))
        self._prune_src_target_deque(targets, timestamp)

    def _prune_src_target_deque(
        self,
        targets: deque[tuple[float, str]],
        reference_ts: float,
    ) -> None:
        cutoff = reference_ts - self.window_seconds
        while targets and targets[0][0] < cutoff:
            targets.popleft()

    def _prune_all_src_targets(self, reference_ts: float) -> None:
        stale_ips: list[str] = []
        for src_ip, targets in self._src_targets.items():
            self._prune_src_target_deque(targets, reference_ts)
            if not targets:
                stale_ips.append(src_ip)
        for src_ip in stale_ips:
            self._src_targets.pop(src_ip, None)

    def _prune_flow(self, state: _FlowWindowState, reference_ts: float) -> None:
        cutoff = reference_ts - self.window_seconds
        while state.samples and state.samples[0].timestamp < cutoff:
            state.samples.popleft()

    def _build_and_mark_emitted(
        self,
        state: _FlowWindowState,
        *,
        reference_ts: float,
    ) -> FlowFeatures | None:
        if not state.samples:
            return None

        samples = list(state.samples)
        packet_count = len(samples)
        oldest_ts = samples[0].timestamp
        newest_ts = samples[-1].timestamp
        duration_seconds = max(0.0, newest_ts - oldest_ts)

        # Prevent single-packet or zero-span timestamp collisions from inflating burst rates.
        rate_denominator = (
            max(duration_seconds, 1.0) if packet_count < 5 else max(duration_seconds, 0.05)
        )

        sizes = [float(s.packet_size) for s in samples]
        byte_count = sum(s.packet_size for s in samples)
        avg_size, std_size, min_size, max_size = _compute_stats(sizes)

        if packet_count >= 2:
            iats = [
                max(0.0, samples[idx].timestamp - samples[idx - 1].timestamp)
                for idx in range(1, packet_count)
            ]
            iat_mean, iat_std, iat_min, iat_max = _compute_stats(iats)
        else:
            iat_mean = iat_std = iat_min = iat_max = 0.0

        syn_count = sum(1 for s in samples if s.syn)
        ack_count = sum(1 for s in samples if s.ack)
        fin_count = sum(1 for s in samples if s.fin)
        rst_count = sum(1 for s in samples if s.rst)
        psh_count = sum(1 for s in samples if s.psh)

        syn_ack_ratio = float(syn_count) / float(max(ack_count, 1)) if syn_count > 0 else 0.0
        syn_ratio = syn_count / packet_count
        rst_ratio = rst_count / packet_count

        src_ports = {s.src_port for s in samples}
        dst_port_counts = Counter(s.dst_port for s in samples)
        dominant_dst_port = dst_port_counts.most_common(1)[0][0]
        port_entropy = _shannon_entropy(dst_port_counts.values(), packet_count)

        ssh_packets = sum(1 for s in samples if s.dst_port in self.ssh_ports)
        well_known_packets = sum(1 for s in samples if 0 < s.dst_port <= 1023)

        src_targets = self._src_targets.get(state.key[0])
        if src_targets is not None:
            self._prune_src_target_deque(src_targets, reference_ts)
            unique_dst_ips = max(1, len({dst for _, dst in src_targets}))
        else:
            unique_dst_ips = 1

        state.last_emitted_at = reference_ts
        state.packets_since_emit = 0

        return FlowFeatures(
            session_id=state.session_id,
            src_ip=state.key[0],
            dst_ip=state.key[1],
            protocol=state.key[2],
            window_start=datetime.fromtimestamp(oldest_ts, tz=UTC),
            window_end=datetime.fromtimestamp(newest_ts, tz=UTC),
            dominant_dst_port=dominant_dst_port,
            ground_truth_label=_resolve_window_label(samples),
            duration_seconds=duration_seconds,
            packet_count=packet_count,
            byte_count=byte_count,
            packet_rate=packet_count / rate_denominator,
            byte_rate=byte_count / rate_denominator,
            avg_packet_size=avg_size,
            min_packet_size=int(min_size),
            max_packet_size=int(max_size),
            std_packet_size=std_size,
            iat_mean=iat_mean,
            iat_std=iat_std,
            iat_min=iat_min,
            iat_max=iat_max,
            syn_count=syn_count,
            ack_count=ack_count,
            fin_count=fin_count,
            rst_count=rst_count,
            psh_count=psh_count,
            syn_ack_ratio=syn_ack_ratio,
            syn_ratio=syn_ratio,
            rst_ratio=rst_ratio,
            unique_src_ports=len(src_ports),
            unique_dst_ports=len(dst_port_counts),
            unique_dst_ips=unique_dst_ips,
            port_entropy=port_entropy,
            ssh_packet_ratio=ssh_packets / packet_count,
            well_known_port_ratio=well_known_packets / packet_count,
        )
