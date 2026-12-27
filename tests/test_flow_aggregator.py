"""Unit tests for ReplayLoader, FlowAggregator sliding windows, and FeatureVectorizer."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
import math
from pathlib import Path

from scapy.layers.inet import IP, TCP
from scapy.utils import wrpcap

from features.flow_aggregator import FlowAggregator
from features.vectorizer import FeatureVectorizer, compute_feature_baselines
from ingestion.replay_loader import ReplayLoader, write_packets_csv
from schemas.telemetry import FlowFeatures, ModelArtifactManifest, PacketEvent, TransportProtocol


def _make_packet(
    offset_seconds: float,
    *,
    src_ip: str = "192.168.10.25",
    dst_ip: str = "10.0.0.5",
    src_port: int = 50000,
    dst_port: int = 80,
    packet_size: int = 64,
    syn: bool = False,
    ack: bool = False,
    label: str | None = None,
) -> PacketEvent:
    base = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    return PacketEvent(
        timestamp=base + timedelta(seconds=offset_seconds),
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        protocol=TransportProtocol.TCP,
        packet_size=packet_size,
        syn_flag=syn,
        ack_flag=ack,
        label=label,
    )


def test_flow_aggregator_sliding_window_eviction_and_rates() -> None:
    aggregator = FlowAggregator(
        window_seconds=2.0,
        emit_interval_seconds=1.0,
        idle_timeout_seconds=10.0,
        emit_packet_threshold=100,
    )

    # First burst at t=0.0..0.5s (should slide out once t=3.0s arrives)
    for idx in range(5):
        aggregator.ingest_packet(_make_packet(idx * 0.1, packet_size=100, syn=True))

    # Packet at t=3.0s evicts t=0.0..0.5 (cutoff=1.0s) and triggers emit (>1.0s since t=0.0)
    emitted = aggregator.ingest_packet(_make_packet(3.0, packet_size=200, ack=True))
    assert emitted is not None
    assert emitted.packet_count == 1
    assert emitted.byte_count == 200
    assert emitted.syn_count == 0
    assert emitted.ack_count == 1

    # Add 9 more packets closely spaced from t=3.1 to t=3.9 (10 total in window)
    for idx in range(1, 10):
        aggregator.ingest_packet(_make_packet(3.0 + idx * 0.1, packet_size=200, ack=True))

    flushed = aggregator.flush_all()
    assert len(flushed) == 1
    flow = flushed[0]
    assert flow.packet_count == 10
    assert flow.byte_count == 2000
    assert math.isclose(flow.duration_seconds, 0.9, rel_tol=1e-6)
    assert math.isclose(flow.packet_rate, 10 / 0.9, rel_tol=1e-5)
    assert math.isclose(flow.byte_rate, 2000 / 0.9, rel_tol=1e-5)
    assert math.isclose(flow.iat_mean, 0.1, rel_tol=1e-5)


def test_flow_aggregator_port_scan_diversity_and_syn_ack_ratio() -> None:
    aggregator = FlowAggregator(
        window_seconds=5.0,
        emit_interval_seconds=1.0,
        emit_packet_threshold=100,
    )

    for port in range(1, 21):
        aggregator.ingest_packet(
            _make_packet(
                port * 0.05,
                src_ip="192.168.1.99",
                dst_ip="10.0.0.10",
                src_port=40000 + port,
                dst_port=port,
                syn=True,
                ack=False,
                label="port_scan",
            )
        )

    flows = aggregator.flush_all()
    assert len(flows) == 1
    scan = flows[0]
    assert scan.unique_dst_ports == 20
    assert scan.unique_src_ports == 20
    assert scan.syn_count == 20
    assert scan.ack_count == 0
    assert scan.syn_ack_ratio == 20.0
    assert scan.syn_ratio == 1.0
    assert math.isclose(scan.port_entropy, math.log2(20), rel_tol=1e-5)
    assert scan.well_known_port_ratio == 1.0
    assert scan.ground_truth_label == "port_scan"


def test_flow_aggregator_ssh_ratio_and_idle_expiration() -> None:
    aggregator = FlowAggregator(
        window_seconds=5.0,
        emit_interval_seconds=10.0,
        idle_timeout_seconds=3.0,
        emit_packet_threshold=100,
    )

    for idx in range(10):
        aggregator.ingest_packet(
            _make_packet(
                idx * 0.1,
                src_ip="172.16.0.8",
                dst_ip="10.0.0.5",
                src_port=51000 + idx,
                dst_port=22,
                packet_size=96,
                syn=(idx == 0),
                ack=(idx > 0),
            )
        )
    # Unrelated flow from same source to compute unique_dst_ips
    aggregator.ingest_packet(
        _make_packet(
            0.5,
            src_ip="172.16.0.8",
            dst_ip="10.0.0.99",
            dst_port=443,
            packet_size=120,
            ack=True,
        )
    )

    assert aggregator.active_flow_count() == 2
    ref_time = datetime(2026, 6, 1, 12, 0, 5, tzinfo=UTC)
    expired = aggregator.flush_expired(reference_time=ref_time)
    assert len(expired) == 2
    assert aggregator.active_flow_count() == 0

    ssh_flow = next(item for item in expired if item.dst_ip == "10.0.0.5")
    assert ssh_flow.dominant_dst_port == 22
    assert ssh_flow.ssh_packet_ratio == 1.0
    assert ssh_flow.unique_dst_ips == 2


def test_flow_aggregator_bounded_lru_capacity() -> None:
    aggregator = FlowAggregator(max_active_flows=3)
    for idx in range(5):
        aggregator.ingest_packet(
            _make_packet(idx * 0.1, src_ip=f"10.1.0.{idx + 1}", dst_ip="10.0.0.1")
        )
    assert aggregator.active_flow_count() == 3
    assert aggregator.evicted_flows == 2


def test_replay_loader_csv_deterministic_and_async_queue(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample_traffic.csv"
    unsorted_packets = [
        _make_packet(0.3, dst_port=80, packet_size=120, ack=True, label="benign"),
        _make_packet(0.1, dst_port=22, packet_size=84, syn=True, label="ssh_brute_force"),
        _make_packet(0.2, dst_port=443, packet_size=512, ack=True, label="benign"),
    ]
    write_packets_csv(unsorted_packets, csv_path)

    loader = ReplayLoader(strict=True)
    loaded = loader.load(csv_path, session_id="sess_test")
    assert [pkt.dst_port for pkt in loaded] == [22, 443, 80]
    assert all(pkt.session_id == "sess_test" for pkt in loaded)

    async def _run_stream() -> tuple[list[PacketEvent], int]:
        queue: asyncio.Queue[PacketEvent | None] = asyncio.Queue(maxsize=2)
        stats = await loader.stream_to_queue(
            csv_path,
            queue,
            speed=0.0,
            drop_policy="drop_oldest",
            send_sentinel=False,
        )
        drained: list[PacketEvent] = []
        while not queue.empty():
            item = queue.get_nowait()
            if item is not None:
                drained.append(item)
        return drained, stats.emitted_packets

    drained, emitted_count = asyncio.run(_run_stream())
    assert emitted_count == 3
    # Queue maxsize=2 with drop_oldest keeps the newest 2 packets
    assert [pkt.dst_port for pkt in drained] == [443, 80]


def test_replay_loader_pcap_without_root(tmp_path: Path) -> None:
    pcap_path = tmp_path / "sample.pcap"
    raw_packets = [
        IP(src="192.168.1.10", dst="10.0.0.2") / TCP(sport=12345, dport=80, flags="S"),
        IP(src="192.168.1.10", dst="10.0.0.2") / TCP(sport=12345, dport=80, flags="A"),
    ]
    raw_packets[0].time = 1700000000.1
    raw_packets[1].time = 1700000000.2
    wrpcap(str(pcap_path), raw_packets)

    loader = ReplayLoader(strict=True)
    events = loader.load(pcap_path, session_id="sess_pcap")
    assert len(events) == 2
    assert events[0].syn_flag is True
    assert events[1].ack_flag is True
    assert events[0].dst_port == 80


def test_vectorizer_manifest_alignment_and_scaling(tmp_path: Path) -> None:
    aggregator = FlowAggregator()
    flows: list[FlowFeatures] = []
    for idx in range(6):
        aggregator.ingest_packet(_make_packet(idx * 0.1, packet_size=64 + idx * 10, syn=True))
    flows.extend(aggregator.flush_all())

    # Add a second distinct flow for non-zero variance
    for idx in range(6):
        aggregator.ingest_packet(
            _make_packet(
                idx * 0.2,
                src_ip="192.168.10.26",
                dst_port=443,
                packet_size=400 + idx * 20,
                ack=True,
            )
        )
    flows.extend(aggregator.flush_all())

    selected_features = ["packet_rate", "byte_rate", "syn_ack_ratio", "unique_dst_ports"]
    vec = FeatureVectorizer(feature_names=selected_features).fit(flows)
    scaler_path = tmp_path / "scaler.joblib"
    vec.save_scaler(scaler_path)

    raw_mat = vec.extract_raw_matrix(flows)
    baselines = compute_feature_baselines(raw_mat, selected_features)
    assert set(baselines.keys()) == set(selected_features)

    manifest = ModelArtifactManifest(
        model_name="test_clf",
        model_type="xgboost",
        feature_names=selected_features,
        class_names=["benign", "syn_flood"],
        scaler_path=scaler_path.name,
        model_path="model.joblib",
        feature_baselines=baselines,
    )
    loaded_vec = FeatureVectorizer.from_manifest(manifest, artifacts_dir=tmp_path)
    scaled = loaded_vec.transform_flow(flows[0])
    assert scaled.shape == (1, len(selected_features))
