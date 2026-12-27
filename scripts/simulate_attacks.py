"""Controlled lab attack simulator (Port Scan, SYN Flood, DDoS, SSH Brute-Force)."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
import ipaddress
from pathlib import Path
import socket
import time

import httpx

from ingestion.replay_loader import write_packets_csv
from schemas.telemetry import CaptureSource, PacketEvent, ThreatCategory, TransportProtocol

DEFAULT_ATTACKER_IPS: dict[ThreatCategory, str] = {
    ThreatCategory.PORT_SCAN: "198.51.100.44",
    ThreatCategory.SYN_FLOOD: "203.0.113.77",
    ThreatCategory.DDOS: "192.0.2.150",
    ThreatCategory.SSH_BRUTE_FORCE: "198.51.100.88",
    ThreatCategory.BENIGN: "192.168.1.40",
}


def generate_attack_packets(
    attack_type: ThreatCategory,
    *,
    attacker_ip: str | None = None,
    target_ip: str = "10.0.0.5",
    intensity: str = "medium",
    session_id: str | None = None,
    start_time: datetime | None = None,
) -> list[PacketEvent]:
    """Generate deterministic controlled PacketEvent bursts for lab testing and demos."""
    src_ip = attacker_ip or DEFAULT_ATTACKER_IPS.get(attack_type, "198.51.100.99")
    t0 = start_time or datetime.now(UTC)
    scale = {"low": 0.6, "medium": 1.0, "high": 2.0}.get(intensity.lower(), 1.0)
    packets: list[PacketEvent] = []

    if attack_type == ThreatCategory.PORT_SCAN:
        port_count = int(35 * scale)
        for i in range(port_count):
            port = 20 + i * 3
            packets.append(
                PacketEvent(
                    timestamp=t0 + timedelta(milliseconds=i * 35),
                    src_ip=src_ip,
                    dst_ip=target_ip,
                    src_port=45000 + i,
                    dst_port=port,
                    protocol=TransportProtocol.TCP,
                    packet_size=60,
                    syn_flag=True,
                    ack_flag=False,
                    ttl=64,
                    source=CaptureSource.SIMULATOR,
                    session_id=session_id,
                    label=ThreatCategory.PORT_SCAN.value,
                )
            )
        return packets

    if attack_type == ThreatCategory.SYN_FLOOD:
        pkt_count = int(140 * scale)
        for i in range(pkt_count):
            packets.append(
                PacketEvent(
                    timestamp=t0 + timedelta(milliseconds=i * 3),
                    src_ip=src_ip,
                    dst_ip=target_ip,
                    src_port=30000 + (i % 15000),
                    dst_port=80,
                    protocol=TransportProtocol.TCP,
                    packet_size=58,
                    syn_flag=True,
                    ack_flag=False,
                    ttl=52,
                    source=CaptureSource.SIMULATOR,
                    session_id=session_id,
                    label=ThreatCategory.SYN_FLOOD.value,
                )
            )
        return packets

    if attack_type == ThreatCategory.DDOS:
        pkt_count = int(420 * scale)
        for i in range(pkt_count):
            packets.append(
                PacketEvent(
                    timestamp=t0 + timedelta(microseconds=i * 950),
                    src_ip=src_ip,
                    dst_ip=target_ip,
                    src_port=10000 + (i % 40000),
                    dst_port=443,
                    protocol=TransportProtocol.UDP,
                    packet_size=1180,
                    payload_size=1138,
                    ttl=48,
                    source=CaptureSource.SIMULATOR,
                    session_id=session_id,
                    label=ThreatCategory.DDOS.value,
                )
            )
        return packets

    if attack_type == ThreatCategory.SSH_BRUTE_FORCE:
        pkt_count = int(50 * scale)
        for i in range(pkt_count):
            is_syn = i % 4 == 0
            is_rst = i % 4 == 3
            packets.append(
                PacketEvent(
                    timestamp=t0 + timedelta(milliseconds=i * 25),
                    src_ip=src_ip,
                    dst_ip=target_ip,
                    src_port=52000 + (i // 4),
                    dst_port=22,
                    protocol=TransportProtocol.TCP,
                    packet_size=112 if not is_syn else 64,
                    payload_size=48 if not is_syn else 0,
                    syn_flag=is_syn,
                    ack_flag=not is_syn,
                    rst_flag=is_rst,
                    psh_flag=(i % 4 in (1, 2)),
                    ttl=64,
                    source=CaptureSource.SIMULATOR,
                    session_id=session_id,
                    label=ThreatCategory.SSH_BRUTE_FORCE.value,
                )
            )
        return packets

    # Benign normal interactive HTTPS/DNS flow
    pkt_count = int(16 * scale)
    for i in range(pkt_count):
        packets.append(
            PacketEvent(
                timestamp=t0 + timedelta(milliseconds=i * 120),
                src_ip=src_ip,
                dst_ip=target_ip,
                src_port=55120,
                dst_port=443,
                protocol=TransportProtocol.TCP,
                packet_size=480 if i > 0 else 66,
                payload_size=420 if i > 0 else 0,
                syn_flag=(i == 0),
                ack_flag=(i > 0),
                psh_flag=(0 < i < pkt_count - 1),
                fin_flag=(i == pkt_count - 1),
                ttl=64,
                source=CaptureSource.SIMULATOR,
                session_id=session_id,
                label=ThreatCategory.BENIGN.value,
            )
        )
    return packets


def send_controlled_loopback_probes(
    target_ip: str = "127.0.0.1",
    *,
    ports: list[int] | None = None,
    allow_non_loopback: bool = False,
) -> int:
    """Safely send controlled TCP connect probes strictly to loopback/lab targets."""
    ip_obj = ipaddress.ip_address(target_ip)
    if not ip_obj.is_loopback and not (allow_non_loopback and ip_obj.is_private):
        raise ValueError(
            f"Refusing live probe against non-loopback address {target_ip!r} for safety."
        )

    probe_ports = ports or list(range(8100, 8120))
    sent = 0
    for port in probe_ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.05)
            try:
                sock.connect_ex((str(ip_obj), port))
            except OSError:
                pass
            sent += 1
        time.sleep(0.005)
    return sent


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled cyber attack lab simulator.")
    parser.add_argument(
        "--attack",
        choices=[c.value for c in ThreatCategory if c != ThreatCategory.ANOMALOUS_TRAFFIC],
        default=ThreatCategory.PORT_SCAN.value,
    )
    parser.add_argument("--target-ip", default="10.0.0.5")
    parser.add_argument("--attacker-ip", default=None)
    parser.add_argument("--intensity", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--out-csv", type=Path, default=None, help="Write replay CSV instead of API call")
    parser.add_argument("--api-url", default=None, help="Trigger simulation via running FastAPI server")
    parser.add_argument("--send-live-loopback", action="store_true")
    args = parser.parse_args()

    category = ThreatCategory(args.attack)
    if args.send_live_loopback:
        count = send_controlled_loopback_probes(args.target_ip)
        print(f"Sent {count} controlled loopback probes to {args.target_ip}.")
        return

    if args.api_url:
        url = f"{args.api_url.rstrip('/')}/api/simulate/{category.value}"
        resp = httpx.post(
            url,
            json={
                "target_ip": args.target_ip,
                "attacker_ip": args.attacker_ip,
                "intensity": args.intensity,
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        print(resp.json())
        return

    packets = generate_attack_packets(
        category,
        attacker_ip=args.attacker_ip,
        target_ip=args.target_ip,
        intensity=args.intensity,
    )
    if args.out_csv:
        written = write_packets_csv(packets, args.out_csv)
        print(f"Wrote {len(packets)} {category.value} packets to {written}")
    else:
        print(f"Generated {len(packets)} simulated {category.value} packets.")


if __name__ == "__main__":
    main()
