"""Isolation Forest normal-traffic baseline calibration and artifact persistence."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config.settings import get_settings
from features.vectorizer import FeatureVectorizer, compute_feature_baselines
from schemas.telemetry import FlowFeatures, ModelArtifactManifest, TransportProtocol


def generate_synthetic_normal_flows(
    count: int = 600,
    *,
    seed: int = 42,
) -> list[FlowFeatures]:
    """Generate realistic benign traffic flows for baseline calibration and testing."""
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 6, 1, 8, 0, 0, tzinfo=UTC)
    flows: list[FlowFeatures] = []

    for idx in range(count):
        duration = float(np.clip(rng.uniform(0.5, 4.8), 0.2, 5.0))
        packet_count = int(rng.integers(4, 38))
        avg_size = float(np.clip(rng.normal(420.0, 180.0), 64.0, 1420.0))
        min_size = int(max(54, avg_size * rng.uniform(0.35, 0.75)))
        max_size = int(min(1500, max(min_size, avg_size * rng.uniform(1.1, 1.8))))
        std_size = float(max(0.0, (max_size - min_size) * 0.28))
        byte_count = int(max(packet_count * 64, round(packet_count * avg_size)))

        packet_rate = packet_count / duration
        byte_rate = byte_count / duration
        iat_mean = duration / max(1, packet_count - 1)
        iat_std = iat_mean * float(rng.uniform(0.1, 0.45))
        iat_min = max(0.0005, iat_mean * 0.2)
        iat_max = iat_mean * 2.2

        syn_count = int(rng.integers(1, 3))
        ack_count = max(1, packet_count - syn_count - int(rng.integers(0, 2)))
        fin_count = int(rng.integers(0, 3))
        rst_count = int(rng.binomial(1, 0.05))
        psh_count = int(max(0, packet_count // 3))

        syn_ack_ratio = syn_count / max(ack_count, 1)
        syn_ratio = min(1.0, syn_count / packet_count)
        rst_ratio = min(1.0, rst_count / packet_count)

        unique_dst_ports = int(rng.choice([1, 1, 1, 2, 3]))
        unique_src_ports = int(rng.choice([1, 1, 2]))
        unique_dst_ips = int(rng.choice([1, 1, 1, 2]))
        port_entropy = 0.0 if unique_dst_ports == 1 else float(np.log2(unique_dst_ports) * 0.7)

        dominant_port = int(rng.choice([443, 80, 53, 8443, 22]))
        ssh_ratio = float(rng.uniform(0.0, 0.25)) if dominant_port == 22 else 0.0
        well_known_ratio = 1.0 if dominant_port <= 1023 else float(rng.uniform(0.0, 0.3))
        protocol = TransportProtocol.UDP if dominant_port == 53 else TransportProtocol.TCP

        start = base_time + timedelta(seconds=idx * 0.5)
        end = start + timedelta(seconds=duration)
        flows.append(
            FlowFeatures(
                src_ip=f"192.168.1.{int(rng.integers(10, 60))}",
                dst_ip=f"10.0.1.{int(rng.integers(10, 30))}",
                protocol=protocol,
                window_start=start,
                window_end=end,
                dominant_dst_port=dominant_port,
                ground_truth_label="benign",
                duration_seconds=duration,
                packet_count=packet_count,
                byte_count=byte_count,
                packet_rate=packet_rate,
                byte_rate=byte_rate,
                avg_packet_size=avg_size,
                min_packet_size=min_size,
                max_packet_size=max_size,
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
                unique_src_ports=unique_src_ports,
                unique_dst_ports=unique_dst_ports,
                unique_dst_ips=unique_dst_ips,
                port_entropy=port_entropy,
                ssh_packet_ratio=ssh_ratio,
                well_known_port_ratio=well_known_ratio,
            )
        )
    return flows


def train_isolation_forest_baseline(
    artifacts_dir: Path,
    *,
    normal_flows: list[FlowFeatures] | pd.DataFrame | None = None,
    contamination: float = 0.02,
    n_estimators: int = 150,
    seed: int = 42,
) -> ModelArtifactManifest:
    """Calibrate Isolation Forest on benign baseline flows and persist artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    feature_names = list(FlowFeatures.NUMERIC_FEATURE_NAMES)

    if normal_flows is None:
        normal_flows = generate_synthetic_normal_flows(count=600, seed=seed)

    vectorizer = FeatureVectorizer(feature_names=feature_names)
    raw_matrix = vectorizer.extract_raw_matrix(normal_flows)
    vectorizer.fit(normal_flows)
    scaled_matrix = vectorizer.transform_batch(normal_flows)
    feature_baselines = compute_feature_baselines(raw_matrix, feature_names)

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(scaled_matrix)

    decision_scores = model.decision_function(scaled_matrix)
    calibration_metrics = {
        "calibration_samples": float(len(scaled_matrix)),
        "decision_mean": float(np.mean(decision_scores)),
        "decision_std": float(np.std(decision_scores)),
        "decision_p05": float(np.percentile(decision_scores, 5)),
        "decision_p50": float(np.percentile(decision_scores, 50)),
        "decision_p95": float(np.percentile(decision_scores, 95)),
    }

    scaler_filename = "baseline_scaler.joblib"
    model_filename = "isolation_forest.joblib"
    vectorizer.save_scaler(artifacts_dir / scaler_filename)
    joblib.dump(model, artifacts_dir / model_filename)

    manifest = ModelArtifactManifest(
        model_name="isolation_forest",
        model_type="isolation_forest",
        version="1.0.0",
        feature_names=feature_names,
        class_names=["normal", "anomaly"],
        scaler_path=scaler_filename,
        model_path=model_filename,
        metrics=calibration_metrics,
        feature_baselines=feature_baselines,
    )
    (artifacts_dir / "baseline_manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )

    bg_count = min(64, raw_matrix.shape[0])
    np.save(artifacts_dir / "xai_background.npy", raw_matrix[:bg_count])
    (artifacts_dir / "calibration.json").write_text(
        json.dumps(calibration_metrics, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Isolation Forest baseline.")
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--contamination", type=float, default=0.02)
    args = parser.parse_args()

    settings = get_settings()
    target_dir = args.artifacts_dir or settings.model.artifacts_dir
    flows = generate_synthetic_normal_flows(count=args.samples)
    manifest = train_isolation_forest_baseline(
        target_dir,
        normal_flows=flows,
        contamination=args.contamination,
    )
    print(f"Saved Isolation Forest baseline to {target_dir}: {manifest.metrics}")


if __name__ == "__main__":
    main()
