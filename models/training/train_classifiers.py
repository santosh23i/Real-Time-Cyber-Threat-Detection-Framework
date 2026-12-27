"""Supervised classifier training pipeline (XGBoost, Random Forest, HistGradientBoosting, optional LSTM)."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from config.settings import get_settings
from features.vectorizer import FeatureVectorizer, compute_feature_baselines
from models.training.evaluate import EvaluationReport, evaluate_classifier
from models.training.train_baseline import (
    generate_synthetic_normal_flows,
    train_isolation_forest_baseline,
)
from schemas.telemetry import FlowFeatures, ModelArtifactManifest, ThreatCategory, TransportProtocol

CLASS_NAMES: list[str] = [
    ThreatCategory.BENIGN.value,
    ThreatCategory.PORT_SCAN.value,
    ThreatCategory.SYN_FLOOD.value,
    ThreatCategory.DDOS.value,
    ThreatCategory.SSH_BRUTE_FORCE.value,
]


def _build_attack_flow(
    category: ThreatCategory,
    idx: int,
    rng: np.random.Generator,
    base_time: datetime,
) -> FlowFeatures:
    start = base_time + timedelta(seconds=idx * 0.4)

    if category == ThreatCategory.PORT_SCAN:
        duration = float(rng.uniform(0.4, 3.0))
        packet_count = int(rng.integers(20, 120))
        avg_size = float(rng.uniform(54.0, 74.0))
        min_size, max_size = 54, 84
        std_size = 4.5
        syn_count = packet_count
        ack_count = int(rng.integers(0, 3))
        rst_count = int(rng.integers(0, max(1, packet_count // 4)))
        fin_count = 0
        psh_count = 0
        unique_dst_ports = int(rng.integers(18, 250))
        unique_src_ports = int(rng.integers(1, max(2, unique_dst_ports // 2)))
        unique_dst_ips = int(rng.choice([1, 1, 2, 4]))
        port_entropy = float(np.log2(unique_dst_ports))
        dominant_port = int(rng.integers(1, 1024))
        ssh_ratio = float(rng.uniform(0.0, 0.08))
        well_known_ratio = float(rng.uniform(0.55, 1.0))
        proto = TransportProtocol.TCP

    elif category == ThreatCategory.SYN_FLOOD:
        duration = float(rng.uniform(0.2, 2.5))
        packet_count = int(rng.integers(60, 400))
        avg_size = float(rng.uniform(54.0, 68.0))
        min_size, max_size = 54, 72
        std_size = 2.0
        syn_count = int(packet_count * rng.uniform(0.90, 1.0))
        ack_count = int(rng.integers(0, 4))
        rst_count = int(rng.integers(0, 3))
        fin_count = 0
        psh_count = 0
        unique_dst_ports = int(rng.choice([1, 1, 2]))
        unique_src_ports = int(rng.integers(25, max(26, packet_count)))
        unique_dst_ips = 1
        port_entropy = 0.0 if unique_dst_ports == 1 else 0.4
        dominant_port = int(rng.choice([80, 443, 8080]))
        ssh_ratio = 0.0
        well_known_ratio = 1.0 if dominant_port <= 1023 else 0.0
        proto = TransportProtocol.TCP

    elif category == ThreatCategory.DDOS:
        duration = float(rng.uniform(0.15, 1.8))
        packet_count = int(rng.integers(350, 2200))
        avg_size = float(rng.uniform(220.0, 1280.0))
        min_size = int(avg_size * 0.7)
        max_size = int(min(1500, avg_size * 1.2))
        std_size = 45.0
        proto = TransportProtocol.UDP if rng.random() < 0.55 else TransportProtocol.TCP
        syn_count = int(packet_count * 0.4) if proto == TransportProtocol.TCP else 0
        ack_count = int(packet_count * 0.1) if proto == TransportProtocol.TCP else 0
        rst_count = 0
        fin_count = 0
        psh_count = int(packet_count * 0.2) if proto == TransportProtocol.TCP else 0
        unique_dst_ports = int(rng.choice([1, 2, 3]))
        unique_src_ports = int(rng.integers(40, 500))
        unique_dst_ips = 1
        port_entropy = 0.15
        dominant_port = int(rng.choice([80, 443, 53]))
        ssh_ratio = 0.0
        well_known_ratio = 1.0
    else:
        # SSH Brute Force
        duration = float(rng.uniform(0.8, 4.5))
        packet_count = int(rng.integers(32, 160))
        avg_size = float(rng.uniform(76.0, 195.0))
        min_size, max_size = 64, 240
        std_size = 24.0
        syn_count = int(packet_count * rng.uniform(0.18, 0.38))
        ack_count = int(packet_count * rng.uniform(0.45, 0.72))
        rst_count = int(packet_count * rng.uniform(0.05, 0.22))
        fin_count = int(packet_count * 0.08)
        psh_count = int(packet_count * 0.25)
        unique_dst_ports = 1
        unique_src_ports = int(rng.integers(8, 60))
        unique_dst_ips = 1
        port_entropy = 0.0
        dominant_port = 22
        ssh_ratio = float(rng.uniform(0.88, 1.0))
        well_known_ratio = 1.0
        proto = TransportProtocol.TCP

    byte_count = int(max(packet_count * 54, round(packet_count * avg_size)))
    packet_rate = packet_count / max(duration, 0.05)
    byte_rate = byte_count / max(duration, 0.05)
    iat_mean = duration / max(1, packet_count - 1)
    syn_ack_ratio = float(syn_count) / float(max(ack_count, 1)) if syn_count > 0 else 0.0

    return FlowFeatures(
        src_ip=f"203.0.113.{int(rng.integers(10, 200))}",
        dst_ip=f"10.0.1.{int(rng.integers(5, 15))}",
        protocol=proto,
        window_start=start,
        window_end=start + timedelta(seconds=duration),
        dominant_dst_port=dominant_port,
        ground_truth_label=category.value,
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
        iat_std=iat_mean * 0.25,
        iat_min=iat_mean * 0.15,
        iat_max=iat_mean * 2.1,
        syn_count=syn_count,
        ack_count=ack_count,
        fin_count=fin_count,
        rst_count=rst_count,
        psh_count=psh_count,
        syn_ack_ratio=syn_ack_ratio,
        syn_ratio=min(1.0, syn_count / packet_count),
        rst_ratio=min(1.0, rst_count / packet_count),
        unique_src_ports=unique_src_ports,
        unique_dst_ports=unique_dst_ports,
        unique_dst_ips=unique_dst_ips,
        port_entropy=port_entropy,
        ssh_packet_ratio=ssh_ratio,
        well_known_port_ratio=well_known_ratio,
    )


def generate_synthetic_training_dataset(
    samples_per_class: int = 300,
    *,
    seed: int = 42,
) -> tuple[list[FlowFeatures], np.ndarray]:
    """Build a balanced multi-class FlowFeatures dataset covering benign + 4 attack types."""
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 6, 1, 9, 0, 0, tzinfo=UTC)

    benign_flows = generate_synthetic_normal_flows(count=samples_per_class, seed=seed)
    all_flows: list[FlowFeatures] = list(benign_flows)
    labels: list[int] = [0] * len(benign_flows)

    attack_categories = [
        (1, ThreatCategory.PORT_SCAN),
        (2, ThreatCategory.SYN_FLOOD),
        (3, ThreatCategory.DDOS),
        (4, ThreatCategory.SSH_BRUTE_FORCE),
    ]
    for class_idx, category in attack_categories:
        for i in range(samples_per_class):
            all_flows.append(_build_attack_flow(category, i, rng, base_time))
            labels.append(class_idx)

    return all_flows, np.asarray(labels, dtype=int)


class OptionalLSTMWrapper:
    """Optional PyTorch LSTM classifier exposing a scikit-learn predict/predict_proba API."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 48) -> None:
        import torch
        import torch.nn as nn

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        class _FlowLSTM(nn.Module):
            def __init__(self, in_dim: int, hid_dim: int, n_cls: int) -> None:
                super().__init__()
                self.lstm = nn.LSTM(in_dim, hid_dim, batch_first=True)
                self.head = nn.Sequential(
                    nn.ReLU(),
                    nn.Linear(hid_dim, n_cls),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :])

        self._torch = torch
        self.net = _FlowLSTM(input_dim, hidden_dim, num_classes)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, epochs: int = 18) -> OptionalLSTMWrapper:
        torch = self._torch
        x_tensor = torch.tensor(x_train, dtype=torch.float32).unsqueeze(1)
        y_tensor = torch.tensor(y_train, dtype=torch.long)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.01)
        loss_fn = torch.nn.CrossEntropyLoss()

        self.net.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = self.net(x_tensor)
            loss = loss_fn(logits, y_tensor)
            loss.backward()
            optimizer.step()
        self.net.eval()
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        torch = self._torch
        self.net.eval()
        with torch.no_grad():
            x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
            probs = torch.softmax(self.net(x_tensor), dim=-1)
            return probs.cpu().numpy()

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)


def _train_optional_lstm(
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> OptionalLSTMWrapper | None:
    try:
        import torch  # noqa: F401
    except ImportError:
        return None
    wrapper = OptionalLSTMWrapper(input_dim=x_train.shape[1], num_classes=len(CLASS_NAMES))
    return wrapper.fit(x_train, y_train)


def train_all_models(
    artifacts_dir: Path,
    *,
    samples_per_class: int = 300,
    include_lstm: bool = False,
    seed: int = 42,
) -> dict[str, EvaluationReport]:
    """Train Isolation Forest baseline + supervised models and save versioned manifests."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    feature_names = list(FlowFeatures.NUMERIC_FEATURE_NAMES)

    flows, labels = generate_synthetic_training_dataset(
        samples_per_class=samples_per_class,
        seed=seed,
    )
    train_idx, test_idx = train_test_split(
        np.arange(len(flows)),
        test_size=0.25,
        stratify=labels,
        random_state=seed,
    )
    train_flows = [flows[i] for i in train_idx]
    test_flows = [flows[i] for i in test_idx]
    y_train = labels[train_idx]
    y_test = labels[test_idx]

    # Calibrate Isolation Forest on benign training flows only
    benign_train_flows = [f for f, lbl in zip(train_flows, y_train, strict=True) if lbl == 0]
    train_isolation_forest_baseline(
        artifacts_dir,
        normal_flows=benign_train_flows,
        seed=seed,
    )

    # Fit shared supervised scaler and save raw XAI background sample
    vectorizer = FeatureVectorizer(feature_names=feature_names)
    raw_train = vectorizer.extract_raw_matrix(train_flows)
    vectorizer.fit(train_flows)
    x_train = vectorizer.transform_batch(train_flows)
    x_test = vectorizer.transform_batch(test_flows)
    feature_baselines = compute_feature_baselines(raw_train[y_train == 0], feature_names)

    scaler_filename = "supervised_scaler.joblib"
    vectorizer.save_scaler(artifacts_dir / scaler_filename)

    bg_samples = min(60, raw_train.shape[0])
    rng = np.random.default_rng(seed)
    bg_indices = rng.choice(raw_train.shape[0], size=bg_samples, replace=False)
    np.save(artifacts_dir / "xai_background.npy", raw_train[bg_indices])

    candidates: dict[str, Any] = {
        "xgboost": XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.70,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=8,
            learning_rate=0.08,
            random_state=seed,
        ),
    }

    reports: dict[str, EvaluationReport] = {}
    trained_manifests: list[str] = []

    for model_name, clf in candidates.items():
        clf.fit(x_train, y_train)
        report = evaluate_classifier(model_name, clf, x_test, y_test, CLASS_NAMES)
        reports[model_name] = report

        model_filename = f"{model_name}.joblib"
        joblib.dump(clf, artifacts_dir / model_filename)
        manifest = ModelArtifactManifest(
            model_name=model_name,
            model_type=model_name,
            version="1.0.0",
            feature_names=feature_names,
            class_names=CLASS_NAMES,
            scaler_path=scaler_filename,
            model_path=model_filename,
            metrics=report.to_flat_metrics(),
            feature_baselines=feature_baselines,
        )
        manifest_file = f"{model_name}_manifest.json"
        (artifacts_dir / manifest_file).write_text(
            manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )
        trained_manifests.append(manifest_file)

    if include_lstm:
        lstm_clf = _train_optional_lstm(x_train, y_train)
        if lstm_clf is not None:
            report = evaluate_classifier("lstm", lstm_clf, x_test, y_test, CLASS_NAMES)
            reports["lstm"] = report
            model_filename = "lstm.joblib"
            joblib.dump(lstm_clf, artifacts_dir / model_filename)
            manifest = ModelArtifactManifest(
                model_name="lstm",
                model_type="lstm",
                version="1.0.0",
                feature_names=feature_names,
                class_names=CLASS_NAMES,
                scaler_path=scaler_filename,
                model_path=model_filename,
                metrics=report.to_flat_metrics(),
                feature_baselines=feature_baselines,
            )
            manifest_file = "lstm_manifest.json"
            (artifacts_dir / manifest_file).write_text(
                manifest.model_dump_json(indent=2),
                encoding="utf-8",
            )
            trained_manifests.append(manifest_file)

    registry = {
        "baseline_manifest": "baseline_manifest.json",
        "classifier_manifests": trained_manifests,
        "class_names": CLASS_NAMES,
        "evaluation": {name: rep.model_dump() for name, rep in reports.items()},
    }
    (artifacts_dir / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Train hybrid IDS models and evaluate metrics.")
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--samples-per-class", type=int, default=300)
    parser.add_argument("--include-lstm", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    target_dir = args.artifacts_dir or settings.model.artifacts_dir
    reports = train_all_models(
        target_dir,
        samples_per_class=args.samples_per_class,
        include_lstm=args.include_lstm,
    )
    for name, report in reports.items():
        print(
            f"[{name}] accuracy={report.accuracy:.4f}, "
            f"f1_macro={report.f1_macro:.4f}, "
            f"fpr={report.false_positive_rate:.4f}, "
            f"avg_latency={report.avg_inference_latency_ms:.3f}ms"
        )


if __name__ == "__main__":
    main()
