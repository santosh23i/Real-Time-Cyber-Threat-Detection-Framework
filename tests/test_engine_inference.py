"""Integration tests for model training, hybrid DetectionEngine, SHAP/LIME XAI, and replay API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from config.settings import Settings
from explainability.narrative import ExplainabilityService
from features.flow_aggregator import FlowAggregator
from ingestion.replay_loader import ReplayLoader, write_packets_csv
from models.engine import DetectionEngine
from models.training.train_classifiers import train_all_models
from schemas.telemetry import ThreatCategory, XaiMethod
from scripts.simulate_attacks import generate_attack_packets


def _build_test_settings(tmp_path: Path) -> Settings:
    settings = Settings()
    settings.model.artifacts_dir = tmp_path / "artifacts"
    settings.storage.sqlite_path = tmp_path / "ctdf_test.sqlite3"
    settings.response.dry_run = True
    settings.xai.lime_num_samples = 120
    settings.xai.shap_background_samples = 24
    return settings


def test_training_hybrid_engine_and_xai_explanations(tmp_path: Path) -> None:
    settings = _build_test_settings(tmp_path)
    reports = train_all_models(settings.model.artifacts_dir, samples_per_class=120)
    assert set(reports.keys()) == {"xgboost", "random_forest", "hist_gradient_boosting"}
    for name, report in reports.items():
        assert report.accuracy >= 0.90, f"{name} accuracy unexpectedly low: {report.accuracy}"
        assert report.false_positive_rate <= 0.10

    engine = DetectionEngine(settings)
    assert len(engine.classifiers) == 3
    assert engine.baseline_entry is not None

    xai_service = ExplainabilityService(engine, settings)

    # Verify benign flow is not falsely flagged
    benign_agg = FlowAggregator(window_seconds=5.0, emit_interval_seconds=10.0)
    for pkt in generate_attack_packets(ThreatCategory.BENIGN, intensity="medium"):
        benign_agg.ingest_packet(pkt)
    benign_flow = benign_agg.flush_all()[0]
    benign_res = engine.evaluate_flow(benign_flow)
    assert benign_res.is_threat is False

    # Verify all 4 simulated attacks are detected and explained with SHAP/LIME 4-part reports
    for attack in (
        ThreatCategory.PORT_SCAN,
        ThreatCategory.SYN_FLOOD,
        ThreatCategory.DDOS,
        ThreatCategory.SSH_BRUTE_FORCE,
    ):
        agg = FlowAggregator(window_seconds=5.0, emit_interval_seconds=10.0, emit_packet_threshold=1000)
        for pkt in generate_attack_packets(attack, intensity="medium"):
            agg.ingest_packet(pkt)
        attack_flow = agg.flush_all()[0]
        res = engine.evaluate_flow(attack_flow)
        assert res.is_threat is True, f"Expected threat detection for {attack.value}: {res.scores}"
        assert res.alert is not None
        assert res.alert.threat_category == attack

        xai_report = xai_service.explain_alert(res.alert, attack_flow, force=True)
        assert xai_report is not None
        assert xai_report.method == XaiMethod.HYBRID
        assert len(xai_report.top_features) >= 3
        assert xai_report.narrative and xai_report.why_flagged
        assert xai_report.normal_vs_alert and xai_report.remediation


def test_fastapi_replay_simulation_and_policy_flow(tmp_path: Path) -> None:
    settings = _build_test_settings(tmp_path)
    train_all_models(settings.model.artifacts_dir, samples_per_class=100)

    # Write a mixed deterministic replay CSV (benign + SYN flood)
    replay_csv = tmp_path / "replay_mix.csv"
    packets = generate_attack_packets(ThreatCategory.BENIGN) + generate_attack_packets(
        ThreatCategory.SYN_FLOOD,
        attacker_ip="203.0.113.99",
    )
    write_packets_csv(packets, replay_csv)
    assert len(ReplayLoader().load(replay_csv)) == len(packets)

    app = create_app(settings)
    with TestClient(app) as client:
        # Verify finalized Option 1 dashboard assets are served
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "Cyber Threat Guardian" in root_resp.text
        assert client.get("/dashboard-assets/styles.css").status_code == 200
        assert client.get("/dashboard-assets/app.js").status_code == 200

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["platform"]["dry_run"] is True
        assert health.json()["models_loaded"] == 4

        # Verify deterministic CSV replay endpoint
        replay_resp = client.post(
            "/api/capture/replay",
            json={"file_path": str(replay_csv), "speed": 0.0},
        )
        assert replay_resp.status_code == 200
        assert replay_resp.json()["mode"] == "replay"

        sim_resp = client.post("/api/simulate/port_scan", json={"intensity": "medium"})
        assert sim_resp.status_code == 200

        # Allow async pipeline workers brief moment to process simulated packets
        import time

        alerts_data = []
        for _ in range(25):
            resp = client.get("/api/alerts")
            assert resp.status_code == 200
            alerts_data = resp.json()
            if alerts_data:
                break
            time.sleep(0.1)

        assert len(alerts_data) >= 1
        alert_id = alerts_data[0]["alert_id"]
        xai_resp = client.get(f"/api/alerts/{alert_id}/xai")
        assert xai_resp.status_code == 200
        xai_json = xai_resp.json()
        assert "narrative" in xai_json
        assert "why_flagged" in xai_json
        assert "normal_vs_alert" in xai_json
        assert "remediation" in xai_json

        # Verify dry-run block/unblock REST flow
        block_resp = client.post(
            "/api/policy/block",
            json={"ip": "198.51.100.44", "reason": "SOC operator containment"},
        )
        assert block_resp.status_code == 200
        assert block_resp.json()["action"] == "simulated_block"
        assert block_resp.json()["dry_run"] is True

        blocked_list = client.get("/api/blocked-ips").json()
        assert any(rec["ip"] == "198.51.100.44" for rec in blocked_list)

        unblock_resp = client.post("/api/policy/unblock", json={"ip": "198.51.100.44"})
        assert unblock_resp.status_code == 200
        assert unblock_resp.json()["action"] == "unblock"

        # Verify WebSocket live telemetry receives initial snapshot
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "telemetry"
            assert "packets_per_sec" in msg["data"]
