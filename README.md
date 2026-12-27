# 🛡️ Real-Time Cyber Threat Detection Framework (ML + Explainable AI)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Platform-Linux%20%7C%20Kali%20%7C%20Windows-success?style=for-the-badge" alt="Cross-Platform">
  <img src="https://img.shields.io/badge/Backend-FastAPI%20%2B%20WebSocket-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/ML-XGBoost%20%7C%20RF%20%7C%20HGB%20%7C%20IForest-818CF8?style=for-the-badge" alt="Machine Learning">
  <img src="https://img.shields.io/badge/XAI-SHAP%20%2B%20LIME-F59E0B?style=for-the-badge" alt="Explainable AI">
  <img src="https://img.shields.io/badge/Storage-SQLite3%20(WAL)-0F766E?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite3">
  <img src="https://img.shields.io/badge/License-MIT-0EA5E9?style=for-the-badge" alt="MIT License">
</p>

<p align="center">
  A modular, cross-platform cyber threat detection framework combining <b>non-blocking packet ingestion</b>, <b>sliding-window flow feature engineering</b>, <b>hybrid unsupervised + supervised ML detection</b>, <b>on-demand SHAP/LIME Explainable AI</b>, <b>dry-run-safe containment policies</b>, and a beginner-friendly dark-mode <b>Guided Guardian SOC Dashboard</b>.
</p>

---

## 📖 Overview

The **Real-Time Cyber Threat Detection Framework** monitors network traffic in real time across **Linux / Kali Linux** and **Windows**, detects multi-vector cyber attacks (**Port Scan**, **SYN Flood**, **DDoS**, **SSH Brute-Force**, and **Anomalous Traffic**), and translates model internals into plain English so both SOC analysts and non-cybersecurity users can immediately see *what happened*, *why the AI flagged it*, *how it compares to normal traffic*, and *what to do next*.

Instead of coupling packet sniffing, feature extraction, and ML inference in a blocking script, the runtime separates every stage across **bounded queues** (`packet_queue` → `flow_queue` → `alert_queue`) backed by typed Pydantic/dataclass contracts, SQLite WAL persistence, and live WebSocket telemetry.

---

## 🧭 Pipeline Architecture

```mermaid
flowchart LR
    A["Ingestion Layer<br/>Scapy Live Sniffer / CSV & PCAP Replay / Attack Lab"] -->|"Bounded Queue<br/>(drop_oldest / drop_newest)"| B["FlowAggregator<br/>Sliding-Window (27 Features)"]
    B -->|"Bounded Flow Queue"| C["Hybrid DetectionEngine<br/>Isolation Forest + XGB / RF / HGB + Rules"]
    C -->|"Confidence >= XAI Threshold"| D["Explainable AI<br/>SHAP + LIME + 4-Part Narrative"]
    D --> E["AlertRouter & PolicyEngine<br/>60s Deduplication + Safe Dry-Run"]
    E --> F["SQLite (WAL)<br/>Sessions, Alerts, XAI, Blocks, Stats"]
    E --> G["FastAPI + /ws/telemetry<br/>Guided Guardian SOC Dashboard"]
```

---

## ✨ Key Features

- **🎨 Guided Guardian SOC Dashboard (`ui/soc_dashboard/`):**
  - Calm dark-mode security dashboard designed to be immediately understandable without deep security jargon
  - Dynamic **Network Health Banner** (*All Clear* vs *Warning / Urgent Attention Needed*), plain-English KPI cards with hover `?` tooltips, and live `pkt/s` / `KB/s` pulse chart over `/ws/telemetry`
  - **Live Threat Story Cards** paired with a **4-Tab Interactive XAI Modal** (*1. What Happened*, *2. Why AI Flagged It (SHAP & LIME)*, *3. Normal vs. Alert Bars*, *4. What To Do Next*)
  - Built-in **Test Attack Lab** buttons (*Port Scan*, *SYN Flood*, *DDoS Overload*, *SSH Brute-Force*, *Normal Web Burst*) plus one-click deterministic replay of `scripts/sample_traffic.csv`
- **🧠 Hybrid ML Detection Engine (`models/`):**
  - **Unsupervised Baseline (`train_baseline.py`):** `IsolationForest` calibrated on normal traffic to flag zero-day behavioral outliers
  - **Supervised Ensemble (`train_classifiers.py`):** `XGBoost`, `RandomForest`, `HistGradientBoosting`, plus optional PyTorch `LSTM` (`[dl]` extra)
  - **Heuristic Safety Rules (`engine.py`):** Configurable thresholds for port scans, SYN/ACK floods, high-rate DDoS, and SSH brute-force
  - **Manifest-Locked Alignment (`vectorizer.py`):** Every saved model artifact stores its exact `feature_names`, scaler, evaluation metrics, and normal baseline distributions in `models/artifacts/`
- **🔍 Threshold-Gated Explainable AI (`explainability/`):**
  - Runs **SHAP** (`TreeExplainer` / `KernelExplainer`) and **LIME** (`LimeTabularExplainer`) only on flagged flows above `CTDF_XAI__TRIGGER_THRESHOLD` to keep real-time latency low
  - Converts raw feature contributions into a 4-part plain-English report (`narrative`, `why_flagged`, `normal_vs_alert`, `remediation`)
- **⚡ Non-Blocking Pipeline & Flow Engineering (`features/`):**
  - Bounded LRU sliding-window `FlowAggregator` computes **27 behavioral features** (packet/byte rates, packet size stats, inter-arrival timing, TCP SYN/ACK/RST/FIN/PSH dynamics, port diversity & Shannon entropy, SSH port ratio)
  - Supports both async event-loop offloading and optional `ProcessPoolExecutor` multi-worker inference
- **📡 Cross-Platform Ingestion (`ingestion/`):**
  - **Deterministic Replay Mode (`replay_loader.py`):** Streams `.csv`, `.pcap`, and `.pcapng` files chronologically with **zero root/admin privileges** (default startup posture)
  - **Live Packet Capture (`live_sniffer.py`):** Cross-platform Scapy capture selecting `libpcap` on Linux/Kali and `Npcap` on Windows
- **🛡️ Safe Dry-Run Policy Engine & Deduplication (`response/`):**
  - **Time-Window Deduplication (`router.py`):** Collapses repeated alerts per `(src_ip, dst_ip, threat_category)` within `60s`, escalating severity/confidence cleanly
  - **Dry-Run-First Containment (`policy_engine.py`):** Defaults to `dry_run=true` (`simulated_block`) and enforces loopback/host IP allowlists (`protected_ips`, `protected_cidrs`) to prevent accidental self-lockout; builds `nftables` / `iptables` commands on Linux and `netsh` commands on Windows
  - **Optional Alerting (`notifiers.py`):** Async webhook POST and SMTP TLS email dispatchers
- **💾 Persistent SQLite Store (`storage/`):**
  - Async `aiosqlite` repository with WAL mode storing capture `sessions`, `alerts`, `xai_explanations`, `blocked_ips`, and `traffic_stats`

---

## 🖼️ Dashboard & Detection States

| Dashboard State | Visual Indicator | When It Appears |
| :--- | :--- | :--- |
| **All Clear** | Emerald health banner & calm baseline chart | Normal traffic below detection thresholds or all alerts reviewed |
| **Warning** | Amber banner + Story Card alert stream | Medium/High-risk probes (e.g., *Port Scan*, *SSH Brute-Force*) |
| **Urgent Attention** | Rose banner + auto-highlighted remediation | Critical bursts (e.g., *SYN Flood*, *DDoS Overload*) |
| **Safe Dry-Run ON** | Green shield badge in header & block panel | Default containment posture — logs policy commands without modifying host firewall |

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Configuration & Contracts** | `pydantic` v2, `pydantic-settings`, `python-dotenv`, Python `dataclasses` |
| **Packet Ingestion** | `scapy` (`libpcap` on Linux/Kali, `Npcap` on Windows), offline `PcapReader`, CSV Replay |
| **Feature & ML Pipeline** | `numpy`, `pandas`, `scikit-learn` (`IsolationForest`, `RandomForest`, `HistGradientBoosting`), `xgboost`, `joblib`, optional `torch` (LSTM) |
| **Explainable AI (XAI)** | `shap` (`TreeExplainer` / `KernelExplainer`), `lime` (`LimeTabularExplainer`) |
| **Backend & Real-Time Stream** | `fastapi`, `uvicorn`, `websockets`, `httpx` |
| **Storage & Containment** | `aiosqlite` (SQLite WAL), `nftables` / `iptables` (Linux), `netsh` (Windows) |
| **Dashboard UI** | Vanilla HTML5, CSS3 Dark Theme, Canvas Telemetry Charts, WebSocket Client |
| **Testing & Tooling** | `pytest`, `pytest-asyncio`, `ruff`, `mypy` |

---

## 📂 Project Structure

```text
Real time cyber threat detection/
├── pyproject.toml                        # Dependencies, optional [dl]/[dev] extras, pytest/ruff/mypy config
├── .env.example                          # Typed environment template (CTDF_* overrides)
├── .gitignore                            # Excludes .env, .venv/, *.sqlite3, models/artifacts/*
├── README.md
│
├── config/
│   ├── __init__.py
│   └── settings.py                       # Typed Settings + runtime OS/interface/firewall detection
│
├── schemas/
│   ├── __init__.py
│   └── telemetry.py                      # PacketEvent, FlowFeatures, ThreatAlert, XaiReport, PolicyDecision
│
├── ingestion/
│   ├── __init__.py
│   ├── live_sniffer.py                   # Cross-platform Scapy capture (libpcap / Npcap)
│   └── replay_loader.py                  # Deterministic CSV & offline PCAP/PCAPNG replay (no root needed)
│
├── features/
│   ├── __init__.py
│   ├── flow_aggregator.py                # Bounded LRU sliding-window flow state & 27 behavioral metrics
│   └── vectorizer.py                     # Manifest-locked feature alignment, scaling & baseline stats
│
├── models/
│   ├── __init__.py
│   ├── engine.py                         # Unified DetectionEngine (Isolation Forest + supervised + rules)
│   ├── artifacts/                        # Saved models, scalers & manifests (gitignored)
│   └── training/
│       ├── __init__.py
│       ├── train_baseline.py             # Isolation Forest normal-traffic calibration
│       ├── train_classifiers.py          # XGBoost, Random Forest, HistGradientBoosting, optional LSTM
│       └── evaluate.py                   # Accuracy, Precision, Recall, FPR, latency & confusion matrix
│
├── explainability/
│   ├── __init__.py
│   ├── shap_explainer.py                 # On-demand SHAP feature attributions
│   ├── lime_explainer.py                 # On-demand LIME local surrogate weights
│   └── narrative.py                      # 4-part plain-English report (narrative/why/comparison/remediation)
│
├── response/
│   ├── __init__.py
│   ├── router.py                         # Severity/confidence normalization & time-window deduplication
│   ├── policy_engine.py                  # Safe dry-run simulation vs. nftables / iptables / netsh
│   └── notifiers.py                      # Optional async webhook & SMTP email notifications
│
├── storage/
│   ├── __init__.py
│   ├── migrations.sql                    # SQLite schema (sessions, alerts, xai_explanations, blocked_ips, stats)
│   └── sqlite_store.py                   # Async aiosqlite WAL repository
│
├── api/
│   ├── __init__.py
│   ├── app.py                            # FastAPI lifespan & bounded async/multiprocessing pipeline orchestrator
│   ├── routes.py                         # REST endpoints (alerts, XAI, policy, models, capture, simulation)
│   └── stream.py                         # Non-blocking WebSocket live telemetry & alert broadcaster
│
├── ui/
│   └── soc_dashboard/
│       ├── index.html                    # Guided Guardian live SOC dashboard
│       ├── styles.css                    # Dark-mode translucent glass UI stylesheet
│       ├── app.js                        # Live WebSocket client, Canvas chart & 4-tab XAI modal
│       └── preview_options.html          # Standalone 4-layout UI comparison preview
│
├── scripts/
│   ├── simulate_attacks.py               # Controlled lab simulator (Port Scan, SYN Flood, DDoS, SSH Brute-Force)
│   └── sample_traffic.csv                # Deterministic 241-packet sample capture for instant replay
│
└── tests/
    ├── __init__.py
    ├── test_flow_aggregator.py           # Sliding-window, replay & vectorizer unit tests
    ├── test_router_dedupe.py             # Deduplication, dry-run guards, cross-platform cmd & SQLite tests
    └── test_engine_inference.py          # Training, hybrid inference, SHAP/LIME XAI & FastAPI/WS tests
```

---

## 🚀 Installation & Setup

### 1. Navigate to the Project Directory
```bash
git clone https://github.com/santosh23i/Real-Time-Cyber-Threat-Detection-Framework.git
cd "Real-Time-Cyber-Threat-Detection-Framework"
```

### 2. System Prerequisites
- **Linux / Kali Linux:**
  - Replay & dashboard simulation require **no system privileges**.
  - For live packet sniffing (`live_sniffer.py`), ensure `libpcap` is installed and run with `sudo` or grant Python `CAP_NET_RAW,CAP_NET_ADMIN`.
- **Windows:**
  - Replay & dashboard simulation work out of the box.
  - For live capture, install [Npcap](https://npcap.com/) (in WinPcap API-compatible mode) and run the terminal as **Administrator**.

### 3. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```
*(Optional Deep Learning support for the LSTM classifier: `pip install -e ".[dl,dev]"`)*

### 4. Configure `.env` (Optional)
```bash
cp .env.example .env
```
Key settings in `.env` (nested keys use `CTDF_<SECTION>__<KEY>`):
- `CTDF_CAPTURE__MODE` — Default `replay` (no root/admin needed; switch to `live` for interface sniffing)
- `CTDF_RESPONSE__DRY_RUN` — Default `true` (safe simulation mode; never modifies host firewall rules)
- `CTDF_MODEL__ACTIVE_CLASSIFIER` — Default `ensemble` (`xgboost`, `random_forest`, `hist_gradient_boosting`, `lstm`, or `ensemble`)
- `CTDF_XAI__TRIGGER_THRESHOLD` — Default `0.60` (runs SHAP & LIME only on flagged flows above threshold)
- `CTDF_NOTIFICATIONS__WEBHOOK_ENABLED` / `CTDF_NOTIFICATIONS__EMAIL_ENABLED` — Optional alert dispatchers

### 5. Train Baseline & Supervised Models
```bash
python -m models.training.train_classifiers --samples-per-class 300
```
*(Generates `isolation_forest`, `xgboost`, `random_forest`, `hist_gradient_boosting`, scalers, XAI background sample, and versioned manifests inside `models/artifacts/`.)*

### 6. Launch the SOC Dashboard
```bash
uvicorn api.app:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000/`** in your browser:
- Trigger simulated threats (**Port Scan**, **SYN Flood**, **DDoS Overload**, **SSH Brute-Force**, **Normal Web Burst**) or click **▶ Replay Sample Capture** (`scripts/sample_traffic.csv`).
- Click **Why did AI flag this?** on any alert card to inspect interactive SHAP & LIME attributions, normal-vs-alert bars, and plain-English remediation steps.

---

## 🧪 CLI Simulation & Testing

| Task | Command |
| :--- | :--- |
| **Calibrate Isolation Forest Only** | `python -m models.training.train_baseline --samples 600` |
| **Train All Models (+ Optional LSTM)** | `python -m models.training.train_classifiers --samples-per-class 300 --include-lstm` |
| **Generate Attack Replay CSV** | `python -m scripts.simulate_attacks --attack syn_flood --out-csv scripts/syn_test.csv` |
| **Trigger Simulation Against Running API** | `python -m scripts.simulate_attacks --attack port_scan --api-url http://127.0.0.1:8000` |
| **Run Full Test Suite** | `pytest -v` |

---

## 🔌 REST API & WebSocket Reference

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/health` | Runtime health, OS/interface/firewall detection & loaded model count |
| `GET /api/stats/overview` & `GET /api/stats/history` | Live counters, bounded queue depths & time-series telemetry history |
| `GET /api/alerts` & `GET /api/alerts/{alert_id}` | Paginated/filterable alerts and full detection breakdowns |
| `GET /api/alerts/{alert_id}/xai` | Stored or on-demand SHAP/LIME `XaiReport` |
| `POST /api/alerts/{alert_id}/acknowledge` | Mark an alert reviewed |
| `GET /api/blocked-ips`, `POST /api/policy/block`, `POST /api/policy/unblock` | View or manage simulated/active IP blocks with anti-lockout guards |
| `POST /api/policy/dry-run` | Toggle safe dry-run mode at runtime |
| `GET /api/models` & `POST /api/models/train` | Inspect loaded manifests/metrics or retrain and hot-reload models |
| `POST /api/capture/replay`, `POST /api/capture/live`, `POST /api/capture/stop` | Control CSV/PCAP replay or cross-platform live Scapy sniffing |
| `POST /api/simulate/{attack_type}` | Inject `port_scan`, `syn_flood`, `ddos`, `ssh_brute_force`, or `benign` bursts |
| `WS /ws/telemetry` | Live stream of `telemetry`, `alert`, `alert_update`, `policy`, and `session` events |

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-feature`).
3. Run tests (`pytest -v`) and ensure clean formatting.
4. Commit your changes and open a Pull Request.

---

## 👨‍💻 Author

**Santosh Ingle**
- GitHub: https://github.com/santosh23i

---

## 📄 License

This project is licensed under the **MIT License** — intended for security research, defensive engineering, and educational purposes. Always run attack simulations only against authorized lab environments.
