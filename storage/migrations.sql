-- SQLite schema for Real-Time Cyber Threat Detection Framework

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    interface TEXT,
    replay_source TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL,
    packets_processed INTEGER NOT NULL DEFAULT 0,
    flows_evaluated INTEGER NOT NULL DEFAULT 0,
    alerts_generated INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    session_id TEXT,
    flow_id TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    src_ip TEXT NOT NULL,
    dst_ip TEXT NOT NULL,
    src_port INTEGER,
    dst_port INTEGER,
    protocol TEXT NOT NULL,
    threat_category TEXT NOT NULL,
    severity TEXT NOT NULL,
    confidence REAL NOT NULL,
    scores_json TEXT NOT NULL,
    flow_summary_json TEXT,
    dedup_count INTEGER NOT NULL DEFAULT 1,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    policy_action TEXT NOT NULL,
    is_dry_run INTEGER NOT NULL DEFAULT 1,
    acknowledged INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS xai_explanations (
    report_id TEXT PRIMARY KEY,
    alert_id TEXT NOT NULL UNIQUE,
    generated_at TEXT NOT NULL,
    method TEXT NOT NULL,
    computation_time_ms REAL NOT NULL,
    top_features_json TEXT NOT NULL,
    comparisons_json TEXT NOT NULL,
    remediation_steps_json TEXT NOT NULL,
    shap_base_value REAL,
    lime_intercept REAL,
    lime_local_prediction REAL,
    narrative TEXT NOT NULL,
    why_flagged TEXT NOT NULL,
    normal_vs_alert TEXT NOT NULL,
    remediation TEXT NOT NULL,
    FOREIGN KEY (alert_id) REFERENCES alerts (alert_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS blocked_ips (
    ip TEXT PRIMARY KEY,
    reason TEXT NOT NULL,
    blocked_at TEXT NOT NULL,
    expires_at TEXT,
    dry_run INTEGER NOT NULL DEFAULT 1,
    backend TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    alert_id TEXT
);

CREATE TABLE IF NOT EXISTS traffic_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    session_id TEXT,
    packets_per_sec REAL NOT NULL,
    bytes_per_sec REAL NOT NULL,
    active_flows INTEGER NOT NULL,
    total_packets INTEGER NOT NULL,
    total_bytes INTEGER NOT NULL,
    total_alerts INTEGER NOT NULL,
    active_blocked_ips INTEGER NOT NULL,
    dropped_packets INTEGER NOT NULL,
    avg_inference_ms REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_alerts_detected_at ON alerts (detected_at DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_src_ip ON alerts (src_ip);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts (severity);
CREATE INDEX IF NOT EXISTS idx_alerts_category ON alerts (threat_category);
CREATE INDEX IF NOT EXISTS idx_xai_alert_id ON xai_explanations (alert_id);
CREATE INDEX IF NOT EXISTS idx_blocked_active ON blocked_ips (active);
CREATE INDEX IF NOT EXISTS idx_stats_timestamp ON traffic_stats (timestamp DESC);
