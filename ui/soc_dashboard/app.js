/* Option 1 — Plain-English Guided Guardian SOC Client */

const THREAT_LABELS = {
  port_scan: { title: "Port Scan", friendly: "Door Checking (Port Scan)" },
  syn_flood: { title: "SYN Flood", friendly: "Handshake Jamming (SYN Flood)" },
  ddos: { title: "DDoS Overload", friendly: "Traffic Overload (DDoS)" },
  ssh_brute_force: { title: "SSH Brute-Force", friendly: "Password Guessing (SSH Brute-Force)" },
  anomalous_traffic: { title: "Unusual Traffic", friendly: "Unusual Network Behavior" },
  benign: { title: "Normal Traffic", friendly: "Normal Web Traffic" },
};

const appState = {
  platform: null,
  captureActive: false,
  dryRun: true,
  alerts: [],
  blockedIps: [],
  models: [],
  chartMetric: "pps",
  ppsHistory: [],
  kbpsHistory: [],
  liveStats: {
    packets_per_sec: 0,
    bytes_per_sec: 0,
    active_flows: 0,
    total_packets: 0,
    total_bytes: 0,
    total_alerts: 0,
    active_blocked_ips: 0,
    dropped_packets: 0,
    avg_inference_ms: 0,
  },
  modalAlertId: null,
  modalTab: "what",
  filterSearch: "",
  filterSeverity: "all",
  unackedOnly: false,
};

let wsConn = null;
let wsReconnectTimer = null;

function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showToast(message) {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.classList.add("visible");
  clearTimeout(window.__ctdfToastTimer);
  window.__ctdfToastTimer = setTimeout(() => el.classList.remove("visible"), 3400);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const body = await resp.json();
      detail = body.detail || JSON.stringify(body);
    } catch (_) {}
    throw new Error(detail);
  }
  return resp.json();
}

function formatTimeAgo(isoString) {
  const ts = Date.parse(isoString);
  if (Number.isNaN(ts)) return "Just now";
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 10) return "Just now";
  if (diffSec < 60) return `${diffSec}s ago`;
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}h ago`;
}

function formatPlainHeadline(alert) {
  const info = THREAT_LABELS[alert.threat_category] || THREAT_LABELS.anomalous_traffic;
  const pct = Math.round((alert.confidence || 0) * 100);
  const flow = alert.flow_summary;

  if (alert.threat_category === "port_scan") {
    const ports = flow ? flow.unique_dst_ports : "multiple";
    return `${alert.src_ip} checked ${ports} network doors rapidly — ${info.title} (${pct}% sure)`;
  }
  if (alert.threat_category === "syn_flood") {
    const syns = flow ? flow.syn_count : "many";
    return `${alert.src_ip} flooded port ${alert.dst_port || 80} with ${syns} half-open requests — ${info.title} (${pct}% sure)`;
  }
  if (alert.threat_category === "ddos") {
    const rate = flow ? Math.round(flow.packet_rate).toLocaleString() : "high";
    return `${alert.src_ip} blasted ${rate} packets/sec at port ${alert.dst_port || 443} — ${info.title} (${pct}% sure)`;
  }
  if (alert.threat_category === "ssh_brute_force") {
    const pkts = flow ? flow.packet_count : "repeated";
    return `${alert.src_ip} made ${pkts} rapid login tries on SSH port ${alert.dst_port || 22} — ${info.title} (${pct}% sure)`;
  }
  return `${alert.src_ip} showed unusual traffic toward ${alert.dst_ip} — ${info.title} (${pct}% sure)`;
}

function isIpBlocked(ip) {
  return appState.blockedIps.some((rec) => rec.ip === ip && rec.active !== false);
}

// ============================================================================
// Initial Hydration & WebSocket Stream
// ============================================================================
async function loadInitialState() {
  try {
    const [health, overview, history, alerts, blocked, models] = await Promise.all([
      apiJson("/api/health"),
      apiJson("/api/stats/overview"),
      apiJson("/api/stats/history?limit=32"),
      apiJson("/api/alerts?limit=60&include_xai=true"),
      apiJson("/api/blocked-ips?active_only=true"),
      apiJson("/api/models"),
    ]);

    appState.platform = health.platform;
    appState.dryRun = Boolean(health.platform?.dry_run);
    appState.captureActive = Boolean(health.capture_active);
    appState.liveStats = overview.live || appState.liveStats;
    appState.alerts = Array.isArray(alerts) ? alerts : [];
    appState.blockedIps = Array.isArray(blocked) ? blocked : [];
    appState.models = models.models || [];

    const hist = Array.isArray(history) ? history : [];
    appState.ppsHistory = hist.map((item) => Math.round(item.packets_per_sec || 0));
    appState.kbpsHistory = hist.map((item) => Math.round((item.bytes_per_sec || 0) / 1024));
    if (appState.ppsHistory.length === 0) {
      appState.ppsHistory = [0, 0];
      appState.kbpsHistory = [0, 0];
    }

    renderAll();
  } catch (err) {
    showToast(`Failed to load initial dashboard data: ${err.message}`);
  }
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${window.location.host}/ws/telemetry`;
  setWsStatus("connecting", "Connecting...");

  wsConn = new WebSocket(wsUrl);
  wsConn.onopen = () => {
    setWsStatus("live", "Live Connected");
  };

  wsConn.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      handleWsEvent(msg);
    } catch (_) {}
  };

  wsConn.onclose = () => {
    setWsStatus("connecting", "Reconnecting...");
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = setTimeout(connectWebSocket, 2000);
  };

  wsConn.onerror = () => {
    try { wsConn.close(); } catch (_) {}
  };
}

function setWsStatus(mode, text) {
  const pill = document.getElementById("ws-status-pill");
  const textEl = document.getElementById("ws-status-text");
  pill.className = `status-pill ${mode === "live" ? "pill-live" : "pill-connecting"}`;
  textEl.textContent = text;
}

function handleWsEvent(msg) {
  if (!msg || !msg.type) return;

  if (msg.type === "telemetry" && msg.data) {
    appState.liveStats = msg.data;
    appState.ppsHistory.push(Math.round(msg.data.packets_per_sec || 0));
    appState.kbpsHistory.push(Math.round((msg.data.bytes_per_sec || 0) / 1024));
    if (appState.ppsHistory.length > 36) appState.ppsHistory.shift();
    if (appState.kbpsHistory.length > 36) appState.kbpsHistory.shift();
    renderKpis();
    drawTelemetryChart();
    return;
  }

  if ((msg.type === "alert" || msg.type === "alert_update") && msg.data) {
    upsertLocalAlert(msg.data);
    renderHealthBanner();
    renderAlertsFeed();
    renderKpis();
    if (msg.type === "alert") {
      const info = THREAT_LABELS[msg.data.threat_category] || THREAT_LABELS.anomalous_traffic;
      showToast(`AI Alert: ${info.title} from ${msg.data.src_ip}`);
    }
    return;
  }

  if (msg.type === "policy" && msg.data) {
    refreshBlockedIps();
    if (msg.data.message) showToast(msg.data.message);
    return;
  }

  if (msg.type === "session" && msg.data) {
    appState.captureActive = msg.data.status === "running";
    renderCaptureButtons();
  }
}

function upsertLocalAlert(incoming) {
  const idx = appState.alerts.findIndex((item) => item.alert_id === incoming.alert_id);
  if (idx >= 0) {
    appState.alerts[idx] = incoming;
  } else {
    appState.alerts.unshift(incoming);
    if (appState.alerts.length > 100) appState.alerts.pop();
  }
}

async function refreshBlockedIps() {
  try {
    appState.blockedIps = await apiJson("/api/blocked-ips?active_only=true");
    renderBlockedList();
    renderAlertsFeed();
    renderKpis();
  } catch (_) {}
}

// ============================================================================
// Renderers (Option 1: Plain-English Guided Guardian)
// ============================================================================
function renderAll() {
  renderTopStatus();
  renderHealthBanner();
  renderKpis();
  renderCaptureButtons();
  renderAlertsFeed();
  renderBlockedList();
  renderModelsBreakdown();
  drawTelemetryChart();
}

function renderTopStatus() {
  const plat = appState.platform;
  if (plat) {
    const osLabel = plat.is_kali ? "Kali Linux" : plat.os.toUpperCase();
    document.getElementById("platform-subtitle").textContent =
      `Running on ${osLabel} • Interface: ${plat.default_interface} • Firewall: ${plat.firewall_backend}`;
  }

  const dryBtn = document.getElementById("dry-run-toggle-btn");
  const dryLabel = document.getElementById("dry-run-label");
  if (appState.dryRun) {
    dryBtn.className = "status-pill pill-dryrun";
    dryLabel.textContent = "Safe Dry-Run ON";
  } else {
    dryBtn.className = "status-pill pill-armed";
    dryLabel.textContent = "Live Firewall ARMED";
  }

  const modelsPill = document.getElementById("models-pill");
  const activeCount = appState.models.filter((m) => m.active).length;
  modelsPill.textContent = activeCount > 0 ? `${activeCount} AI Models Ready` : "Rules-Only Fallback";
}

function renderCaptureButtons() {
  const stopBtn = document.getElementById("stop-capture-btn");
  stopBtn.style.display = appState.captureActive ? "inline-flex" : "none";
}

function renderHealthBanner() {
  const banner = document.getElementById("health-banner");
  const iconEl = document.getElementById("health-icon");
  const titleEl = document.getElementById("health-title");
  const descEl = document.getElementById("health-desc");
  const actionsEl = document.getElementById("health-actions");

  const unacked = appState.alerts.filter((a) => !a.acknowledged);
  if (unacked.length === 0) {
    banner.className = "health-banner calm";
    iconEl.textContent = "🛡️";
    titleEl.textContent = "All Clear — Your Network Traffic Looks Normal";
    descEl.textContent =
      "The AI guardian is watching traffic patterns in real time. No unreviewed suspicious spikes are active.";
    actionsEl.innerHTML = "";
    return;
  }

  const top = unacked[0];
  const info = THREAT_LABELS[top.threat_category] || THREAT_LABELS.anomalous_traffic;
  const isCritical = top.severity === "critical";

  banner.className = `health-banner ${isCritical ? "danger" : "warn"}`;
  iconEl.textContent = isCritical ? "🚨" : "⚠️";
  titleEl.textContent = isCritical
    ? `Urgent Attention Needed: ${info.friendly} Detected`
    : `Warning: Unusual ${info.title} Activity Detected`;
  descEl.textContent =
    top.xai_report?.narrative ||
    formatPlainHeadline(top);

  actionsEl.innerHTML = `
    <button class="btn btn-primary" type="button" onclick="openXaiModal('${esc(top.alert_id)}', 'what')">
      Why did AI flag this?
    </button>
    <button class="btn" type="button" onclick="acknowledgeAllActive()">
      Acknowledge All (${unacked.length})
    </button>
  `;
}

function renderKpis() {
  const unackedCount = appState.alerts.filter((a) => !a.acknowledged).length;
  const unackedEl = document.getElementById("kpi-unacked");
  unackedEl.textContent = unackedCount;
  unackedEl.className = `kpi-value ${unackedCount > 0 ? "kpi-amber" : "kpi-emerald"}`;

  const totalAlerts = Math.max(appState.alerts.length, appState.liveStats.total_alerts || 0);
  document.getElementById("kpi-total-alerts").textContent = `${totalAlerts} total recorded`;

  const blockedCount = Math.max(
    appState.blockedIps.length,
    appState.liveStats.active_blocked_ips || 0
  );
  document.getElementById("kpi-blocked").textContent = blockedCount;
  document.getElementById("kpi-blocked-mode").textContent = appState.dryRun
    ? "Dry-Run simulation active"
    : "Host firewall enforcement active";

  document.getElementById("kpi-pps").textContent = Math.round(appState.liveStats.packets_per_sec || 0);
  document.getElementById("kpi-active-flows").textContent = `${appState.liveStats.active_flows || 0} active conversations`;

  const kbps = Math.round((appState.liveStats.bytes_per_sec || 0) / 1024);
  document.getElementById("kpi-kbps").textContent = kbps;
  document.getElementById("kpi-total-packets").textContent = `${(appState.liveStats.total_packets || 0).toLocaleString()} packets watched`;

  document.getElementById("avg-latency-text").textContent =
    `AI Inference: ${(appState.liveStats.avg_inference_ms || 0).toFixed(2)} ms`;
  document.getElementById("dropped-pkts-text").textContent =
    `Queue Dropped: ${appState.liveStats.dropped_packets || 0}`;
}

function renderAlertsFeed() {
  const feedEl = document.getElementById("alerts-feed");
  const q = appState.filterSearch.trim().toLowerCase();

  const filtered = appState.alerts.filter((a) => {
    if (appState.unackedOnly && a.acknowledged) return false;
    if (appState.filterSeverity !== "all" && a.severity !== appState.filterSeverity) return false;
    if (q) {
      const hay = `${a.src_ip} ${a.dst_ip} ${a.threat_category}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (filtered.length === 0) {
    feedEl.innerHTML = `<div class="empty-state">No alerts match the current filter. Trigger an attack simulation above to test live detection.</div>`;
    return;
  }

  feedEl.innerHTML = filtered
    .map((a) => {
      const blocked = isIpBlocked(a.src_ip);
      const reasonText =
        a.xai_report?.why_flagged ||
        (a.scores?.triggered_rules?.length
          ? `Matched detection rules: ${a.scores.triggered_rules.join(", ")}.`
          : "Detected by hybrid ML anomaly and supervised ensemble scoring.");

      return `
        <article class="story-card sev-border-${esc(a.severity)} ${a.acknowledged ? "acked" : ""}">
          <div class="story-top">
            <div class="story-meta">
              <span class="sev-badge sev-${esc(a.severity)}">${esc(a.severity)} Risk</span>
              <span>${formatTimeAgo(a.last_seen || a.detected_at)}</span>
              <span>• Grouped ${a.dedup_count || 1}x</span>
            </div>
            <span class="mono" style="font-size:11.5px;color:var(--text-secondary);">
              Target ${esc(a.dst_ip)}:${esc(a.dst_port || 0)}/${esc(a.protocol)}
            </span>
          </div>

          <div class="story-headline">${esc(formatPlainHeadline(a))}</div>
          <div class="story-body">${esc(reasonText)}</div>

          <div class="story-footer">
            <div class="story-btn-group">
              <button class="btn btn-primary btn-sm" type="button" onclick="openXaiModal('${esc(a.alert_id)}', 'what')">
                Why did AI flag this?
              </button>
              <button class="btn btn-sm" type="button" onclick="openXaiModal('${esc(a.alert_id)}', 'compare')">
                Normal vs. Alert
              </button>
            </div>
            <div class="story-btn-group">
              ${
                blocked
                  ? `<button class="btn btn-emerald btn-sm" type="button" onclick="unblockIp('${esc(a.src_ip)}')">Blocked Safely ✓</button>`
                  : `<button class="btn btn-danger btn-sm" type="button" onclick="blockIp('${esc(a.src_ip)}', '${esc(a.threat_category)} containment')">Block Sender (${appState.dryRun ? "Dry-Run" : "Live"})</button>`
              }
              ${
                !a.acknowledged
                  ? `<button class="btn btn-sm" type="button" onclick="acknowledgeSingle('${esc(a.alert_id)}')">Mark Reviewed</button>`
                  : ""
              }
            </div>
          </div>
        </article>
      `;
    })
    .join("");
}

function renderBlockedList() {
  const container = document.getElementById("blocked-list");
  if (!appState.blockedIps.length) {
    container.innerHTML = `<div class="empty-state">No senders are currently blocked.</div>`;
    return;
  }

  container.innerHTML = appState.blockedIps
    .map(
      (b) => `
      <div class="blocked-item">
        <div>
          <div class="mono" style="font-size:13px;font-weight:700;">${esc(b.ip)}</div>
          <div style="font-size:11.5px;color:var(--text-secondary);">
            ${esc(b.reason)} • ${b.dry_run ? "Dry-Run" : esc(b.backend)}
          </div>
        </div>
        <button class="btn btn-sm" type="button" onclick="unblockIp('${esc(b.ip)}')">Unblock</button>
      </div>
    `
    )
    .join("");
}

function renderModelsBreakdown() {
  const el = document.getElementById("models-breakdown");
  if (!appState.models.length) {
    el.innerHTML = `<div class="empty-state">No trained ML artifacts loaded yet. Click "Retrain AI Models" above to calibrate Isolation Forest + XGBoost/RF/HGB.</div>`;
    return;
  }
  el.innerHTML = appState.models
    .map((m) => {
      const acc = m.metrics?.accuracy != null ? `${(m.metrics.accuracy * 100).toFixed(1)}% acc` : "Calibrated";
      const lat = m.metrics?.avg_inference_latency_ms != null ? `${m.metrics.avg_inference_latency_ms.toFixed(2)}ms` : "";
      return `
        <div class="model-row">
          <div>
            <strong>${esc(m.name)}</strong>
            <span style="font-size:11px;color:var(--text-muted);margin-left:6px;">(${m.features} features)</span>
          </div>
          <span class="mono" style="font-size:11.5px;color:#6ee7b7;">${esc(acc)} ${esc(lat)}</span>
        </div>
      `;
    })
    .join("");
}

// ============================================================================
// Telemetry Canvas Line Chart
// ============================================================================
function drawTelemetryChart() {
  const canvas = document.getElementById("telemetry-chart");
  if (!canvas) return;
  const series = appState.chartMetric === "pps" ? appState.ppsHistory : appState.kbpsHistory;
  const unit = appState.chartMetric === "pps" ? "pkt/s" : "KB/s";
  const stroke = appState.chartMetric === "pps" ? "#38bdf8" : "#10b981";
  const fill = appState.chartMetric === "pps" ? "rgba(56, 189, 248, 0.16)" : "rgba(16, 185, 129, 0.16)";

  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(260, Math.floor(rect.width));
  const h = 165;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const padL = 44, padR = 12, padT = 14, padB = 20;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const safeSeries = series.length >= 2 ? series : [0, ...series, 0];
  const maxVal = Math.max(50, ...safeSeries) * 1.15;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b";
  ctx.font = "11px sans-serif";
  for (let i = 0; i <= 3; i++) {
    const y = padT + (plotH * i) / 3;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(maxVal * (1 - i / 3))}`, 4, y + 3.5);
  }

  // Calm baseline zone
  const baselineTop = padT + plotH * (1 - Math.min(40, maxVal) / maxVal);
  ctx.fillStyle = "rgba(16, 185, 129, 0.06)";
  ctx.fillRect(padL, baselineTop, plotW, padT + plotH - baselineTop);

  const stepX = plotW / (safeSeries.length - 1);
  ctx.beginPath();
  safeSeries.forEach((val, idx) => {
    const x = padL + idx * stepX;
    const y = padT + plotH * (1 - val / maxVal);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2.4;
  ctx.stroke();

  ctx.lineTo(padL + (safeSeries.length - 1) * stepX, padT + plotH);
  ctx.lineTo(padL, padT + plotH);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();

  const lastVal = safeSeries[safeSeries.length - 1];
  ctx.fillStyle = stroke;
  ctx.font = "bold 11.5px sans-serif";
  ctx.fillText(`${lastVal} ${unit}`, w - 84, padT + 11);
}

// ============================================================================
// Interactive 4-Tab XAI Modal
// ============================================================================
async function openXaiModal(alertId, tab = "what") {
  let alert = appState.alerts.find((a) => a.alert_id === alertId);
  if (!alert) return;

  appState.modalAlertId = alertId;
  appState.modalTab = tab;

  // Fetch XAI on-demand if not yet attached
  if (!alert.xai_report) {
    try {
      const report = await apiJson(`/api/alerts/${encodeURIComponent(alertId)}/xai`);
      alert = { ...alert, xai_report: report };
      upsertLocalAlert(alert);
    } catch (err) {
      showToast(`Could not load detailed XAI report: ${err.message}`);
    }
  }

  const info = THREAT_LABELS[alert.threat_category] || THREAT_LABELS.anomalous_traffic;
  const sevEl = document.getElementById("xai-modal-sev");
  sevEl.className = `sev-badge sev-${alert.severity}`;
  sevEl.textContent = `${alert.severity.toUpperCase()} RISK • ${Math.round(alert.confidence * 100)}% SURE`;
  document.getElementById("xai-modal-title").textContent = `${info.friendly} from ${alert.src_ip}`;

  const method = alert.xai_report?.method ? alert.xai_report.method.toUpperCase() : "HYBRID";
  const ms = alert.xai_report?.computation_time_ms != null ? `${alert.xai_report.computation_time_ms.toFixed(1)}ms` : "";
  document.getElementById("xai-modal-method").textContent = `${method} XAI ${ms ? "• " + ms : ""}`;

  switchXaiTab(tab);
  document.getElementById("xai-modal").classList.add("open");
}

function closeXaiModal() {
  appState.modalAlertId = null;
  document.getElementById("xai-modal").classList.remove("open");
}

function switchXaiTab(tab) {
  appState.modalTab = tab;
  document.querySelectorAll(".modal-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tab);
  });

  const alert = appState.alerts.find((a) => a.alert_id === appState.modalAlertId);
  if (!alert) return;
  const body = document.getElementById("xai-tab-body");
  const xai = alert.xai_report;

  if (tab === "what") {
    const votes = alert.scores?.model_votes || {};
    const voteEntries = Object.entries(votes).map(
      ([name, val]) => `${name} (${Math.round(val * 100)}%)`
    );
    const ifScore = alert.scores?.isolation_forest_score != null
      ? `Isolation Forest (${Math.round(alert.scores.isolation_forest_score * 100)}%)`
      : null;
    if (ifScore) voteEntries.push(ifScore);

    body.innerHTML = `
      <div class="xai-callout">
        <strong style="display:block;margin-bottom:5px;color:#7dd3fc;">Plain-English Summary</strong>
        ${esc(xai?.narrative || formatPlainHeadline(alert))}
      </div>
      <div class="flow-diagram">
        <div>
          <div style="font-size:11px;color:var(--text-muted);">SENDER (SUSPECT)</div>
          <div class="mono" style="font-weight:700;color:#fda4af;font-size:14px;">${esc(alert.src_ip)}</div>
        </div>
        <div style="color:var(--accent-blue);font-weight:700;">──▶ ${esc(alert.protocol)} Port ${esc(alert.dst_port || 0)} ──▶</div>
        <div>
          <div style="font-size:11px;color:var(--text-muted);">TARGET HOST</div>
          <div class="mono" style="font-weight:700;color:#6ee7b7;font-size:14px;">${esc(alert.dst_ip)}</div>
        </div>
        <div>
          <div style="font-size:11px;color:var(--text-muted);">GROUPED COUNT</div>
          <div style="font-weight:700;">${alert.dedup_count || 1}x</div>
        </div>
      </div>
      <div style="font-size:13px;color:var(--text-secondary);">
        <strong style="color:var(--text-primary);">AI Model Consensus:</strong>
        ${esc(voteEntries.join(" • ") || "Rule threshold trigger")}
      </div>
    `;
    return;
  }

  if (tab === "why") {
    const features = xai?.top_features || [];
    const maxImp = Math.max(
      ...features.map((f) => Math.abs(f.shap_value || 0) + Math.abs(f.lime_weight || 0)),
      0.05
    );
    const rowsHtml = features.length
      ? features
          .map((f) => {
            const shapV = f.shap_value ?? 0;
            const limeV = f.lime_weight ?? 0;
            const shapPct = Math.min(100, Math.round((Math.abs(shapV) / maxImp) * 100));
            const limePct = Math.min(100, Math.round((Math.abs(limeV) / maxImp) * 100));
            return `
              <div class="attr-card">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:6px;">
                  <strong style="font-size:13.5px;">${esc(f.display_name)}</strong>
                  <span class="mono" style="font-size:12px;color:#fcd34d;">Observed: ${esc(f.observed_value)} ${esc(f.unit)}</span>
                </div>
                <div class="dual-bar-line">
                  <span style="color:#7dd3fc;">SHAP Push</span>
                  <div class="bar-track"><div class="bar-fill" style="width:${shapPct}%;background:linear-gradient(90deg,#38bdf8,#818cf8);"></div></div>
                  <span class="mono" style="text-align:right;color:#7dd3fc;">${shapV >= 0 ? "+" : ""}${shapV.toFixed(3)}</span>
                </div>
                <div class="dual-bar-line" style="margin-bottom:0;">
                  <span style="color:#c4b5fd;">LIME Weight</span>
                  <div class="bar-track"><div class="bar-fill" style="width:${limePct}%;background:linear-gradient(90deg,#a78bfa,#f472b6);"></div></div>
                  <span class="mono" style="text-align:right;color:#c4b5fd;">${limeV >= 0 ? "+" : ""}${limeV.toFixed(3)}</span>
                </div>
              </div>
            `;
          })
          .join("")
      : `<div class="empty-state">No individual SHAP/LIME feature vectors attached.</div>`;

    body.innerHTML = `
      <div class="xai-callout">
        <strong style="display:block;margin-bottom:4px;color:#7dd3fc;">Why AI Flagged This</strong>
        ${esc(xai?.why_flagged || "Matched anomaly and rule criteria.")}
      </div>
      ${rowsHtml}
    `;
    return;
  }

  if (tab === "compare") {
    const features = xai?.top_features || [];
    const comps = xai?.comparisons || [];
    const compMap = new Map(comps.map((c) => [c.feature_name, c]));

    const barsHtml = features.slice(0, 4).map((f) => {
      const comp = compMap.get(f.feature_name);
      const baseVal = f.baseline_value ?? 0;
      const obsVal = f.observed_value ?? 0;
      const maxVal = Math.max(Math.abs(baseVal), Math.abs(obsVal), 0.01);
      const normW = Math.max(4, Math.round((Math.abs(baseVal) / maxVal) * 100));
      const obsW = Math.max(4, Math.round((Math.abs(obsVal) / maxVal) * 100));
      const factor = comp?.deviation_factor ? `${comp.deviation_factor}x baseline` : "Shifted";

      return `
        <div class="attr-card">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:12.5px;font-weight:700;">
            <span>${esc(f.display_name)}</span>
            <span style="color:#fda4af;">${esc(factor)}</span>
          </div>
          <div class="dual-bar-line">
            <span style="color:#6ee7b7;">Normal</span>
            <div class="bar-track"><div class="bar-fill" style="width:${normW}%;background:#10b981;"></div></div>
            <span class="mono" style="text-align:right;color:#6ee7b7;">${esc(comp?.normal_baseline || baseVal.toFixed(2))}</span>
          </div>
          <div class="dual-bar-line" style="margin-bottom:0;">
            <span style="color:#fda4af;">This Alert</span>
            <div class="bar-track"><div class="bar-fill" style="width:${obsW}%;background:linear-gradient(90deg,#f59e0b,#f43f5e);"></div></div>
            <span class="mono" style="text-align:right;color:#fda4af;">${esc(comp?.observed_value || obsVal.toFixed(2))}</span>
          </div>
        </div>
      `;
    }).join("");

    body.innerHTML = `
      <div class="xai-callout">
        <strong style="display:block;margin-bottom:4px;color:#7dd3fc;">Normal Baseline vs. This Alert</strong>
        ${esc(xai?.normal_vs_alert || "Observed metrics diverged sharply from normal baseline.")}
      </div>
      ${barsHtml}
    `;
    return;
  }

  // Tab 4: What To Do Next
  const steps = xai?.remediation_steps?.length
    ? xai.remediation_steps
    : [xai?.remediation || "Review source IP activity and block if unauthorized."];
  const blocked = isIpBlocked(alert.src_ip);

  body.innerHTML = `
    <ul class="step-list">
      ${steps
        .map(
          (step, idx) =>
            `<li><span class="step-num">${idx + 1}</span><span>${esc(step)}</span></li>`
        )
        .join("")}
    </ul>
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;padding:14px;background:#090e1a;border:1px solid var(--border-subtle);border-radius:12px;">
      <div>
        <div style="font-size:12px;color:var(--text-secondary);">
          Containment Mode: <strong>${appState.dryRun ? "Safe Dry-Run Simulation" : "Live Host Firewall"}</strong>
        </div>
        <div class="mono" style="font-size:12px;color:#7dd3fc;margin-top:3px;">
          Target IP: ${esc(alert.src_ip)}
        </div>
      </div>
      ${
        blocked
          ? `<button class="btn btn-emerald" type="button" onclick="unblockIp('${esc(alert.src_ip)}')">Blocked Safely (Click to Unblock)</button>`
          : `<button class="btn btn-danger" type="button" onclick="blockIp('${esc(alert.src_ip)}', '${esc(alert.threat_category)} remediation')">Block ${esc(alert.src_ip)} (${appState.dryRun ? "Dry-Run" : "Live"})</button>`
      }
    </div>
  `;
}

// ============================================================================
// Backend Action Handlers
// ============================================================================
async function triggerSimulation(attackType) {
  try {
    const res = await apiJson(`/api/simulate/${encodeURIComponent(attackType)}`, {
      method: "POST",
      body: JSON.stringify({ intensity: "medium" }),
    });
    const info = THREAT_LABELS[attackType] || { title: attackType };
    showToast(`Injected ${res.packets_injected} ${info.title} packets into live AI pipeline.`);
  } catch (err) {
    showToast(`Simulation failed: ${err.message}`);
  }
}

async function blockIp(ip, reason) {
  try {
    const decision = await apiJson("/api/policy/block", {
      method: "POST",
      body: JSON.stringify({ ip, reason }),
    });
    showToast(decision.message || `Applied policy action for ${ip}`);
    await refreshBlockedIps();
    if (appState.modalAlertId) switchXaiTab(appState.modalTab);
  } catch (err) {
    showToast(`Block action failed: ${err.message}`);
  }
}

async function unblockIp(ip) {
  try {
    const decision = await apiJson("/api/policy/unblock", {
      method: "POST",
      body: JSON.stringify({ ip, reason: "SOC UI release" }),
    });
    showToast(decision.message || `Unblocked ${ip}`);
    await refreshBlockedIps();
    if (appState.modalAlertId) switchXaiTab(appState.modalTab);
  } catch (err) {
    showToast(`Unblock action failed: ${err.message}`);
  }
}

async function acknowledgeSingle(alertId) {
  try {
    await apiJson(`/api/alerts/${encodeURIComponent(alertId)}/acknowledge`, { method: "POST" });
    const target = appState.alerts.find((a) => a.alert_id === alertId);
    if (target) target.acknowledged = true;
    renderHealthBanner();
    renderAlertsFeed();
    renderKpis();
  } catch (err) {
    showToast(`Acknowledge failed: ${err.message}`);
  }
}

async function acknowledgeAllActive() {
  const unacked = appState.alerts.filter((a) => !a.acknowledged);
  await Promise.all(
    unacked.map((a) =>
      apiJson(`/api/alerts/${encodeURIComponent(a.alert_id)}/acknowledge`, { method: "POST" }).catch(() => null)
    )
  );
  appState.alerts.forEach((a) => { a.acknowledged = true; });
  renderHealthBanner();
  renderAlertsFeed();
  renderKpis();
  showToast("Marked all active alerts as reviewed.");
}

async function toggleDryRun() {
  const nextDryRun = !appState.dryRun;
  if (!nextDryRun) {
    const ok = window.confirm(
      "Disable Safe Dry-Run mode and arm real host firewall rules? Only do this if running elevated and intentionally testing live blocking."
    );
    if (!ok) return;
  }
  try {
    const res = await apiJson("/api/policy/dry-run", {
      method: "POST",
      body: JSON.stringify({ dry_run: nextDryRun }),
    });
    appState.dryRun = Boolean(res.dry_run);
    renderTopStatus();
    renderKpis();
    renderAlertsFeed();
    showToast(appState.dryRun ? "Safe Dry-Run mode enabled." : `Live firewall armed (${res.firewall_backend}).`);
  } catch (err) {
    showToast(`Failed to toggle dry-run: ${err.message}`);
  }
}

async function retrainModels() {
  const btn = document.getElementById("retrain-btn");
  btn.disabled = true;
  btn.textContent = "Training...";
  try {
    await apiJson("/api/models/train", {
      method: "POST",
      body: JSON.stringify({ samples_per_class: 250, include_lstm: false }),
    });
    const models = await apiJson("/api/models");
    appState.models = models.models || [];
    renderTopStatus();
    renderModelsBreakdown();
    showToast("Isolation Forest baseline and ML classifiers retrained & hot-reloaded.");
  } catch (err) {
    showToast(`Training failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Retrain AI Models";
  }
}

async function startSampleReplay() {
  try {
    await apiJson("/api/capture/replay", {
      method: "POST",
      body: JSON.stringify({ file_path: "scripts/sample_traffic.csv", speed: 2.0 }),
    });
    appState.captureActive = true;
    renderCaptureButtons();
    showToast("Started deterministic replay of scripts/sample_traffic.csv.");
  } catch (err) {
    showToast(`Replay start failed: ${err.message}`);
  }
}

async function startLiveCapture() {
  try {
    const sess = await apiJson("/api/capture/live", { method: "POST", body: JSON.stringify({}) });
    appState.captureActive = true;
    renderCaptureButtons();
    showToast(`Live capture started on interface ${sess.interface}.`);
  } catch (err) {
    showToast(`Live capture unavailable: ${err.message}`);
  }
}

async function stopCapture() {
  try {
    await apiJson("/api/capture/stop", { method: "POST" });
    appState.captureActive = false;
    renderCaptureButtons();
    showToast("Stopped active capture/replay session.");
  } catch (err) {
    showToast(`Stop capture failed: ${err.message}`);
  }
}

// ============================================================================
// Wire DOM Events & Boot
// ============================================================================
document.querySelectorAll("[data-sim]").forEach((btn) => {
  btn.addEventListener("click", () => triggerSimulation(btn.dataset.sim));
});

document.getElementById("dry-run-toggle-btn").addEventListener("click", toggleDryRun);
document.getElementById("retrain-btn").addEventListener("click", retrainModels);
document.getElementById("replay-sample-btn").addEventListener("click", startSampleReplay);
document.getElementById("live-capture-btn").addEventListener("click", startLiveCapture);
document.getElementById("stop-capture-btn").addEventListener("click", stopCapture);

document.getElementById("alert-search").addEventListener("input", (e) => {
  appState.filterSearch = e.target.value;
  renderAlertsFeed();
});
document.getElementById("alert-severity-filter").addEventListener("change", (e) => {
  appState.filterSeverity = e.target.value;
  renderAlertsFeed();
});
document.getElementById("unacked-only-toggle").addEventListener("change", (e) => {
  appState.unackedOnly = e.target.checked;
  renderAlertsFeed();
});

document.getElementById("metric-pps-btn").addEventListener("click", () => {
  appState.chartMetric = "pps";
  document.getElementById("metric-pps-btn").classList.add("active");
  document.getElementById("metric-kbps-btn").classList.remove("active");
  drawTelemetryChart();
});
document.getElementById("metric-kbps-btn").addEventListener("click", () => {
  appState.chartMetric = "kbps";
  document.getElementById("metric-kbps-btn").classList.add("active");
  document.getElementById("metric-pps-btn").classList.remove("active");
  drawTelemetryChart();
});

document.getElementById("manual-block-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("manual-block-ip");
  const ip = input.value.trim();
  if (!ip) return;
  await blockIp(ip, "Manual SOC dashboard containment");
  input.value = "";
});

document.getElementById("xai-close-btn").addEventListener("click", closeXaiModal);
document.getElementById("xai-modal").addEventListener("click", (e) => {
  if (e.target.id === "xai-modal") closeXaiModal();
});
document.querySelectorAll(".modal-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchXaiTab(btn.dataset.tab));
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeXaiModal();
});
window.addEventListener("resize", drawTelemetryChart);

loadInitialState();
connectWebSocket();
