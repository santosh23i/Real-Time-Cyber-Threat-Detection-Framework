"""FastAPI REST endpoints for alerts, XAI details, firewall policy, models, capture, and stats."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from ingestion.live_sniffer import list_capture_interfaces
from schemas.telemetry import (
    BlockedIpRecord,
    CaptureSession,
    PolicyDecision,
    ThreatAlert,
    ThreatCategory,
    TrafficStatsSnapshot,
    XaiReport,
)

router = APIRouter(prefix="/api", tags=["soc"])


class BlockIpRequest(BaseModel):
    ip: str
    reason: str = "Manual SOC containment action"
    ttl_seconds: int | None = Field(default=None, ge=0, le=2_592_000)


class UnblockIpRequest(BaseModel):
    ip: str
    reason: str = "Manual analyst release"


class DryRunToggleRequest(BaseModel):
    dry_run: bool


class ReplayStartRequest(BaseModel):
    file_path: str
    speed: float = Field(default=1.0, ge=0.0, le=1000.0)


class LiveCaptureStartRequest(BaseModel):
    interface: str | None = None
    bpf_filter: str | None = None


class SimulateAttackRequest(BaseModel):
    target_ip: str = "10.0.0.5"
    attacker_ip: str | None = None
    intensity: Literal["low", "medium", "high"] = "medium"


class TrainModelsRequest(BaseModel):
    samples_per_class: int = Field(default=250, ge=50, le=5000)
    include_lstm: bool = False


def _ctrl(request: Request) -> Any:
    return request.app.state.controller


@router.get("/health")
async def get_health(request: Request) -> dict[str, Any]:
    ctrl = _ctrl(request)
    platform_info = ctrl.settings.resolve_platform_info()
    return {
        "status": "ok",
        "platform": platform_info.model_dump(mode="json"),
        "ws_clients": ctrl.ws_manager.client_count,
        "capture_active": ctrl.is_capture_running(),
        "models_loaded": len(ctrl.engine.loaded_model_summary()),
    }


@router.get("/stats/overview")
async def get_stats_overview(request: Request) -> dict[str, Any]:
    ctrl = _ctrl(request)
    snapshot = ctrl.current_stats_snapshot()
    db_counts = await ctrl.store.get_summary_counts()
    return {
        "live": snapshot.model_dump(mode="json"),
        "summary": db_counts,
        "queues": {
            "packet_queue": ctrl.packet_queue.qsize(),
            "flow_queue": ctrl.flow_queue.qsize(),
            "alert_queue": ctrl.alert_queue.qsize(),
        },
        "platform": ctrl.settings.resolve_platform_info().model_dump(mode="json"),
    }


@router.get("/stats/history", response_model=list[TrafficStatsSnapshot])
async def get_stats_history(
    request: Request,
    limit: int = Query(default=120, ge=1, le=1000),
) -> list[TrafficStatsSnapshot]:
    ctrl = _ctrl(request)
    return await ctrl.store.list_traffic_stats(limit=limit)


@router.get("/alerts", response_model=list[ThreatAlert])
async def list_alerts(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    severity: str | None = None,
    category: str | None = None,
    search_ip: str | None = None,
    include_xai: bool = False,
) -> list[ThreatAlert]:
    ctrl = _ctrl(request)
    return await ctrl.store.list_alerts(
        limit=limit,
        offset=offset,
        severity=severity,
        category=category,
        search_ip=search_ip,
        include_xai=include_xai,
    )


@router.get("/alerts/{alert_id}", response_model=ThreatAlert)
async def get_alert_detail(request: Request, alert_id: str) -> ThreatAlert:
    ctrl = _ctrl(request)
    alert = await ctrl.store.get_alert(alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id!r} not found")
    return alert


@router.get("/alerts/{alert_id}/xai", response_model=XaiReport)
async def get_alert_xai(request: Request, alert_id: str) -> XaiReport:
    ctrl = _ctrl(request)
    alert = await ctrl.store.get_alert(alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id!r} not found")
    if alert.xai_report is not None:
        return alert.xai_report
    if alert.flow_summary is None:
        raise HTTPException(
            status_code=404,
            detail="XAI report and flow summary unavailable for this alert",
        )
    report = await ctrl.explain_alert_on_demand(alert)
    if report is None:
        raise HTTPException(status_code=503, detail="XAI engine disabled or unavailable")
    return report


@router.post("/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(request: Request, alert_id: str) -> dict[str, Any]:
    ctrl = _ctrl(request)
    updated = await ctrl.store.acknowledge_alert(alert_id, acknowledged=True)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id!r} not found")
    return {"alert_id": alert_id, "acknowledged": True}


@router.get("/blocked-ips", response_model=list[BlockedIpRecord])
async def list_blocked_ips(
    request: Request,
    active_only: bool = True,
) -> list[BlockedIpRecord]:
    ctrl = _ctrl(request)
    return await ctrl.store.list_blocked_ips(active_only=active_only)


@router.post("/policy/block", response_model=PolicyDecision)
async def block_ip_endpoint(request: Request, body: BlockIpRequest) -> PolicyDecision:
    ctrl = _ctrl(request)
    try:
        return await ctrl.block_ip(body.ip, reason=body.reason, ttl_seconds=body.ttl_seconds)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/policy/unblock", response_model=PolicyDecision)
async def unblock_ip_endpoint(request: Request, body: UnblockIpRequest) -> PolicyDecision:
    ctrl = _ctrl(request)
    try:
        return await ctrl.unblock_ip(body.ip, reason=body.reason)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/policy/dry-run")
async def set_dry_run_mode(request: Request, body: DryRunToggleRequest) -> dict[str, Any]:
    ctrl = _ctrl(request)
    ctrl.settings.response.dry_run = body.dry_run
    return {
        "dry_run": ctrl.settings.response.dry_run,
        "firewall_backend": ctrl.settings.effective_firewall_backend().value,
    }


@router.get("/models")
async def get_models(request: Request) -> dict[str, Any]:
    ctrl = _ctrl(request)
    return {
        "active_classifier": ctrl.settings.model.active_classifier,
        "feature_names": ctrl.engine.feature_names,
        "models": ctrl.engine.loaded_model_summary(),
        "artifacts_dir": str(ctrl.settings.model.artifacts_dir),
    }


@router.post("/models/train")
async def train_models_endpoint(
    request: Request,
    body: TrainModelsRequest | None = None,
) -> dict[str, Any]:
    ctrl = _ctrl(request)
    req = body or TrainModelsRequest()
    reports = await ctrl.train_and_reload_models(
        samples_per_class=req.samples_per_class,
        include_lstm=req.include_lstm,
    )
    return {
        "status": "trained",
        "models": {name: rep.to_flat_metrics() for name, rep in reports.items()},
    }


@router.get("/sessions", response_model=list[CaptureSession])
async def list_sessions(
    request: Request,
    limit: int = Query(default=25, ge=1, le=200),
) -> list[CaptureSession]:
    ctrl = _ctrl(request)
    return await ctrl.store.list_sessions(limit=limit)


@router.get("/capture/interfaces")
async def get_capture_interfaces() -> list[dict[str, str]]:
    return list_capture_interfaces()


@router.post("/capture/replay", response_model=CaptureSession)
async def start_replay_endpoint(
    request: Request,
    body: ReplayStartRequest,
) -> CaptureSession:
    ctrl = _ctrl(request)
    path = Path(body.file_path)
    if not path.is_absolute():
        path = (ctrl.settings.app.base_dir / path).resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Replay file not found: {path}")
    return await ctrl.start_replay(path, speed=body.speed)


@router.post("/capture/live", response_model=CaptureSession)
async def start_live_capture_endpoint(
    request: Request,
    body: LiveCaptureStartRequest | None = None,
) -> CaptureSession:
    ctrl = _ctrl(request)
    req = body or LiveCaptureStartRequest()
    try:
        return await ctrl.start_live_capture(
            interface=req.interface,
            bpf_filter=req.bpf_filter,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/capture/stop")
async def stop_capture_endpoint(request: Request) -> dict[str, Any]:
    ctrl = _ctrl(request)
    stopped = await ctrl.stop_capture()
    return {"stopped": stopped}


@router.post("/simulate/{attack_type}")
async def simulate_attack_endpoint(
    request: Request,
    attack_type: ThreatCategory,
    body: SimulateAttackRequest | None = None,
) -> dict[str, Any]:
    ctrl = _ctrl(request)
    req = body or SimulateAttackRequest()
    return await ctrl.simulate_attack(
        attack_type,
        target_ip=req.target_ip,
        attacker_ip=req.attacker_ip,
        intensity=req.intensity,
    )
