"""FastAPI application entrypoint and non-blocking async/multiprocessing pipeline orchestrator."""

from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routes import router as api_router
from api.stream import WebSocketManager
from config.settings import Settings, get_settings
from explainability.narrative import ExplainabilityService
from features.flow_aggregator import FlowAggregator
from ingestion.live_sniffer import LiveSniffer
from ingestion.replay_loader import ReplayLoader, put_bounded_async
from models.engine import DetectionEngine, DetectionResult
from models.training.evaluate import EvaluationReport
from models.training.train_classifiers import train_all_models
from response.notifiers import NotificationDispatcher
from response.policy_engine import PolicyEngine
from response.router import AlertRouter
from schemas.telemetry import (
    BlockedIpRecord,
    CaptureSession,
    FlowFeatures,
    PacketEvent,
    PolicyActionType,
    PolicyDecision,
    ThreatAlert,
    ThreatCategory,
    TrafficStatsSnapshot,
    XaiReport,
)
from scripts.simulate_attacks import generate_attack_packets
from storage.sqlite_store import SQLiteStore

logger = logging.getLogger(__name__)

# Module-level worker state for optional ProcessPoolExecutor inference mode.
_MP_ENGINE: DetectionEngine | None = None
_MP_XAI: ExplainabilityService | None = None


def _mp_worker_init(settings_payload: dict[str, Any]) -> None:
    global _MP_ENGINE, _MP_XAI
    worker_settings = Settings.model_validate(settings_payload)
    _MP_ENGINE = DetectionEngine(worker_settings)
    _MP_XAI = ExplainabilityService(_MP_ENGINE, worker_settings)


def _mp_worker_evaluate(flow_payload: dict[str, Any]) -> dict[str, Any] | None:
    assert _MP_ENGINE is not None and _MP_XAI is not None
    flow = FlowFeatures.model_validate(flow_payload)
    result = _MP_ENGINE.evaluate_flow(flow)
    if not result.is_threat or result.alert is None:
        return {"is_threat": False, "latency_ms": result.scores.inference_latency_ms}
    alert = result.alert
    xai = _MP_XAI.explain_alert(alert, flow)
    if xai is not None:
        alert = alert.model_copy(update={"xai_report": xai})
    return {
        "is_threat": True,
        "latency_ms": result.scores.inference_latency_ms,
        "alert": alert.model_dump(),
    }


class RuntimeController:
    """Coordinates bounded queues, flow aggregation, ML/XAI inference, routing, storage, and WS."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_runtime_directories()

        self.store = SQLiteStore(
            self.settings.storage.sqlite_path,
            wal_mode=self.settings.storage.wal_mode,
        )
        self.engine = DetectionEngine(self.settings)
        self.xai_service = ExplainabilityService(self.engine, self.settings)
        self.policy_engine = PolicyEngine(self.settings)
        self.alert_router = AlertRouter(self.policy_engine, self.settings)
        self.notifiers = NotificationDispatcher(self.settings)
        self.ws_manager = WebSocketManager(max_clients=self.settings.api.max_ws_clients)

        self.aggregator = FlowAggregator(
            window_seconds=self.settings.pipeline.flow_window_seconds,
            emit_interval_seconds=self.settings.pipeline.flow_emit_interval_seconds,
            idle_timeout_seconds=self.settings.pipeline.flow_idle_timeout_seconds,
            max_active_flows=self.settings.pipeline.max_active_flows,
            ssh_ports=self.settings.rules.ssh_brute_force_ports,
        )

        self.packet_queue: asyncio.Queue[PacketEvent | None] = asyncio.Queue(
            maxsize=self.settings.pipeline.packet_queue_maxsize
        )
        self.flow_queue: asyncio.Queue[FlowFeatures | None] = asyncio.Queue(
            maxsize=self.settings.pipeline.flow_queue_maxsize
        )
        self.alert_queue: asyncio.Queue[ThreatAlert | None] = asyncio.Queue(
            maxsize=self.settings.pipeline.alert_queue_maxsize
        )

        self._tasks: list[asyncio.Task[Any]] = []
        self._mp_pool: ProcessPoolExecutor | None = None
        self._stop_event = asyncio.Event()

        self._active_session: CaptureSession | None = None
        self._live_sniffer: LiveSniffer | None = None
        self._replay_task: asyncio.Task[Any] | None = None

        self._dropped_packets = 0
        self._dropped_flows = 0
        self._total_alerts_emitted = 0
        self._flows_evaluated = 0
        self._latency_sum_ms = 0.0
        self._latency_count = 0

        self._last_stats_time = datetime.now(UTC)
        self._last_packets_count = 0
        self._last_bytes_count = 0
        self._last_pps = 0.0
        self._last_bps = 0.0

    async def start(self) -> None:
        """Initialize storage, seed policy state, and start non-blocking worker tasks."""
        await self.store.initialize()
        active_blocks = await self.store.list_blocked_ips(active_only=True)
        self.policy_engine.seed_active_blocks(active_blocks)

        if self.settings.pipeline.use_multiprocessing_inference:
            self._mp_pool = ProcessPoolExecutor(
                max_workers=self.settings.pipeline.inference_workers,
                initializer=_mp_worker_init,
                initargs=(self.settings.model_dump(mode="json"),),
            )

        self._stop_event.clear()
        self._tasks = [
            asyncio.create_task(self._aggregation_worker(), name="ctdf-aggregator"),
            asyncio.create_task(self._inference_worker(), name="ctdf-inference"),
            asyncio.create_task(self._response_worker(), name="ctdf-response"),
            asyncio.create_task(self._telemetry_worker(), name="ctdf-telemetry"),
        ]

    async def shutdown(self) -> None:
        """Stop capture, drain worker tasks cleanly, and close storage/WebSockets."""
        await self.stop_capture()
        self._stop_event.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        if self._mp_pool is not None:
            self._mp_pool.shutdown(wait=False, cancel_futures=True)
            self._mp_pool = None

        await self.ws_manager.close_all()
        await self.store.close()

    def is_capture_running(self) -> bool:
        live_up = self._live_sniffer is not None and self._live_sniffer.is_running
        replay_up = self._replay_task is not None and not self._replay_task.done()
        return live_up or replay_up

    def current_stats_snapshot(self) -> TrafficStatsSnapshot:
        avg_ms = (
            self._latency_sum_ms / self._latency_count if self._latency_count > 0 else 0.0
        )
        return TrafficStatsSnapshot(
            session_id=self._active_session.session_id if self._active_session else None,
            packets_per_sec=round(self._last_pps, 2),
            bytes_per_sec=round(self._last_bps, 2),
            active_flows=self.aggregator.active_flow_count(),
            total_packets=self.aggregator.total_packets,
            total_bytes=self.aggregator.total_bytes,
            total_alerts=self._total_alerts_emitted,
            active_blocked_ips=len(self.policy_engine.list_active_blocks()),
            dropped_packets=self._dropped_packets + (
                self._live_sniffer.stats.dropped_packets if self._live_sniffer else 0
            ),
            avg_inference_ms=round(avg_ms, 3),
        )

    async def explain_alert_on_demand(self, alert: ThreatAlert) -> XaiReport | None:
        if alert.flow_summary is None:
            return None
        report = await asyncio.to_thread(
            self.xai_service.explain_alert,
            alert,
            alert.flow_summary,
            force=True,
        )
        if report is not None:
            await self.store.upsert_xai_report(report)
        return report

    async def block_ip(
        self,
        ip: str,
        *,
        reason: str,
        ttl_seconds: int | None = None,
        alert_id: str | None = None,
    ) -> PolicyDecision:
        decision = self.policy_engine.block_ip(
            ip,
            reason=reason,
            ttl_seconds=ttl_seconds,
            alert_id=alert_id,
        )
        if decision.action in (PolicyActionType.SIMULATED_BLOCK, PolicyActionType.BLOCK):
            rec = next(
                (item for item in self.policy_engine.list_active_blocks() if item.ip == decision.target_ip),
                BlockedIpRecord(
                    ip=decision.target_ip,
                    reason=reason,
                    dry_run=decision.dry_run,
                    backend=decision.backend,
                    expires_at=decision.expires_at,
                    alert_id=alert_id,
                ),
            )
            await self.store.upsert_blocked_ip(rec)
        await self.ws_manager.broadcast_policy(decision)
        return decision

    async def unblock_ip(self, ip: str, *, reason: str) -> PolicyDecision:
        decision = self.policy_engine.unblock_ip(ip, reason=reason)
        if decision.action == PolicyActionType.UNBLOCK:
            await self.store.mark_ip_unblocked(decision.target_ip)
        await self.ws_manager.broadcast_policy(decision)
        return decision

    async def train_and_reload_models(
        self,
        *,
        samples_per_class: int = 250,
        include_lstm: bool = False,
    ) -> dict[str, EvaluationReport]:
        reports = await asyncio.to_thread(
            train_all_models,
            self.settings.model.artifacts_dir,
            samples_per_class=samples_per_class,
            include_lstm=include_lstm,
        )
        self.engine.reload_artifacts()
        self.xai_service = ExplainabilityService(self.engine, self.settings)
        return reports

    async def start_replay(self, file_path: Path, *, speed: float = 1.0) -> CaptureSession:
        await self.stop_capture()
        session = CaptureSession(
            mode="replay",
            replay_source=str(file_path),
            status="running",
        )
        self._active_session = session
        await self.store.create_session(session)
        await self.ws_manager.broadcast_session(session)

        loader = ReplayLoader()

        async def _run() -> None:
            try:
                await loader.stream_to_queue(
                    file_path,
                    self.packet_queue,
                    speed=speed,
                    drop_policy=self.settings.pipeline.drop_policy,
                    session_id=session.session_id,
                    stop_event=self._stop_event,
                    send_sentinel=False,
                )
                for flow in self.aggregator.flush_all():
                    put_bounded_async(
                        self.flow_queue,
                        flow,
                        drop_policy=self.settings.pipeline.drop_policy,
                    )
                session.status = "completed"
            except asyncio.CancelledError:
                session.status = "stopped"
            except Exception as exc:
                logger.exception("Replay session %s failed: %s", session.session_id, exc)
                session.status = "error"
            finally:
                session.ended_at = datetime.now(UTC)
                session.packets_processed = self.aggregator.total_packets
                session.flows_evaluated = self._flows_evaluated
                session.alerts_generated = self._total_alerts_emitted
                await self.store.update_session(session)
                await self.ws_manager.broadcast_session(session)

        self._replay_task = asyncio.create_task(_run(), name=f"replay-{session.session_id}")
        return session

    async def start_live_capture(
        self,
        *,
        interface: str | None = None,
        bpf_filter: str | None = None,
    ) -> CaptureSession:
        await self.stop_capture()
        sniffer = LiveSniffer(
            self.settings,
            interface=interface,
            bpf_filter=bpf_filter,
        )
        session = CaptureSession(
            mode="live",
            interface=sniffer.interface,
            status="running",
        )
        sniffer.session_id = session.session_id
        loop = asyncio.get_running_loop()
        sniffer.start_async(
            self.packet_queue,
            loop,
            drop_policy=self.settings.pipeline.drop_policy,
        )
        self._live_sniffer = sniffer
        self._active_session = session
        await self.store.create_session(session)
        await self.ws_manager.broadcast_session(session)
        return session

    async def stop_capture(self) -> bool:
        did_stop = False
        if self._live_sniffer is not None:
            self._live_sniffer.stop()
            self._live_sniffer = None
            did_stop = True
        if self._replay_task is not None and not self._replay_task.done():
            self._replay_task.cancel()
            try:
                await self._replay_task
            except asyncio.CancelledError:
                pass
            self._replay_task = None
            did_stop = True

        if self._active_session is not None and self._active_session.status == "running":
            self._active_session.status = "stopped"
            self._active_session.ended_at = datetime.now(UTC)
            self._active_session.packets_processed = self.aggregator.total_packets
            self._active_session.flows_evaluated = self._flows_evaluated
            self._active_session.alerts_generated = self._total_alerts_emitted
            await self.store.update_session(self._active_session)
            await self.ws_manager.broadcast_session(self._active_session)
        return did_stop

    async def simulate_attack(
        self,
        attack_type: ThreatCategory,
        *,
        target_ip: str = "10.0.0.5",
        attacker_ip: str | None = None,
        intensity: str = "medium",
    ) -> dict[str, Any]:
        """Inject controlled simulated traffic through the full real-time pipeline."""
        session_id = self._active_session.session_id if self._active_session else None
        packets = generate_attack_packets(
            attack_type,
            attacker_ip=attacker_ip,
            target_ip=target_ip,
            intensity=intensity,
            session_id=session_id,
        )
        for pkt in packets:
            if not put_bounded_async(
                self.packet_queue,
                pkt,
                drop_policy=self.settings.pipeline.drop_policy,
            ):
                self._dropped_packets += 1

        # Let aggregator drain burst and flush completed flow immediately for crisp UI feedback
        await asyncio.sleep(0.08)
        for flow in self.aggregator.emit_ready_flows(force=True):
            put_bounded_async(
                self.flow_queue,
                flow,
                drop_policy=self.settings.pipeline.drop_policy,
            )

        return {
            "simulated": attack_type.value,
            "packets_injected": len(packets),
            "src_ip": packets[0].src_ip if packets else None,
            "target_ip": target_ip,
            "intensity": intensity,
        }

    async def _aggregation_worker(self) -> None:
        emit_interval = self.settings.pipeline.flow_emit_interval_seconds
        drop_policy = self.settings.pipeline.drop_policy

        while not self._stop_event.is_set():
            try:
                pkt = await asyncio.wait_for(self.packet_queue.get(), timeout=emit_interval)
                if pkt is None:
                    for flow in self.aggregator.flush_all():
                        if not put_bounded_async(self.flow_queue, flow, drop_policy=drop_policy):
                            self._dropped_flows += 1
                    continue

                emitted = self.aggregator.ingest_packet(pkt)
                if emitted is not None and not put_bounded_async(
                    self.flow_queue,
                    emitted,
                    drop_policy=drop_policy,
                ):
                    self._dropped_flows += 1

                # Drain immediately available bursts without yielding backpressure
                for _ in range(128):
                    if self.packet_queue.empty():
                        break
                    extra = self.packet_queue.get_nowait()
                    if extra is None:
                        continue
                    emitted_extra = self.aggregator.ingest_packet(extra)
                    if emitted_extra is not None and not put_bounded_async(
                        self.flow_queue,
                        emitted_extra,
                        drop_policy=drop_policy,
                    ):
                        self._dropped_flows += 1
            except TimeoutError:
                for flow in self.aggregator.emit_ready_flows():
                    if not put_bounded_async(self.flow_queue, flow, drop_policy=drop_policy):
                        self._dropped_flows += 1
                for flow in self.aggregator.flush_expired():
                    if not put_bounded_async(self.flow_queue, flow, drop_policy=drop_policy):
                        self._dropped_flows += 1

    async def _inference_worker(self) -> None:
        drop_policy = self.settings.pipeline.drop_policy
        loop = asyncio.get_running_loop()

        while not self._stop_event.is_set():
            flow = await self.flow_queue.get()
            if flow is None:
                continue

            if self._mp_pool is not None:
                outcome = await loop.run_in_executor(
                    self._mp_pool,
                    _mp_worker_evaluate,
                    flow.model_dump(),
                )
                self._flows_evaluated += 1
                if outcome:
                    self._latency_sum_ms += float(outcome.get("latency_ms", 0.0))
                    self._latency_count += 1
                    if outcome.get("is_threat") and outcome.get("alert"):
                        alert = ThreatAlert.model_validate(outcome["alert"])
                        put_bounded_async(self.alert_queue, alert, drop_policy=drop_policy)
                continue

            result: DetectionResult = await asyncio.to_thread(self.engine.evaluate_flow, flow)
            self._flows_evaluated += 1
            self._latency_sum_ms += result.scores.inference_latency_ms
            self._latency_count += 1

            if result.is_threat and result.alert is not None:
                alert = result.alert
                xai_report = await asyncio.to_thread(self.xai_service.explain_alert, alert, flow)
                if xai_report is not None:
                    alert = alert.model_copy(update={"xai_report": xai_report})
                put_bounded_async(self.alert_queue, alert, drop_policy=drop_policy)

    async def _response_worker(self) -> None:
        while not self._stop_event.is_set():
            alert = await self.alert_queue.get()
            if alert is None:
                continue

            outcome = self.alert_router.route(alert)
            if not outcome.is_duplicate:
                self._total_alerts_emitted += 1

            await self.store.upsert_alert(outcome.alert)

            if outcome.policy_decision is not None:
                if outcome.policy_decision.action in (
                    PolicyActionType.SIMULATED_BLOCK,
                    PolicyActionType.BLOCK,
                ):
                    rec = next(
                        (
                            item
                            for item in self.policy_engine.list_active_blocks()
                            if item.ip == outcome.policy_decision.target_ip
                        ),
                        None,
                    )
                    if rec is not None:
                        await self.store.upsert_blocked_ip(rec)
                await self.ws_manager.broadcast_policy(outcome.policy_decision)

            await self.ws_manager.broadcast_alert(outcome.alert, is_update=outcome.is_duplicate)
            if outcome.should_notify and not outcome.is_duplicate:
                asyncio.create_task(self.notifiers.notify(outcome.alert))

    async def _telemetry_worker(self) -> None:
        interval = self.settings.api.ws_telemetry_interval_seconds
        flush_interval = self.settings.storage.traffic_stats_flush_interval_seconds
        last_flush = datetime.now(UTC)

        while not self._stop_event.is_set():
            await asyncio.sleep(interval)
            now = datetime.now(UTC)
            elapsed = max(0.1, (now - self._last_stats_time).total_seconds())

            cur_packets = self.aggregator.total_packets
            cur_bytes = self.aggregator.total_bytes
            self._last_pps = max(0.0, (cur_packets - self._last_packets_count) / elapsed)
            self._last_bps = max(0.0, (cur_bytes - self._last_bytes_count) / elapsed)
            self._last_stats_time = now
            self._last_packets_count = cur_packets
            self._last_bytes_count = cur_bytes

            # Expire TTL blocks
            for expired_decision in self.policy_engine.expire_stale_blocks(now=now):
                await self.store.mark_ip_unblocked(expired_decision.target_ip)
                await self.ws_manager.broadcast_policy(expired_decision)

            snapshot = self.current_stats_snapshot()
            await self.ws_manager.broadcast_telemetry(snapshot)

            if (now - last_flush).total_seconds() >= flush_interval:
                await self.store.insert_traffic_stats(snapshot)
                last_flush = now


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI SOC dashboard and telemetry backend."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        controller = RuntimeController(resolved_settings)
        app_instance.state.controller = controller
        await controller.start()
        try:
            yield
        finally:
            await controller.shutdown()

    app_instance = FastAPI(
        title=resolved_settings.app.name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app_instance.include_router(api_router)

    @app_instance.websocket("/ws/telemetry")
    async def telemetry_websocket(websocket: WebSocket) -> None:
        ctrl: RuntimeController = app_instance.state.controller
        accepted = await ctrl.ws_manager.connect(websocket)
        if not accepted:
            return
        try:
            await websocket.send_json(
                {
                    "type": "telemetry",
                    "data": ctrl.current_stats_snapshot().model_dump(mode="json"),
                }
            )
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            await ctrl.ws_manager.disconnect(websocket)
        except Exception:
            await ctrl.ws_manager.disconnect(websocket)

    dashboard_dir = resolved_settings.app.base_dir / "ui" / "soc_dashboard"
    index_file = dashboard_dir / "index.html"
    if dashboard_dir.exists():
        app_instance.mount("/dashboard-assets", StaticFiles(directory=str(dashboard_dir)), name="soc_assets")

    @app_instance.get("/", include_in_schema=False)
    async def root_entry() -> Any:
        if index_file.exists():
            return FileResponse(index_file)
        return {
            "name": resolved_settings.app.name,
            "api_docs": "/docs",
            "health": "/api/health",
            "dashboard_status": "UI not yet built — API & WebSocket active.",
        }

    return app_instance


app = create_app()
