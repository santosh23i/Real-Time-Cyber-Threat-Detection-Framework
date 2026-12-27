"""WebSocket live telemetry, alert, and policy broadcaster."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
from typing import Any

from fastapi import WebSocket

from schemas.telemetry import CaptureSession, PolicyDecision, ThreatAlert, TrafficStatsSnapshot

logger = logging.getLogger(__name__)


@dataclass
class _ClientConnection:
    websocket: WebSocket
    queue: asyncio.Queue[dict[str, Any]]
    sender_task: asyncio.Task[None]


class WebSocketManager:
    """Manages non-blocking bounded WebSocket fan-out to SOC dashboard clients."""

    def __init__(self, *, max_clients: int = 50, client_queue_maxsize: int = 256) -> None:
        self.max_clients = max_clients
        self.client_queue_maxsize = client_queue_maxsize
        self._clients: dict[WebSocket, _ClientConnection] = {}
        self._lock = asyncio.Lock()

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def connect(self, websocket: WebSocket) -> bool:
        """Accept a WebSocket client if under capacity."""
        async with self._lock:
            if len(self._clients) >= self.max_clients:
                await websocket.close(code=1013, reason="Maximum dashboard client limit reached")
                return False
            await websocket.accept()
            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self.client_queue_maxsize)
            task = asyncio.create_task(self._client_sender_loop(websocket, queue))
            self._clients[websocket] = _ClientConnection(
                websocket=websocket,
                queue=queue,
                sender_task=task,
            )
            return True

    async def disconnect(self, websocket: WebSocket) -> None:
        """Disconnect and clean up a client's sender task."""
        async with self._lock:
            conn = self._clients.pop(websocket, None)
        if conn is not None:
            conn.sender_task.cancel()
            try:
                await conn.sender_task
            except asyncio.CancelledError:
                pass

    async def close_all(self) -> None:
        """Close all connected WebSocket clients cleanly on shutdown."""
        async with self._lock:
            conns = list(self._clients.values())
            self._clients.clear()
        for conn in conns:
            conn.sender_task.cancel()
            try:
                await conn.websocket.close(code=1001)
            except Exception:
                pass

    async def broadcast_event(self, event_type: str, data: Any) -> None:
        """Enqueue a JSON event for every connected client (drop-oldest on slow client)."""
        if not self._clients:
            return
        payload = {"type": event_type, "data": data}
        async with self._lock:
            conns = list(self._clients.values())
        for conn in conns:
            if conn.queue.full():
                try:
                    conn.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                conn.queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    async def broadcast_telemetry(self, snapshot: TrafficStatsSnapshot) -> None:
        await self.broadcast_event("telemetry", snapshot.model_dump(mode="json"))

    async def broadcast_alert(self, alert: ThreatAlert, *, is_update: bool = False) -> None:
        await self.broadcast_event(
            "alert_update" if is_update else "alert",
            alert.model_dump(mode="json"),
        )

    async def broadcast_policy(self, decision: PolicyDecision) -> None:
        await self.broadcast_event("policy", decision.model_dump(mode="json"))

    async def broadcast_session(self, session: CaptureSession) -> None:
        await self.broadcast_event("session", session.model_dump(mode="json"))

    async def _client_sender_loop(
        self,
        websocket: WebSocket,
        queue: asyncio.Queue[dict[str, Any]],
    ) -> None:
        try:
            while True:
                payload = await queue.get()
                await asyncio.wait_for(websocket.send_json(payload), timeout=3.0)
        except (asyncio.CancelledError, Exception):
            async with self._lock:
                self._clients.pop(websocket, None)
