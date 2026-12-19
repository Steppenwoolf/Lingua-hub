from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Awaitable, Callable, TypeVar

import httpx

from app import config

T = TypeVar("T")


class VramPriority(IntEnum):
    P0 = 0  # Interactive word/phrase/analyze (BookOrbit)
    P1 = 1  # Snippets, OpenAI-compat chat, manual retranslate
    P2 = 2  # Background books/magazines batch worker


class VramUnavailableError(RuntimeError):
    """Raised when local GPU / LM Studio is offline, in cooldown, or queue is full."""


@dataclass
class _QueuedTask:
    priority: VramPriority
    fn: Callable[[], Awaitable[Any]]
    future: asyncio.Future[Any]
    cancel_event: asyncio.Event | None = None
    removed: bool = field(default=False)


class VramArbitrator:
    """In-process single-slot GPU arbitrator with P0 > P1 > P2 preemption and isolated circuit breakers."""

    def __init__(self, *, max_batch_queue: int | None = None, cooldown_ms: int | None = None) -> None:
        self._max_batch_queue = max_batch_queue if max_batch_queue is not None else config.LM_MAX_BATCH_QUEUE
        self._cooldown_ms = cooldown_ms if cooldown_ms is not None else config.LM_COOLDOWN_MS
        self._queues: dict[VramPriority, deque[_QueuedTask]] = {
            VramPriority.P0: deque(),
            VramPriority.P1: deque(),
            VramPriority.P2: deque(),
        }
        self._busy = False
        self._drain_task: asyncio.Task[None] | None = None
        self._interactive_offline_until: float = 0.0
        self._batch_offline_until: float = 0.0
        self._active_base_url: str | None = None
        self._active_model: str | None = None
        self._active_instance_id: str | None = None

    def is_online(self, priority: VramPriority = VramPriority.P0) -> bool:
        now = time.monotonic()
        if priority == VramPriority.P2:
            return now >= max(self._interactive_offline_until, self._batch_offline_until)
        return now >= self._interactive_offline_until

    def mark_online(self) -> None:
        self._interactive_offline_until = 0.0
        self._batch_offline_until = 0.0

    def mark_offline(self, priority: VramPriority = VramPriority.P0, *, batch_only: bool = False) -> None:
        until = time.monotonic() + (self._cooldown_ms / 1000.0)
        if batch_only or priority == VramPriority.P2:
            self._batch_offline_until = max(self._batch_offline_until, until)
            if not batch_only:
                self._interactive_offline_until = max(self._interactive_offline_until, until)
        else:
            self._interactive_offline_until = max(self._interactive_offline_until, until)

    def get_status(self) -> dict[str, Any]:
        now = time.monotonic()
        return {
            "online": self.is_online(VramPriority.P0),
            "batch_online": self.is_online(VramPriority.P2),
            "busy": self._busy,
            "active_model": self._active_model,
            "active_instance_id": self._active_instance_id,
            "queues": {
                "p0": len(self._queues[VramPriority.P0]),
                "p1": len(self._queues[VramPriority.P1]),
                "p2": len(self._queues[VramPriority.P2]),
            },
            "interactive_cooldown_sec": round(max(0.0, self._interactive_offline_until - now), 1),
            "batch_cooldown_sec": round(max(0.0, self._batch_offline_until - now), 1),
        }

    def _pop_next(self) -> _QueuedTask | None:
        for prio in (VramPriority.P0, VramPriority.P1, VramPriority.P2):
            q = self._queues[prio]
            while q:
                item = q.popleft()
                if item.removed or item.future.cancelled():
                    continue
                if item.cancel_event and item.cancel_event.is_set():
                    if not item.future.done():
                        item.future.set_exception(VramUnavailableError("Request cancelled while queued"))
                    continue
                return item
        return None

    def _ensure_draining(self) -> None:
        if self._busy:
            return
        if self._drain_task is None or self._drain_task.done():
            self._drain_task = asyncio.create_task(self._drain_loop())

    async def _drain_loop(self) -> None:
        while True:
            item = self._pop_next()
            if item is None:
                self._busy = False
                return
            self._busy = True
            try:
                result = await item.fn()
                if not item.future.done():
                    item.future.set_result(result)
            except asyncio.CancelledError:
                if not item.future.done():
                    item.future.cancel()
                raise
            except Exception as exc:
                if not item.future.done():
                    item.future.set_exception(exc)
            finally:
                self._busy = False

    async def run(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        priority: VramPriority = VramPriority.P0,
        cancel_event: asyncio.Event | None = None,
    ) -> T:
        if cancel_event and cancel_event.is_set():
            raise VramUnavailableError("Request cancelled before queuing")
        if not self.is_online(priority):
            raise VramUnavailableError("LM Studio circuit breaker open (cooldown)")
        if priority == VramPriority.P2 and len(self._queues[VramPriority.P2]) >= self._max_batch_queue:
            raise VramUnavailableError("Low-priority VRAM queue is full")

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        item = _QueuedTask(priority=priority, fn=fn, future=fut, cancel_event=cancel_event)
        q = self._queues[priority]
        q.append(item)
        self._ensure_draining()

        try:
            return await fut
        except asyncio.CancelledError:
            item.removed = True
            try:
                q.remove(item)
            except ValueError:
                pass
            raise

    async def _post_lifecycle(self, client: httpx.AsyncClient, base_url: str, path: str, body: dict[str, Any]) -> bool:
        try:
            resp = await client.post(
                f"{base_url}{path}",
                json=body,
                timeout=config.LM_REQUEST_TIMEOUT_MS / 1000.0,
            )
            if resp.status_code >= 400:
                return False
            try:
                parsed = resp.json()
                if isinstance(parsed, dict) and parsed.get("error"):
                    return False
            except Exception:
                pass
            return True
        except Exception:
            return False

    async def fetch_models(self, client: httpx.AsyncClient, base_url: str, *, priority: VramPriority = VramPriority.P0) -> list[dict[str, Any]]:
        try:
            resp = await client.get(
                f"{base_url}/api/v1/models",
                timeout=config.LM_CONNECT_TIMEOUT_MS / 1000.0,
            )
        except httpx.RequestError as exc:
            self.mark_offline(priority)
            raise VramUnavailableError(f"LM Studio unreachable: {type(exc).__name__}: {exc}") from exc
        if resp.status_code >= 400:
            self.mark_offline(priority)
            raise VramUnavailableError(f"LM Studio /api/v1/models HTTP {resp.status_code}")
        data = resp.json()
        models = data.get("models") if isinstance(data, dict) else None
        return models if isinstance(models, list) else []

    async def ensure_model_loaded(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        target_model: str,
        *,
        priority: VramPriority = VramPriority.P0,
    ) -> str:
        """Ensure ONLY target_model is loaded in VRAM via LM Studio native /api/v1/models lifecycle."""
        models = await self.fetch_models(client, base_url, priority=priority)
        target_instances: list[str] = []
        other_instances: list[str] = []
        for m in models:
            model_key = str(m.get("key") or m.get("id") or "").strip()
            instances = m.get("loaded_instances") or []
            for inst in instances:
                inst_id = str(inst.get("id") or "").strip() if isinstance(inst, dict) else ""
                if not inst_id:
                    continue
                if model_key == target_model or inst_id == target_model:
                    target_instances.append(inst_id)
                else:
                    other_instances.append(inst_id)

        to_unload = [*other_instances, *target_instances[1:]]
        for inst_id in to_unload:
            ok = await self._post_lifecycle(client, base_url, "/api/v1/models/unload", {"instance_id": inst_id})
            if not ok:
                raise VramUnavailableError(f"Failed to unload LM Studio model instance: {inst_id}")

        if to_unload:
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline:
                await asyncio.sleep(0.25)
                refreshed = await self.fetch_models(client, base_url, priority=priority)
                still_loaded = any(
                    str(inst.get("id") or "") in to_unload
                    for m in refreshed
                    for inst in (m.get("loaded_instances") or [])
                    if isinstance(inst, dict)
                )
                if not still_loaded:
                    break

        if not target_instances:
            loaded_ok = await self._post_lifecycle(
                client,
                base_url,
                "/api/v1/models/load",
                {"model": target_model, "offload_kv_cache_to_gpu": True},
            )
            if not loaded_ok:
                raise VramUnavailableError(f"Failed to load LM Studio model: {target_model}")
            after = await self.fetch_models(client, base_url, priority=priority)
            chosen = target_model
            for m in after:
                if str(m.get("key") or m.get("id") or "").strip() == target_model and (m.get("loaded_instances") or []):
                    chosen = str(m["loaded_instances"][0].get("id") or target_model)
                    break
            self._active_base_url = base_url
            self._active_model = target_model
            self._active_instance_id = chosen
            return chosen

        self._active_base_url = base_url
        self._active_model = target_model
        self._active_instance_id = target_instances[0]
        return target_instances[0]

    async def shutdown(self) -> None:
        for q in self._queues.values():
            while q:
                item = q.popleft()
                item.removed = True
                if not item.future.done():
                    item.future.set_exception(VramUnavailableError("Service shutting down"))
        if self._drain_task and not self._drain_task.done():
            self._drain_task.cancel()
            try:
                await self._drain_task
            except asyncio.CancelledError:
                pass


vram_arbitrator = VramArbitrator()
