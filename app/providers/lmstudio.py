from __future__ import annotations

import time
from typing import Any

import httpx

from app import config
from app.core.vram import VramPriority, VramUnavailableError, vram_arbitrator
from app.providers.base import (
    BaseProvider,
    LlmRequest,
    LlmResponse,
    ProviderCallError,
    ProviderConfig,
    ProviderUnavailableError,
    get_http_client,
    strip_thought_blocks,
)


class LmStudioProvider(BaseProvider):
    """Local GPU LM Studio adapter using native /api/v1/models lifecycle & VramArbitrator."""

    def __init__(self, cfg: ProviderConfig) -> None:
        super().__init__(cfg)
        self._base_url = (cfg.base_url or config.LM_STUDIO_BASE_URL).rstrip("/")

    def is_available(self, priority: VramPriority = VramPriority.P0) -> bool:
        return self.cfg.enabled and vram_arbitrator.is_online(priority)

    async def complete(self, req: LlmRequest) -> LlmResponse:
        target_model = (req.model or self.cfg.model or config.LM_STUDIO_MODEL).strip()
        if not target_model:
            raise ProviderCallError(self.id, "LM Studio model is not configured")
        if not vram_arbitrator.is_online(req.priority):
            raise ProviderUnavailableError(self.id, "LM Studio circuit breaker open (cooldown)", is_local_offline=True)
        limits = self.cfg.effective_limits(target_model)

        async def _execute() -> LlmResponse:
            t0 = time.perf_counter()
            client = get_http_client()
            try:
                active_id = await vram_arbitrator.ensure_model_loaded(
                    client, self._base_url, target_model, priority=req.priority
                )
            except VramUnavailableError as exc:
                raise ProviderUnavailableError(self.id, str(exc), is_local_offline=True) from exc

            msgs = [{"role": m.role, "content": m.content} for m in req.messages]
            merge_sys = bool(req.merge_system_to_user or limits.get("merge_system_to_user", False))
            if merge_sys and any(m["role"] == "system" for m in msgs):
                sys_parts = [m["content"].strip() for m in msgs if m["role"] == "system" and m["content"].strip()]
                other = [m for m in msgs if m["role"] != "system"]
                if sys_parts:
                    prefix = "\n\n".join(sys_parts)
                    if other and other[0]["role"] == "user":
                        other[0] = {"role": "user", "content": f"{prefix}\n\n{other[0]['content']}"}
                    else:
                        other.insert(0, {"role": "user", "content": prefix})
                msgs = other

            payload: dict[str, Any] = {
                "model": active_id,
                "temperature": req.temperature if req.temperature is not None else float(limits.get("temperature", 0.2)),
                "messages": msgs,
            }
            if req.max_tokens is not None:
                payload["max_tokens"] = req.max_tokens
            elif limits.get("max_tokens"):
                payload["max_tokens"] = int(limits["max_tokens"])
            top_p = req.top_p if req.top_p is not None else limits.get("top_p")
            if top_p is not None:
                payload["top_p"] = float(top_p)
            top_k = req.top_k if req.top_k is not None else limits.get("top_k")
            if top_k is not None:
                payload["top_k"] = int(top_k)
            rep_pen = req.repetition_penalty if req.repetition_penalty is not None else limits.get("repetition_penalty")
            if rep_pen is not None:
                payload["repetition_penalty"] = float(rep_pen)
            effort = req.reasoning_effort or limits.get("reasoning_effort")
            if effort:
                payload["reasoning_effort"] = effort

            timeout_sec = (
                float(limits.get("timeout_sec"))
                if limits.get("timeout_sec")
                else (config.LM_COMPLETE_TIMEOUT_MS if req.priority == VramPriority.P2 else config.LM_REQUEST_TIMEOUT_MS) / 1000.0
            )

            try:
                resp = await client.post(
                    f"{self._base_url}/v1/chat/completions",
                    json=payload,
                    timeout=httpx.Timeout(connect=config.LM_CONNECT_TIMEOUT_MS / 1000.0, read=timeout_sec, write=30.0, pool=10.0),
                )
            except httpx.ReadTimeout as exc:
                if req.priority == VramPriority.P2:
                    vram_arbitrator.mark_offline(VramPriority.P2, batch_only=True)
                else:
                    vram_arbitrator.mark_offline(req.priority)
                raise ProviderUnavailableError(self.id, f"LM Studio ReadTimeout after {timeout_sec:.0f}s", is_local_offline=True) from exc
            except httpx.RequestError as exc:
                vram_arbitrator.mark_offline(req.priority)
                raise ProviderUnavailableError(self.id, f"LM Studio request failed ({type(exc).__name__}): {exc}", is_local_offline=True) from exc

            if resp.status_code >= 500:
                vram_arbitrator.mark_offline(req.priority)
                raise ProviderUnavailableError(self.id, f"LM Studio HTTP {resp.status_code}: {resp.text[:300]}", is_local_offline=True)
            if resp.status_code >= 400:
                raise ProviderCallError(self.id, f"LM Studio HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            raw = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            content = strip_thought_blocks(str(raw))
            if not content:
                raise ProviderCallError(self.id, "LM Studio returned empty content")

            vram_arbitrator.mark_online()
            usage = data.get("usage") or {}
            return LlmResponse(
                content=content,
                provider_id=self.id,
                model=target_model,
                tokens_in=int(usage.get("prompt_tokens", 0)),
                tokens_out=int(usage.get("completion_tokens", 0)),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        try:
            return await vram_arbitrator.run(_execute, priority=req.priority)
        except VramUnavailableError as exc:
            raise ProviderUnavailableError(self.id, str(exc), is_local_offline=True) from exc

    async def list_models(self) -> list[dict[str, Any]]:
        client = get_http_client()
        timeout = httpx.Timeout(connect=config.LM_CONNECT_TIMEOUT_MS / 1000.0, read=4.0, write=3.0, pool=3.0)
        try:
            resp = await client.get(f"{self._base_url}/api/v1/models", timeout=timeout)
            if resp.status_code < 400:
                raw_models = resp.json().get("models") if isinstance(resp.json(), dict) else []
                if isinstance(raw_models, list):
                    out: list[dict[str, Any]] = []
                    for m in raw_models:
                        if not isinstance(m, dict):
                            continue
                        mid = str(m.get("key") or m.get("id") or "").strip()
                        if not mid:
                            continue
                        loaded = bool(m.get("loaded_instances"))
                        ctx = m.get("max_context_length")
                        disp = str(m.get("display_name") or mid).strip()
                        out.append(
                            {
                                "id": mid,
                                "label": f"{disp} (loaded)" if loaded else disp,
                                "loaded": loaded,
                                "context_length": int(ctx) if isinstance(ctx, int) else None,
                            }
                        )
                    vram_arbitrator.mark_online()
                    return sorted(out, key=lambda item: (not item["loaded"], item["id"].lower()))
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(self.id, f"LM Studio unreachable: {exc}") from exc

        # Fallback to OpenAI-compatible /v1/models for older LM Studio builds
        try:
            resp2 = await client.get(f"{self._base_url}/v1/models", timeout=timeout)
            resp2.raise_for_status()
            rows = (resp2.json() or {}).get("data") or []
            vram_arbitrator.mark_online()
            return [
                {"id": str(r["id"]), "label": str(r["id"]), "loaded": False}
                for r in rows
                if isinstance(r, dict) and r.get("id")
            ]
        except Exception as exc:
            raise ProviderUnavailableError(self.id, f"LM Studio models discovery failed: {exc}") from exc

    async def health_check(self) -> dict[str, Any]:
        client = get_http_client()
        try:
            models = await vram_arbitrator.fetch_models(client, self._base_url, priority=VramPriority.P0)
            vram_arbitrator.mark_online()
            return {"ok": True, "provider_id": self.id, "kind": self.kind, "models_count": len(models)}
        except Exception as exc:
            return {"ok": False, "provider_id": self.id, "kind": self.kind, "error": str(exc)}
