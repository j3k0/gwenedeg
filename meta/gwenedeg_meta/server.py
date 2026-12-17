"""OpenAI-compatible HTTP facade for the model supervisor."""

from __future__ import annotations

import asyncio
from collections import deque
import hmac
import json
import logging
from pathlib import Path
from typing import Any

from aiohttp import ClientError, ClientTimeout, hdrs, web

from .config import ModelConfig
from .supervisor import ModelSupervisor, ModelUnavailable, ShuttingDown, TooManyWaiting


LOG = logging.getLogger("gwenedeg_meta.server")
UI_HTML_PATH = Path(__file__).with_name("ui.html")
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def error_object(message: str, *, kind: str = "invalid_request_error", param: str | None = None, code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}


def error_response(status: int, message: str, **kwargs: Any) -> web.Response:
    headers = {"Retry-After": "1"} if status == 503 else None
    return web.json_response(error_object(message, **kwargs), status=status, headers=headers)


def anthropic_error_response(status: int, message: str, *, kind: str = "invalid_request_error") -> web.Response:
    headers = {"Retry-After": "1"} if status == 503 else None
    return web.json_response({"type": "error", "error": {"type": kind, "message": message}}, status=status, headers=headers)


def response_headers(headers: Any) -> dict[str, str]:
    return {name: value for name, value in headers.items() if name.lower() not in HOP_BY_HOP}


class MetaApplication:
    def __init__(self, supervisor: ModelSupervisor, *, api_key: str | None = None) -> None:
        self.supervisor = supervisor
        self.api_key = api_key
        self._recent: deque[dict[str, Any]] = deque(maxlen=30)
        self._seen_recent: set[tuple[Any, ...]] = set()
        self.app = web.Application(client_max_size=supervisor.config.client_max_size)
        self.app.router.add_get("/", self.ui)
        self.app.router.add_get("/index.html", self.ui)
        self.app.router.add_get("/health", self.health)
        self.app.router.add_get("/v1/health", self.health)
        self.app.router.add_get("/status", self.status)
        self.app.router.add_get("/v1/status", self.status)
        self.app.router.add_get("/v1/models", self.models)
        self.app.router.add_get("/models", self.models)
        self.app.router.add_get("/v1/models/{name}", self.model)
        self.app.router.add_get("/models/{name}", self.model)
        self.app.router.add_post("/v1/chat/completions", self.chat)
        self.app.router.add_post("/chat/completions", self.chat)
        self.app.router.add_post("/v1/messages", self.messages)
        self.app.router.add_post("/messages", self.messages)
        self.app.router.add_post("/v1/messages/count_tokens", self.messages)
        self.app.router.add_post("/messages/count_tokens", self.messages)

    def authorized(self, request: web.Request) -> bool:
        if self.api_key is None:
            return True
        supplied = request.headers.get(hdrs.AUTHORIZATION, "")
        if hmac.compare_digest(supplied, f"Bearer {self.api_key}"):
            return True
        x_key = request.headers.get("x-api-key", "")
        return bool(x_key) and hmac.compare_digest(x_key, self.api_key)

    async def ui(self, request: web.Request) -> web.Response:
        if not UI_HTML_PATH.is_file():
            return error_response(404, "dashboard UI asset is missing", kind="not_found_error")
        return web.Response(
            body=UI_HTML_PATH.read_bytes(),
            content_type="text/html",
            charset="utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response(self.supervisor.status())

    async def status(self, request: web.Request) -> web.Response:
        if not self.authorized(request):
            return error_response(401, "invalid or missing API key", kind="authentication_error", code="invalid_api_key")
        st = self.supervisor.status()
        backend_status: dict[str, Any] | None = None
        url = self.supervisor.active_backend_url()
        if url:
            try:
                session = self.supervisor.backend_session()
                headers: dict[str, str] = {}
                if self.api_key is not None:
                    headers[hdrs.AUTHORIZATION] = f"Bearer {self.api_key}"
                async with session.get(
                    url + "/status",
                    headers=headers,
                    timeout=ClientTimeout(total=2.0),
                ) as resp:
                    if resp.status == 200:
                        backend_status = await resp.json()
            except Exception:
                backend_status = None
        if isinstance(backend_status, dict):
            self._merge_recent(url or "", backend_status)
        payload: dict[str, Any] = {
            "engine": "gwenedeg-meta",
            "mode": "meta",
            "status": st["status"],
            "active_model": st["model"],
            "default_model": self.supervisor.config.default_model,
            "backend_state": st["backend_state"],
            "backend_active": st["backend_active"],
            "switching_to": st["switching_to"],
            "waiting": st["waiting"],
            "models": [
                {
                    "id": model.name,
                    "context_length": model.context_length,
                    "active": model.name == st["model"],
                    "switching": model.name == st["switching_to"],
                }
                for model in self.supervisor.models.values()
            ],
            "recent": list(self._recent),
            "backend": backend_status,
        }
        return web.json_response(payload, headers={"Cache-Control": "no-store"})

    def _merge_recent(self, backend_url: str, backend_status: dict[str, Any]) -> None:
        items = backend_status.get("recent")
        if not isinstance(items, list):
            return
        boot_id = backend_status.get("boot_id", 0)
        model_id = None
        model_obj = backend_status.get("model")
        if isinstance(model_obj, dict):
            model_id = model_obj.get("id")
        for item in items:
            if not isinstance(item, dict):
                continue
            seq = item.get("seq")
            if seq is not None:
                key: tuple[Any, ...] = (backend_url, boot_id, seq)
            else:
                key = (backend_url, item.get("ts"), item.get("prompt_n"), item.get("gen_n"), item.get("total_s"))
            if key in self._seen_recent:
                continue
            self._seen_recent.add(key)
            if len(self._seen_recent) > 200:
                self._seen_recent.clear()
                self._seen_recent.add(key)
            rec = dict(item)
            if not rec.get("model") and model_id:
                rec["model"] = model_id
            self._recent.append(rec)

    @staticmethod
    def _model_object(model: ModelConfig) -> dict[str, Any]:
        obj: dict[str, Any] = {
            "id": model.name,
            "object": "model",
            "created": 0,
            "owned_by": "gwenedeg-meta",
        }
        if model.context_length is not None:
            obj["context_length"] = model.context_length
            obj["max_model_len"] = model.context_length
        return obj

    async def models(self, request: web.Request) -> web.Response:
        if not self.authorized(request):
            return error_response(401, "invalid or missing API key", kind="authentication_error", code="invalid_api_key")
        return web.json_response({
            "object": "list",
            "data": [self._model_object(model) for model in self.supervisor.models.values()],
        })

    async def model(self, request: web.Request) -> web.Response:
        if not self.authorized(request):
            return error_response(401, "invalid or missing API key", kind="authentication_error", code="invalid_api_key")
        name = request.match_info["name"]
        model = self.supervisor.models.get(name)
        if model is None:
            return error_response(404, f"The model {name!r} does not exist", kind="not_found_error", param="model", code="model_not_found")
        return web.json_response(self._model_object(model))

    async def chat(self, request: web.Request) -> web.StreamResponse:
        if not self.authorized(request):
            return error_response(401, "invalid or missing API key", kind="authentication_error", code="invalid_api_key")
        try:
            body = await request.read()
        except Exception as exc:
            return error_response(400, f"cannot read request body: {exc}")
        try:
            document = json.loads(body)
            if not isinstance(document, dict):
                raise ValueError("the top-level JSON value must be an object")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            return error_response(400, f"invalid JSON in the request body: {exc}", code="invalid_json")
        requested = document.get("model")
        if requested is not None and not isinstance(requested, str):
            return error_response(400, "'model' must be a string", param="model")
        try:
            name = self.supervisor.resolve_model(requested)
        except KeyError as exc:
            message = str(exc.args[0])
            if requested is None:
                return error_response(400, message, param="model", code="model_required")
            return error_response(404, message, kind="not_found_error", param="model", code="model_not_found")

        try:
            async with self.supervisor.lease(name) as backend:
                return await self._forward(request, body, backend.url)  # type: ignore[arg-type]
        except ShuttingDown as exc:
            return error_response(503, str(exc), code="shutting_down")
        except TooManyWaiting as exc:
            return error_response(503, str(exc), code="overloaded")
        except ModelUnavailable as exc:
            LOG.error("model startup failed: %s", exc)
            return error_response(503, str(exc), kind="server_error", code="model_unavailable")
        except (ClientError, asyncio.TimeoutError) as exc:
            return error_response(502, f"backend request failed: {exc}", kind="server_error", code="backend_unavailable")

    async def messages(self, request: web.Request) -> web.StreamResponse:
        if not self.authorized(request):
            return anthropic_error_response(401, "invalid or missing API key", kind="authentication_error")
        try:
            body = await request.read()
        except Exception as exc:
            return anthropic_error_response(400, f"cannot read request body: {exc}")
        try:
            document = json.loads(body)
            if not isinstance(document, dict):
                raise ValueError("the top-level JSON value must be an object")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            return anthropic_error_response(400, f"invalid JSON in the request body: {exc}")
        requested = document.get("model")
        if requested is not None and not isinstance(requested, str):
            return anthropic_error_response(400, "'model' must be a string")
        try:
            name = self.supervisor.resolve_model(requested)
        except KeyError as exc:
            # Claude Code also sends helper calls with claude-haiku/sonnet names: keep the active or default model.
            active_name = self.supervisor.status().get("model")
            if isinstance(active_name, str) and active_name in self.supervisor.models:
                name = active_name
            elif self.supervisor.config.default_model:
                name = self.supervisor.config.default_model
            else:
                return anthropic_error_response(404, str(exc.args[0]), kind="not_found_error")

        try:
            async with self.supervisor.lease(name) as backend:
                return await self._forward(request, body, backend.url)  # type: ignore[arg-type]
        except ShuttingDown as exc:
            return anthropic_error_response(503, str(exc), kind="overloaded_error")
        except TooManyWaiting as exc:
            return anthropic_error_response(503, str(exc), kind="overloaded_error")
        except ModelUnavailable as exc:
            LOG.error("model startup failed: %s", exc)
            return anthropic_error_response(503, str(exc), kind="overloaded_error")
        except (ClientError, asyncio.TimeoutError) as exc:
            return anthropic_error_response(502, f"backend request failed: {exc}", kind="api_error")

    async def _forward(self, request: web.Request, body: bytes, base_url: str) -> web.StreamResponse:
        headers = response_headers(request.headers)
        headers.pop(hdrs.HOST, None)
        headers.pop(hdrs.CONTENT_LENGTH, None)
        if request.remote:
            existing_xff = next((v for k, v in headers.items() if k.lower() == "x-forwarded-for"), None)
            if existing_xff:
                if request.remote not in [p.strip() for p in existing_xff.split(",")]:
                    for k in list(headers):
                        if k.lower() == "x-forwarded-for":
                            del headers[k]
                    headers["X-Forwarded-For"] = f"{existing_xff}, {request.remote}"
            else:
                headers["X-Forwarded-For"] = request.remote
        session = self.supervisor.backend_session()
        upstream = await session.request(request.method, base_url + request.path, data=body, headers=headers)
        try:
            downstream = web.StreamResponse(status=upstream.status, reason=upstream.reason)
            for name, value in upstream.headers.items():
                if name.lower() not in HOP_BY_HOP and name.lower() != hdrs.CONTENT_LENGTH.lower():
                    downstream.headers[name] = value
            if upstream.content_length is not None:
                downstream.content_length = upstream.content_length
            if downstream.content_length is None:
                downstream.enable_chunked_encoding()
            await downstream.prepare(request)
            try:
                async for chunk in upstream.content.iter_any():
                    await downstream.write(chunk)
                await downstream.write_eof()
            except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
                # Closing upstream propagates disconnect to gwenedeg, which cancels its engine job.
                upstream.close()
                raise
            except (ClientError, asyncio.TimeoutError) as exc:
                # Headers are already gone: constructing a 502 here would be invalid and, worse, could
                # leave a chunked client waiting forever. Abort both transports to terminate the partial
                # response unambiguously. Connection failures before prepare still become a normal 502.
                upstream.close()
                downstream.force_close()
                if request.transport is not None:
                    request.transport.abort()
                LOG.warning("upstream response for %s failed after headers: %s", request.path, exc)
            return downstream
        finally:
            upstream.release()


def create_app(supervisor: ModelSupervisor, *, api_key: str | None = None) -> web.Application:
    return MetaApplication(supervisor, api_key=api_key).app
