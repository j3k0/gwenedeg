"""A real HTTP child process used by the supervisor integration tests."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
from pathlib import Path

from aiohttp import web


class FakeBackend:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.active = 0
        self.draining = False
        self.accept_new = True
        self.closed = False
        self.stop = asyncio.Event()
        self.events = Path(args.events)
        self.recent: list[dict[str, object]] = []
        self.seq = 0

    def event(self, name: str) -> None:
        with self.events.open("a", encoding="utf-8") as stream:
            stream.write(f"{self.args.model} {name} {os.getpid()}\n")
            stream.flush()

    def check_idle(self) -> None:
        if self.draining and self.active == 0 and not self.closed:
            self.closed = True
            self.stop.set()

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response(
            {"status": "shutting down" if self.draining else "ok", "model": self.args.model,
             "running": self.active, "queued": 0},
            status=503 if self.draining else 200,
        )

    async def status(self, request: web.Request) -> web.Response:
        return web.json_response(
            {"engine": "gwenedeg", "mode": "serve", "status": "ok", "boot_id": os.getpid(),
             "model": {"id": self.args.model}, "recent": self.recent}
        )

    async def shutdown(self, request: web.Request) -> web.Response:
        body = await request.json() if request.body_exists else {}
        accept_new = body.get("accept_new", True)
        if not isinstance(accept_new, bool):
            return web.json_response({"error": "accept_new must be boolean"}, status=400)
        self.draining = True
        self.accept_new = self.accept_new and accept_new
        self.event("drain")
        self.check_idle()
        return web.json_response({"status": "shutting down", "accept_new": self.accept_new}, status=202)

    async def chat(self, request: web.Request) -> web.StreamResponse:
        if self.closed or (self.draining and not self.accept_new):
            return web.json_response({"error": "shutting down"}, status=503)
        self.active += 1
        self.event("request_start")
        try:
            body = await request.json()
            text = f"{self.args.model}:{body.get('text', 'ok')}"
            delay = float(body.get("delay", 0))
            if body.get("fail_stream"):
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                await response.write(b"data: {\"partial\": true}\n\n")
                await asyncio.sleep(0.02)
                assert request.transport
                request.transport.abort()
                return response
            if body.get("stream"):
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                for index in range(3):
                    await asyncio.sleep(delay)
                    payload = {"model": self.args.model, "part": index, "text": text}
                    await response.write(f"data: {json.dumps(payload)}\n\n".encode())
                await response.write(b"data: [DONE]\n\n")
                await response.write_eof()
                return response
            await asyncio.sleep(delay)
            self.seq += 1
            self.recent.append({
                "seq": self.seq,
                "ts": self.seq,
                "status": 200,
                "model": self.args.model,
                "client": request.headers.get("X-Gwenedeg-Client") or request.headers.get("User-Agent", ""),
                "peer": request.headers.get("X-Forwarded-For", ""),
                "prompt_n": 10,
                "cache_n": 0,
                "gen_n": 5,
                "pp_tps": 100.0,
                "tg_tps": 20.0,
                "mtp_accept_pct": -1.0,
                "total_s": 0.25,
                "finish": "stop",
            })
            return web.json_response({"model": self.args.model, "text": text})
        finally:
            self.active -= 1
            self.event("request_end")
            self.check_idle()

    async def run(self) -> None:
        if self.args.long_line:
            print("x" * 70000, file=__import__("sys").stderr, flush=True)
        app = web.Application()
        app.router.add_get("/health", self.health)
        app.router.add_get("/status", self.status)
        app.router.add_post("/shutdown", self.shutdown)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_post("/v1/messages", self.chat)
        app.router.add_post("/v1/messages/count_tokens", self.chat)
        runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", self.args.port)
        await site.start()
        assert site._server and site._server.sockets
        port = site._server.sockets[0].getsockname()[1]
        self.event("start")
        print(f"gwenedeg serve: listening on http://127.0.0.1:{port}", file=__import__("sys").stderr, flush=True)

        def terminate() -> None:
            self.draining = True
            self.accept_new = False
            self.check_idle()

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, terminate)
        try:
            await self.stop.wait()
        finally:
            await runner.cleanup()
            self.event("stop")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--long-line", action="store_true")
    args = parser.parse_args()
    asyncio.run(FakeBackend(args).run())


if __name__ == "__main__":
    main()
