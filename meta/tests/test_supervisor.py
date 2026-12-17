from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import aiohttp
from aiohttp import web

from gwenedeg_meta.config import Config, ModelConfig
from gwenedeg_meta.server import create_app
from gwenedeg_meta.supervisor import ModelSupervisor


FAKE = Path(__file__).with_name("fake_backend.py")


class SupervisorIntegrationTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="gwenedeg-meta-test-")
        self.root = Path(self.temp.name)
        self.events = self.root / "events"
        self.events.touch()
        self.client: aiohttp.ClientSession | None = None
        self.runner: web.AppRunner | None = None
        self.supervisor: ModelSupervisor | None = None
        self.base_url = ""

    async def asyncTearDown(self) -> None:
        if self.client:
            await self.client.close()
        if self.supervisor:
            await self.supervisor.close()
        if self.runner:
            await self.runner.cleanup()
        self.temp.cleanup()

    def command(self, model: str) -> tuple[str, ...]:
        return (sys.executable, str(FAKE), "--model", model, "--events", str(self.events), "--port", "0")

    async def start_service(
        self, names: tuple[str, ...] = ("alpha", "beta"), api_key: str | None = None, **overrides
    ) -> None:
        models = {
            name: ModelConfig(name=name, command=self.command(name), cwd=self.root, startup_timeout=5)
            for name in names
        }
        values = dict(
            host="127.0.0.1",
            port=0,
            state_dir=self.root / "state",
            models=models,
            default_model=names[0],
            startup_timeout=5,
            drain_timeout=5,
            terminate_timeout=2,
            max_waiting=20,
        )
        values.update(overrides)
        self.supervisor = ModelSupervisor(Config(**values), api_key=api_key)
        await self.supervisor.start()
        self.runner = web.AppRunner(create_app(self.supervisor, api_key=api_key), access_log=None, handler_cancellation=True)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        assert site._server and site._server.sockets
        port = site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self.client = aiohttp.ClientSession()

    async def chat(self, model: str | None, **body) -> tuple[int, dict]:
        assert self.client
        payload = dict(body)
        if model is not None:
            payload["model"] = model
        async with self.client.post(self.base_url + "/v1/chat/completions", json=payload) as response:
            return response.status, await response.json()

    def event_lines(self) -> list[str]:
        return self.events.read_text().splitlines()

    async def wait_for_event(self, text: str, timeout: float = 3) -> None:
        async def poll() -> None:
            while not any(text in line for line in self.event_lines()):
                await asyncio.sleep(0.01)
        await asyncio.wait_for(poll(), timeout)

    async def test_same_model_is_shared_and_missing_model_uses_default(self) -> None:
        await self.start_service()
        results = await asyncio.gather(*(self.chat(None, text=str(i), delay=0.03) for i in range(6)))
        self.assertEqual([status for status, _ in results], [200] * 6)
        self.assertEqual({body["model"] for _, body in results}, {"alpha"})
        self.assertEqual(sum(line.startswith("alpha start ") for line in self.event_lines()), 1)

    async def test_stream_is_pinned_until_last_byte_before_switch(self) -> None:
        await self.start_service()
        assert self.client

        async def stream_alpha() -> str:
            async with self.client.post(
                self.base_url + "/v1/chat/completions",
                json={"model": "alpha", "text": "stream", "stream": True, "delay": 0.08},
            ) as response:
                self.assertEqual(response.status, 200)
                return (await response.read()).decode()

        alpha = asyncio.create_task(stream_alpha())
        await self.wait_for_event("alpha request_start")
        beta = asyncio.create_task(self.chat("beta", text="next"))
        await asyncio.sleep(0.03)
        self.assertFalse(any(line.startswith("beta start ") for line in self.event_lines()))
        alpha_text, beta_result = await asyncio.gather(alpha, beta)
        self.assertIn("alpha:stream", alpha_text)
        self.assertEqual(beta_result, (200, {"model": "beta", "text": "beta:next"}))
        lines = self.event_lines()
        self.assertLess(next(i for i, line in enumerate(lines) if line.startswith("alpha stop ")),
                        next(i for i, line in enumerate(lines) if line.startswith("beta start ")))

    async def test_competing_switches_never_overlap_backends(self) -> None:
        await self.start_service(("alpha", "beta", "gamma"))
        self.assertEqual((await self.chat("alpha"))[0], 200)
        requests = [
            self.chat("beta", text="b1", delay=0.03),
            self.chat("gamma", text="g1", delay=0.03),
            self.chat("alpha", text="a2", delay=0.03),
            self.chat("beta", text="b2", delay=0.03),
        ]
        results = await asyncio.gather(*requests)
        self.assertTrue(all(status == 200 for status, _ in results), results)
        last_pid = None
        for line in self.event_lines():
            model, event, pid = line.split()
            if event == "start":
                self.assertIsNone(last_pid, f"backend overlap near {line}: {self.event_lines()}")
                last_pid = pid
            elif event == "stop":
                self.assertEqual(last_pid, pid)
                last_pid = None

    async def test_failed_replacement_leaves_no_backend_and_can_retry(self) -> None:
        await self.start_service()
        self.assertEqual((await self.chat("alpha"))[0], 200)
        assert self.supervisor
        self.supervisor.models["beta"] = ModelConfig(
            "beta", (sys.executable, "-c", "raise SystemExit(9)"), self.root, startup_timeout=1
        )
        status, body = await self.chat("beta")
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["code"], "model_unavailable")
        self.assertIsNone(self.supervisor.status()["model"])
        self.assertEqual((await self.chat("alpha", text="again"))[0], 200)
        lines = self.event_lines()
        self.assertEqual(sum(line.startswith("alpha start ") for line in lines), 2)

    async def test_os_lock_is_held_by_execed_backend(self) -> None:
        await self.start_service()
        self.assertEqual((await self.chat("alpha"))[0], 200)
        assert self.supervisor
        marker = self.root / "must-not-exist"
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "gwenedeg_meta._backend",
            "--lock", str(self.supervisor.config.state_dir / "backend.lock"),
            "--parent-pid", str(os.getpid()), "--",
            sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(process.communicate(), 3)
        self.assertEqual(process.returncode, 73, stderr.decode())
        self.assertFalse(marker.exists())

    async def test_close_drains_active_request_and_rejects_new(self) -> None:
        await self.start_service()
        first = asyncio.create_task(self.chat("alpha", text="last", delay=0.15))
        await self.wait_for_event("alpha request_start")
        assert self.supervisor
        closing = asyncio.create_task(self.supervisor.close())
        await asyncio.sleep(0.03)
        self.assertEqual((await self.chat("alpha"))[0], 503)
        self.assertEqual(await first, (200, {"model": "alpha", "text": "alpha:last"}))
        await asyncio.wait_for(closing, 3)
        self.assertTrue(any(line.startswith("alpha stop ") for line in self.event_lines()))

    async def test_disconnect_before_headers_cancels_lease_and_allows_switch(self) -> None:
        await self.start_service()
        body = json.dumps({"model": "alpha", "delay": 10}).encode()
        reader, writer = await asyncio.open_connection("127.0.0.1", int(self.base_url.rsplit(":", 1)[1]))
        writer.write(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            + f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        await self.wait_for_event("alpha request_start")
        writer.close()
        await writer.wait_closed()
        status, response = await asyncio.wait_for(self.chat("beta", text="after-disconnect"), 3)
        self.assertEqual(status, 200)
        self.assertEqual(response["model"], "beta")

    async def test_upstream_truncation_aborts_downstream_instead_of_hanging(self) -> None:
        await self.start_service()
        assert self.client
        async with self.client.post(
            self.base_url + "/v1/chat/completions", json={"model": "alpha", "fail_stream": True}
        ) as response:
            self.assertEqual(response.status, 200)
            with self.assertRaises((aiohttp.ClientError, ConnectionError, asyncio.IncompleteReadError)):
                await asyncio.wait_for(response.read(), 2)
        self.assertEqual((await self.chat("alpha", text="still-alive"))[0], 200)

    async def test_lease_drain_timeout_terminates_stalled_response_and_switches(self) -> None:
        await self.start_service(drain_timeout=0.1, terminate_timeout=0.2)
        stalled = asyncio.create_task(self.chat("alpha", delay=10))
        await self.wait_for_event("alpha request_start")
        switched = asyncio.create_task(self.chat("beta", text="bounded"))
        status, body = await asyncio.wait_for(switched, 3)
        self.assertEqual(status, 200)
        self.assertEqual(body["model"], "beta")
        await asyncio.gather(stalled, return_exceptions=True)
        alpha_pid = int(next(line.split()[2] for line in self.event_lines() if line.startswith("alpha start ")))
        with self.assertRaises(ProcessLookupError):
            os.kill(alpha_pid, 0)
        self.assertTrue(any(line.startswith("beta start ") for line in self.event_lines()))

    async def test_overlong_log_line_is_truncated_and_pipe_keeps_draining(self) -> None:
        await self.start_service()
        assert self.supervisor
        alpha = self.supervisor.models["alpha"]
        self.supervisor.models["alpha"] = ModelConfig(
            "alpha", (*alpha.command, "--long-line"), alpha.cwd, startup_timeout=5
        )
        self.assertEqual((await self.chat("alpha"))[0], 200)
        self.assertEqual((await self.chat("beta"))[0], 200)
        self.assertTrue(any(line.startswith("alpha stop ") for line in self.event_lines()))

    async def test_cancelling_graceful_stop_still_reaps_process(self) -> None:
        await self.start_service(drain_timeout=0)
        self.assertEqual((await self.chat("alpha"))[0], 200)
        assert self.supervisor and self.client
        backend = self.supervisor._backend
        assert backend
        direct = asyncio.create_task(self.client.post(
            backend.url + "/v1/chat/completions", json={"model": "alpha", "delay": 10}
        ))
        await self.wait_for_event("alpha request_start")
        stopping = asyncio.create_task(self.supervisor._stop_backend(backend))
        await self.wait_for_event("alpha drain")
        stopping.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await stopping
        self.assertTrue(backend.waiter.done())
        self.assertFalse(backend.waiter.cancelled())
        self.assertIsNotNone(backend.process.returncode)
        self.assertTrue(all(task.done() for task in backend.output_tasks))
        with self.assertRaises(ProcessLookupError):
            os.kill(backend.process.pid, 0)
        await asyncio.gather(direct, return_exceptions=True)

    async def test_repeated_cancellation_during_spawn_still_reaps_child(self) -> None:
        await self.start_service()
        original = asyncio.create_subprocess_exec
        entered = asyncio.Event()
        release = asyncio.Event()
        created = []

        async def delayed_spawn(*args, **kwargs):
            entered.set()
            await release.wait()
            process = await original(*args, **kwargs)
            created.append(process)
            return process

        asyncio.create_subprocess_exec = delayed_spawn
        try:
            starting = asyncio.create_task(self.supervisor._acquire("alpha"))
            await entered.wait()
            starting.cancel()
            await asyncio.sleep(0.02)
            starting.cancel()
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(starting, 3)
            self.assertEqual(len(created), 1)
            await asyncio.wait_for(created[0].wait(), 2)
            self.assertIsNotNone(created[0].returncode)
        finally:
            asyncio.create_subprocess_exec = original

    async def test_api_key_protects_models_and_chat_but_not_health(self) -> None:
        await self.start_service(api_key="secret")
        assert self.client
        async with self.client.get(self.base_url + "/v1/models") as response:
            self.assertEqual(response.status, 401)
        async with self.client.get(self.base_url + "/status") as response:
            self.assertEqual(response.status, 401)
        self.assertEqual((await self.chat("alpha"))[0], 401)
        async with self.client.get(self.base_url + "/health") as response:
            self.assertEqual(response.status, 200)
        async with self.client.get(self.base_url + "/") as response:
            self.assertEqual(response.status, 200)
            self.assertIn("text/html", response.headers.get("Content-Type", ""))
            self.assertIn("Gwenedeg", await response.text())
        async with self.client.get(
            self.base_url + "/status", headers={"Authorization": "Bearer secret"}
        ) as response:
            self.assertEqual(response.status, 200)
            payload = await response.json()
            self.assertEqual(payload["mode"], "meta")
            self.assertEqual([m["id"] for m in payload["models"]], ["alpha", "beta"])
        async with self.client.post(
            self.base_url + "/v1/chat/completions",
            json={"model": "alpha"}, headers={"Authorization": "Bearer secret"},
        ) as response:
            self.assertEqual(response.status, 200)
        # Anthropic /v1/messages supports x-api-key and falls back to active model for claude-* helper names
        async with self.client.post(
            self.base_url + "/v1/messages",
            json={"model": "claude-haiku-4-5-20251001", "text": "anth"},
        ) as response:
            self.assertEqual(response.status, 401)
            self.assertEqual((await response.json())["type"], "error")
        async with self.client.post(
            self.base_url + "/v1/messages",
            json={"model": "claude-haiku-4-5-20251001", "text": "anth"},
            headers={"x-api-key": "secret"},
        ) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), {"model": "alpha", "text": "alpha:anth"})

    async def test_models_health_and_validation(self) -> None:
        models = {
            "alpha": ModelConfig(name="alpha", command=self.command("alpha"), cwd=self.root, startup_timeout=5, context_length=131072),
            "beta": ModelConfig(name="beta", command=self.command("beta"), cwd=self.root, startup_timeout=5),
        }
        await self.start_service(models=models)
        assert self.client
        async with self.client.get(self.base_url + "/v1/models") as response:
            data = await response.json()
            self.assertEqual([item["id"] for item in data["data"]], ["alpha", "beta"])
            self.assertEqual(data["data"][0]["context_length"], 131072)
            self.assertEqual(data["data"][0]["max_model_len"], 131072)
            self.assertNotIn("context_length", data["data"][1])
            self.assertNotIn("max_model_len", data["data"][1])
        async with self.client.get(self.base_url + "/v1/models/alpha") as response:
            item = await response.json()
            self.assertEqual(item["context_length"], 131072)
            self.assertEqual(item["max_model_len"], 131072)
        self.assertEqual((await self.chat("missing"))[0], 404)
        async with self.client.post(self.base_url + "/v1/chat/completions", data=b"not-json") as response:
            self.assertEqual(response.status, 400)
        async with self.client.get(self.base_url + "/health") as response:
            self.assertEqual((await response.json())["backend_state"], "idle")

    async def test_status_preserves_recent_across_model_switches_and_forwards_ip(self) -> None:
        await self.start_service()
        assert self.client
        async with self.client.post(
            self.base_url + "/v1/chat/completions",
            json={"model": "alpha", "text": "one"},
            headers={"X-Gwenedeg-Client": "Playground"},
        ) as resp:
            self.assertEqual(resp.status, 200)
        async with self.client.get(self.base_url + "/status") as resp:
            self.assertEqual(resp.status, 200)
            st1 = await resp.json()
        self.assertEqual(len(st1["recent"]), 1)
        self.assertEqual(st1["recent"][0]["model"], "alpha")
        self.assertEqual(st1["recent"][0]["client"], "Playground")
        self.assertEqual(st1["recent"][0]["peer"], "127.0.0.1")

        # Switch to beta and verify alpha's recent entry is preserved alongside beta's
        async with self.client.post(
            self.base_url + "/v1/chat/completions",
            json={"model": "beta", "text": "two"},
            headers={"User-Agent": "claude-cli/2.1.0"},
        ) as resp:
            self.assertEqual(resp.status, 200)
        async with self.client.get(self.base_url + "/status") as resp:
            self.assertEqual(resp.status, 200)
            st2 = await resp.json()
        self.assertEqual([r["model"] for r in st2["recent"]], ["alpha", "beta"])
        self.assertEqual([r["client"] for r in st2["recent"]], ["Playground", "claude-cli/2.1.0"])


if __name__ == "__main__":
    unittest.main()
