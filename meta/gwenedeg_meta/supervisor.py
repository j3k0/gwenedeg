"""Process supervision and race-free model switching."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import re
import signal
import sys
from typing import AsyncIterator

import aiohttp

from .config import Config, ModelConfig


LOG = logging.getLogger("gwenedeg_meta.supervisor")
LISTENING = re.compile(r"listening on (https?://\S+)")


class SupervisorError(RuntimeError):
    """Base class for expected request-facing failures."""


class ShuttingDown(SupervisorError):
    pass


class TooManyWaiting(SupervisorError):
    pass


class ModelUnavailable(SupervisorError):
    pass


@dataclass(slots=True)
class Backend:
    model: ModelConfig
    process: asyncio.subprocess.Process
    waiter: asyncio.Task[int]
    url_future: asyncio.Future[str]
    output_tasks: list[asyncio.Task[None]] = field(default_factory=list)
    recent_output: deque[str] = field(default_factory=lambda: deque(maxlen=30))
    url: str | None = None
    active: int = 0
    stopping: bool = False
    idle: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.idle.set()


class ModelSupervisor:
    """Own at most one direct backend process and pin it for each proxied request.

    The switch lock covers admission as well as process transitions. A lease cannot be acquired while a
    switch is in progress, and a backend cannot be drained until every lease (including streaming response
    writes) has ended. The separate OS flock in _backend.py protects against other supervisor instances.
    """

    def __init__(self, config: Config, *, api_key: str | None = None) -> None:
        self.config = config
        self.api_key = api_key
        self._lock = asyncio.Lock()
        self._backend: Backend | None = None
        self._session: aiohttp.ClientSession | None = None
        self._accepting = False
        self._waiting = 0
        self._switching_to: str | None = None
        self._lock_path = config.state_dir / "backend.lock"

    async def start(self) -> None:
        self.config.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        timeout = aiohttp.ClientTimeout(total=None, connect=5, sock_connect=5)
        self._session = aiohttp.ClientSession(timeout=timeout, auto_decompress=False)
        self._accepting = True

    @property
    def models(self) -> dict[str, ModelConfig]:
        return self.config.models

    @property
    def accepting(self) -> bool:
        return self._accepting

    def status(self) -> dict[str, object]:
        backend = self._backend
        return {
            "status": "ok" if self._accepting else "shutting down",
            "model": backend.model.name if backend and not backend.stopping else None,
            "backend_state": (
                "running" if backend and backend.process.returncode is None and not backend.stopping
                else "draining" if backend
                else "idle"
            ),
            "backend_active": backend.active if backend else 0,
            "switching_to": self._switching_to,
            "waiting": self._waiting,
        }

    def active_backend_url(self) -> str | None:
        backend = self._backend
        if backend and backend.url and not backend.stopping and backend.process.returncode is None:
            return backend.url
        return None

    def resolve_model(self, requested: str | None) -> str:
        name = requested if requested is not None else self.config.default_model
        if name is None:
            raise KeyError("request field 'model' is required when server.default_model is not configured")
        if name not in self.config.models:
            raise KeyError(f"The model {name!r} does not exist")
        return name

    @asynccontextmanager
    async def lease(self, model_name: str) -> AsyncIterator[Backend]:
        backend = await self._acquire(model_name)
        try:
            yield backend
        finally:
            # Event-loop-only mutation: no await between decrement and the idle notification.
            backend.active -= 1
            if backend.active == 0:
                backend.idle.set()

    async def _acquire(self, model_name: str) -> Backend:
        if not self._accepting:
            raise ShuttingDown("the meta server is shutting down")
        if self._waiting >= self.config.max_waiting:
            raise TooManyWaiting("too many requests waiting for a model switch")
        self._waiting += 1
        try:
            async with self._lock:
                if not self._accepting:
                    raise ShuttingDown("the meta server is shutting down")
                model = self.config.models[model_name]
                current = self._backend
                if (
                    current
                    and current.model.name == model_name
                    and not current.stopping
                    and current.process.returncode is None
                ):
                    current.active += 1
                    current.idle.clear()
                    return current

                self._switching_to = model_name
                try:
                    if current:
                        # No new lease can appear while _lock is held. Existing response streams finish
                        # before the backend sees /shutdown, so the old model never disappears mid-reply.
                        drained = await self._wait_leases(current)
                        await self._stop_backend(current, force=not drained)
                    backend = await self._start_backend(model)
                    self._backend = backend
                finally:
                    self._switching_to = None
                backend.active += 1
                backend.idle.clear()
                return backend
        finally:
            self._waiting -= 1

    async def _read_output(
        self,
        backend: Backend,
        stream: asyncio.StreamReader,
        stream_name: str,
    ) -> None:
        # Never use readline(): its 64 KiB default limit can permanently stop draining on a verbose
        # request log. Fixed-size reads always drain the pipe; only our own log copy is truncated.
        pending = bytearray()

        def emit(raw: bytes) -> None:
            raw = raw.rstrip(b"\r")
            truncated = len(raw) > 16384
            text = raw[:16384].decode("utf-8", "replace") + (" ... [truncated]" if truncated else "")
            backend.recent_output.append(f"{stream_name}: {text}")
            LOG.info("[%s] %s", backend.model.name, text)
            if backend.url is None and backend.model.url is None:
                match = LISTENING.search(text)
                if match and not backend.url_future.done():
                    backend.url_future.set_result(match.group(1).rstrip("/"))

        try:
            while True:
                chunk = await stream.read(4096)
                if not chunk:
                    break
                pending.extend(chunk)
                while (newline := pending.find(b"\n")) >= 0:
                    emit(bytes(pending[:newline]))
                    del pending[:newline + 1]
            if pending:
                emit(bytes(pending))
        except asyncio.CancelledError:
            raise
        except Exception:
            # This is deliberately last-resort: a logging bug must not leave the child with a full pipe.
            LOG.exception("backend output reader failed for %s", backend.model.name)

    def _backend_model_command(self, model: ModelConfig) -> list[str]:
        cmd = list(model.command)
        # Keep gwenedeg serve's --max-body in lockstep with server.client_max_size unless explicitly set.
        if len(cmd) >= 2 and cmd[1] == "serve" and "--max-body" not in cmd:
            cmd.extend(["--max-body", str(self.config.client_max_size)])
        return cmd

    async def _start_backend(self, model: ModelConfig) -> Backend:
        if self._session is None:
            raise RuntimeError("supervisor.start() was not called")
        command = [
            sys.executable,
            "-m",
            "gwenedeg_meta._backend",
            "--lock",
            str(self._lock_path),
            "--parent-pid",
            str(os.getpid()),
            "--",
            *self._backend_model_command(model),
        ]
        env = os.environ.copy()
        if self.api_key is not None:
            # gwenedeg reads this without exposing the secret in its command line.
            env["GWENEDEG_API_KEY"] = self.api_key
        LOG.info("starting model %s", model.name)
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(
            *command,
            cwd=model.cwd,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        ))
        try:
            # Shield the actual spawn: if this request is cancelled after fork but before asyncio returns
            # the Process handle, retain ownership long enough to kill and reap that child explicitly.
            process = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            await self._protected_cleanup(self._reap_spawn(spawn))
            raise
        assert process.stdout and process.stderr
        loop = asyncio.get_running_loop()
        url_future: asyncio.Future[str] = loop.create_future()
        backend = Backend(model, process, asyncio.create_task(process.wait()), url_future)
        if model.url:
            backend.url = model.url
            if not url_future.done():
                url_future.set_result(model.url)
        backend.output_tasks = [
            asyncio.create_task(self._read_output(backend, process.stderr, "stderr")),
            asyncio.create_task(self._read_output(backend, process.stdout, "stdout")),
        ]
        try:
            await self._wait_ready(backend)
            LOG.info("model %s ready at %s (pid %d)", model.name, backend.url, process.pid)
            return backend
        except BaseException as exc:
            await self._protected_cleanup(self._kill_and_reap(backend))
            if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)):
                raise
            detail = "\n".join(backend.recent_output)
            raise ModelUnavailable(f"model {model.name!r} failed to start" + (f":\n{detail}" if detail else "")) from exc

    async def _wait_ready(self, backend: Backend) -> None:
        assert self._session
        timeout = backend.model.startup_timeout or self.config.startup_timeout
        deadline = asyncio.get_running_loop().time() + timeout
        if backend.url is None:
            waiters = {backend.url_future, backend.waiter}
            while backend.url is None:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError(f"backend did not report its listening address within {timeout}s")
                done, _ = await asyncio.wait(waiters, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
                if backend.waiter in done:
                    raise RuntimeError(f"backend exited with status {backend.process.returncode}")
                if backend.url_future in done:
                    backend.url = backend.url_future.result()
                    break
        while True:
            if backend.process.returncode is not None:
                raise RuntimeError(f"backend exited with status {backend.process.returncode}")
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError(f"backend did not become healthy within {timeout}s")
            try:
                headers = self._backend_headers()
                async with self._session.get(
                    backend.url + "/health",  # type: ignore[operator]
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=min(3.0, remaining)),
                ) as response:
                    if response.status == 200:
                        return
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(min(0.1, max(0.0, deadline - asyncio.get_running_loop().time())))

    def _backend_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key is not None else {}

    async def _wait_leases(self, backend: Backend) -> bool:
        """Wait for proxy response leases; false means the configured bound expired."""
        if not backend.active:
            return True
        if self.config.drain_timeout == 0:
            await backend.idle.wait()
            return True
        try:
            await asyncio.wait_for(backend.idle.wait(), timeout=self.config.drain_timeout)
            return True
        except asyncio.TimeoutError:
            LOG.warning("model %s response drain timed out; terminating it", backend.model.name)
            return False

    async def _stop_backend(self, backend: Backend, *, force: bool = False) -> None:
        backend.stopping = True
        if self._backend is backend:
            self._backend = None
        try:
            if backend.process.returncode is None:
                graceful = False
                if not force:
                    try:
                        assert self._session and backend.url
                        async with self._session.post(
                            backend.url + "/shutdown",
                            json={"accept_new": False},
                            headers=self._backend_headers(),
                            timeout=aiohttp.ClientTimeout(total=5),
                        ) as response:
                            graceful = response.status == 202
                            if not graceful:
                                LOG.warning("model %s shutdown returned HTTP %d", backend.model.name, response.status)
                    except (aiohttp.ClientError, asyncio.TimeoutError, AssertionError) as exc:
                        LOG.warning("model %s graceful shutdown failed: %s", backend.model.name, exc)
                if graceful:
                    try:
                        if self.config.drain_timeout > 0:
                            await asyncio.wait_for(
                                asyncio.shield(backend.waiter), timeout=self.config.drain_timeout
                            )
                        else:
                            # The shared process.wait() task must survive cancellation of this switch.
                            await asyncio.shield(backend.waiter)
                    except asyncio.TimeoutError:
                        LOG.warning("model %s drain timed out; sending SIGTERM", backend.model.name)
                        self._signal_group(backend, signal.SIGTERM)
                else:
                    self._signal_group(backend, signal.SIGTERM)
                if backend.process.returncode is None:
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(backend.waiter), timeout=self.config.terminate_timeout
                        )
                    except asyncio.TimeoutError:
                        self._signal_group(backend, signal.SIGKILL)
            await asyncio.shield(backend.waiter)
            await self._finish_output(backend)
            LOG.info("model %s stopped (status %d)", backend.model.name, backend.process.returncode)
        except BaseException:
            await self._protected_cleanup(self._kill_and_reap(backend))
            raise

    @staticmethod
    def _signal_group(backend: Backend, sig: signal.Signals) -> None:
        if backend.process.returncode is not None:
            return
        try:
            os.killpg(backend.process.pid, sig)
        except ProcessLookupError:
            pass

    async def _finish_output(self, backend: Backend) -> None:
        caller_cancelled = False
        for task in backend.output_tasks:
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=1)
            except asyncio.TimeoutError:
                task.cancel()
            except asyncio.CancelledError:
                # A cancelled output task is already done. A cancelled caller still needs protected
                # process/output cleanup, followed by propagation so it cannot launch the next model.
                if not task.cancelled():
                    caller_cancelled = True
                    task.cancel()
            except Exception:
                pass
        if backend.output_tasks:
            try:
                await asyncio.shield(asyncio.gather(*backend.output_tasks, return_exceptions=True))
            except asyncio.CancelledError:
                caller_cancelled = True
                for task in backend.output_tasks:
                    task.cancel()
                await asyncio.gather(*backend.output_tasks, return_exceptions=True)
        if caller_cancelled:
            raise asyncio.CancelledError

    async def _protected_cleanup(self, awaitable) -> None:
        """Finish process ownership cleanup despite repeated cancellation of the caller."""
        task = asyncio.create_task(awaitable)
        while True:
            try:
                await asyncio.shield(task)
                return
            except asyncio.CancelledError:
                if task.done():
                    return
                # The caller was cancelled again; the shielded cleanup task remains alive and owned.
                continue
            except Exception:
                LOG.exception("backend cleanup failed")
                return

    @staticmethod
    async def _reap_spawn(spawn: asyncio.Task[asyncio.subprocess.Process]) -> None:
        process = await spawn
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()
        if process.stdout and process.stderr:
            await asyncio.gather(process.stdout.read(), process.stderr.read())

    async def _kill_and_reap(self, backend: Backend) -> None:
        if backend.process.returncode is None:
            self._signal_group(backend, signal.SIGKILL)
        await asyncio.shield(backend.waiter)
        await self._finish_output(backend)
        if self._backend is backend:
            self._backend = None

    async def close(self) -> None:
        self._accepting = False
        async with self._lock:
            backend = self._backend
            if backend:
                drained = await self._wait_leases(backend)
                await self._stop_backend(backend, force=not drained)
        if self._session:
            await self._session.close()
            self._session = None

    def backend_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            raise RuntimeError("supervisor is not running")
        return self._session
