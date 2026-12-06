"""Command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys
from dataclasses import replace

from aiohttp import web

from .config import ConfigError, load_config
from .server import create_app
from .supervisor import ModelSupervisor


async def run(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"gwenedeg-meta: {exc}", file=sys.stderr)
        return 2
    overrides = {}
    if args.host is not None:
        overrides["host"] = args.host
    if args.port is not None:
        overrides["port"] = args.port
    if overrides:
        config = replace(config, **overrides)
    api_key = os.environ.get("GWENEDEG_META_API_KEY")
    if api_key == "":
        print("gwenedeg-meta: GWENEDEG_META_API_KEY is set but empty", file=sys.stderr)
        return 2

    supervisor = ModelSupervisor(config, api_key=api_key)
    runner = web.AppRunner(create_app(supervisor, api_key=api_key), access_log=None, handler_cancellation=True)
    stop = asyncio.Event()

    def request_stop() -> None:
        stop.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, request_stop)
    await supervisor.start()
    try:
        await runner.setup()
        site = web.TCPSite(runner, config.host, config.port)
        await site.start()
        logging.getLogger("gwenedeg_meta").info("listening on %s", ", ".join(map(str, runner.addresses)))
        await stop.wait()
        # Stop admission first, then drain pinned responses and the backend before closing HTTP sockets.
        await supervisor.close()
    finally:
        if supervisor.accepting:
            await supervisor.close()
        await runner.cleanup()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one gwenedeg model at a time with live switching")
    parser.add_argument("--config", required=True, help="TOML configuration file")
    parser.add_argument("--host", help="override server.host")
    parser.add_argument("--port", type=int, help="override server.port")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        raise SystemExit(asyncio.run(run(args)))
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
