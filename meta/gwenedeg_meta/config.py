"""TOML configuration and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import tomllib
from typing import Any


class ConfigError(ValueError):
    """The configuration is unsafe or cannot be used."""


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str
    command: tuple[str, ...]
    cwd: Path
    url: str | None = None
    startup_timeout: float | None = None
    context_length: int | None = None


@dataclass(frozen=True, slots=True)
class Config:
    host: str
    port: int
    state_dir: Path
    models: dict[str, ModelConfig]
    default_model: str | None = None
    startup_timeout: float = 1800.0
    drain_timeout: float = 0.0
    terminate_timeout: float = 15.0
    max_waiting: int = 64
    client_max_size: int = 32 * 1024 * 1024


def _number(value: Any, name: str, *, minimum: float = 0.0, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{name} must be finite")
    if result < minimum or (not allow_zero and result == 0):
        comparator = ">" if not allow_zero else ">="
        raise ConfigError(f"{name} must be {comparator} {minimum}")
    return result


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{name} must be an integer >= {minimum}")
    return value


def _infer_context_length(command: list[str]) -> int | None:
    """Infer context_length from gwenedeg serve's --ctx / -c flags when not explicitly configured."""
    value: str | None = None
    i = 0
    while i < len(command):
        arg = command[i]
        if arg in ("--ctx", "-c") and i + 1 < len(command):
            value = command[i + 1]
            i += 2
            continue
        if arg.startswith("--ctx="):
            value = arg[6:]
        elif arg.startswith("-c="):
            value = arg[3:]
        i += 1
    if value is not None:
        try:
            parsed = int(value)
            if parsed >= 1:
                return parsed
        except ValueError:
            pass
    return None


def _path(value: Any, name: str, base: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{name} must be a non-empty path")
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_config(filename: str | Path) -> Config:
    path = Path(filename).expanduser().resolve()
    base = path.parent
    try:
        with path.open("rb") as stream:
            raw = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc

    server = raw.get("server", {})
    if not isinstance(server, dict):
        raise ConfigError("server must be a table")
    host = server.get("host", "127.0.0.1")
    if not isinstance(host, str) or not host:
        raise ConfigError("server.host must be a non-empty string")
    port = _integer(server.get("port", 8420), "server.port")
    if port > 65535:
        raise ConfigError("server.port must be <= 65535")
    state_dir = _path(server.get("state_dir", ".gwenedeg-meta"), "server.state_dir", base)
    cwd = _path(server.get("working_directory", "."), "server.working_directory", base)
    if not cwd.is_dir():
        raise ConfigError(f"server.working_directory is not a directory: {cwd}")

    startup_timeout = _number(server.get("startup_timeout", 1800), "server.startup_timeout", allow_zero=False)
    drain_timeout = _number(server.get("drain_timeout", 0), "server.drain_timeout")
    terminate_timeout = _number(server.get("terminate_timeout", 15), "server.terminate_timeout", allow_zero=False)
    max_waiting = _integer(server.get("max_waiting", 64), "server.max_waiting")
    client_max_size = _integer(server.get("client_max_size", 32 * 1024 * 1024), "server.client_max_size", minimum=1024)

    raw_models = raw.get("models")
    if not isinstance(raw_models, dict) or not raw_models:
        raise ConfigError("at least one [models.NAME] table is required")
    models: dict[str, ModelConfig] = {}
    for name, spec in raw_models.items():
        if not name or "/" in name or "\x00" in name:
            raise ConfigError(f"invalid model name {name!r}")
        if not isinstance(spec, dict):
            raise ConfigError(f"models.{name} must be a table")
        command = spec.get("command")
        if (
            not isinstance(command, list)
            or not command
            or any(not isinstance(part, str) or not part or "\x00" in part for part in command)
        ):
            raise ConfigError(f"models.{name}.command must be a non-empty array of non-empty strings")
        model_cwd = _path(spec["cwd"], f"models.{name}.cwd", base) if "cwd" in spec else cwd
        if not model_cwd.is_dir():
            raise ConfigError(f"models.{name}.cwd is not a directory: {model_cwd}")
        url = spec.get("url")
        if url is not None and (not isinstance(url, str) or not url.startswith(("http://", "https://"))):
            raise ConfigError(f"models.{name}.url must be an http(s) URL")
        model_timeout = spec.get("startup_timeout")
        if model_timeout is not None:
            model_timeout = _number(model_timeout, f"models.{name}.startup_timeout", allow_zero=False)
        context_length = spec.get("context_length")
        if context_length is not None:
            context_length = _integer(context_length, f"models.{name}.context_length", minimum=1)
        else:
            context_length = _infer_context_length(command)
        models[name] = ModelConfig(
            name=name,
            command=tuple(command),
            cwd=model_cwd,
            url=url.rstrip("/") if url else None,
            startup_timeout=model_timeout,
            context_length=context_length,
        )

    default_model = server.get("default_model")
    if default_model is not None and not isinstance(default_model, str):
        raise ConfigError("server.default_model must be a string")
    if default_model is not None and default_model not in models:
        raise ConfigError("server.default_model must name a configured model")

    return Config(
        host=host,
        port=port,
        state_dir=state_dir,
        models=models,
        default_model=default_model,
        startup_timeout=startup_timeout,
        drain_timeout=drain_timeout,
        terminate_timeout=terminate_timeout,
        max_waiting=max_waiting,
        client_max_size=client_max_size,
    )
