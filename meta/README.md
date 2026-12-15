# gwenedeg-meta

`gwenedeg-meta` is an OpenAI-compatible HTTP supervisor that keeps **at most one inference backend
loaded**. A request's `model` selects the backend. Switching drains the old process, waits for it to be
reaped, launches the replacement, waits for health, and only then forwards the request.

The inference servers remain the normal C `gwenedeg serve` processes. The supervisor is Python 3.11+
with `aiohttp`; it is a control plane, not a prototype inference implementation.

## Guarantees and switching protocol

- A single switch lock serializes backend admission, startup, and shutdown. Requests for the loaded model
  share it; requests arriving during a switch wait (up to `max_waiting`) and recheck the model afterwards.
- Every proxied request holds a lease until its response, **including the final streamed byte and client
  disconnect handling**, is finished. The old backend cannot be stopped underneath a response.
- Once a switch starts, no new lease can be attached to the old backend. After its leases finish, the
  supervisor sends `POST /shutdown` with `{"accept_new": false}`.
- The supervisor waits for actual process termination, not just the shutdown HTTP response. It starts the
  replacement only afterwards. Drain timeout escalation is SIGTERM, then SIGKILL after
  `terminate_timeout`.
- A tiny wrapper acquires an exclusive `flock` **before execing the backend**. The lock fd survives exec and
  is held by the inference process itself. Thus a crashed supervisor, an accidentally started second
  supervisor, or an unreaped old child cannot cause two managed backends to load simultaneously.
- On Linux the wrapper also sets `PR_SET_PDEATHSIG`. Backends must not daemonize; they stay direct children
  in their own process groups. Process-group termination also handles children they may create.
- Backend startup is bounded by `startup_timeout` and requires a healthy `GET /health`. Failure kills and
  reaps the partial backend, leaves no model selected, and returns 503. A later request can retry.

The lock protects all backends using the same `state_dir`. Use one state dir per machine (or per intended
memory domain). As with any process-based guarantee, an operator manually starting an unmanaged inference
server must use the same discipline; bind managed backends to loopback so clients cannot bypass switching.

## Backend `POST /shutdown`

The C server now provides an authenticated (when `--api-key` is used) endpoint:

```sh
curl -i http://127.0.0.1:8080/shutdown -X POST -d '{}'
curl -i http://127.0.0.1:8080/shutdown -X POST \
  -H 'Content-Type: application/json' -d '{"accept_new":false}'
```

The default is `accept_new: true`: requests continue to be admitted until queued, running, parsing, and
response-writing chat handlers are all finished. At that idle point, admission closes **atomically** and the
process exits. With `false`, new chat requests immediately receive 503 while active requests drain.
Repeating the call is idempotent; a later `false` tightens admission but a later `true` cannot reopen it.
The response is 202, not an indication that the process has already exited. `/health` reports
`"status":"shutting down"`, HTTP 503, and `accept_new` during a drain.

SIGINT/SIGTERM retain their previous, less graceful semantics: reject queued work and allow running work a
bounded grace period.

## Install and run

From the repository root:

```sh
python3 -m venv meta/.venv
meta/.venv/bin/pip install -e ./meta
cp meta/example.toml meta/local.toml       # edit model paths and settings
meta/.venv/bin/gwenedeg-meta --config meta/local.toml
```

Or, without installing the command:

```sh
PYTHONPATH=meta meta/.venv/bin/python -m gwenedeg_meta --config meta/example.toml
```

The public meta endpoint defaults to `http://127.0.0.1:8420`. Chat requests use the normal API:

```sh
curl http://127.0.0.1:8420/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-1.7b","messages":[{"role":"user","content":"Hello"}]}'
```

`GET /` serves the built-in Gwenedeg web dashboard & chat playground with a live model switcher across all configured
models. `GET /status` (also `/v1/status`, authenticated when `GWENEDEG_META_API_KEY` is set) returns supervisor state,
all configured models, and the active backend's live `/status` telemetry without triggering a model load.
`POST /v1/messages` and `POST /v1/messages/count_tokens` forward the Anthropic Messages API (supporting both `x-api-key`
and `Authorization: Bearer` auth, falling back to the active/default model for Claude Code helper model names).
`GET /v1/models` lists configured models without loading one. `GET /health` reports the selected model,
backend state, active leases, switch target, and waiting request count; it also does not load a model.
If `default_model` is absent, every chat request must include `model`.

Use `--port 0` in each backend command. The supervisor reads gwenedeg's `listening on http://...` line and
then polls health; this avoids a reserve-and-close port race. Commands are argument arrays, not shell
strings. `working_directory` and per-model `cwd` paths are resolved relative to the TOML file.

Set `GWENEDEG_META_API_KEY` to require the same bearer token at the meta server and managed gwenedeg
backends. `/health` remains unauthenticated, matching the backend. The variable is passed to children as
`GWENEDEG_API_KEY`, so the secret does not appear in backend command lines. A set-but-empty variable is a
startup error.

## Shutdown and timeouts

SIGINT/SIGTERM to the meta server stop new admissions, drain active proxied responses, stop the current
backend, and then close the HTTP listener. `drain_timeout = 0` deliberately waits forever; configure the
backend's own request timeout appropriately. A positive meta `drain_timeout` bounds the response-lease wait
and the subsequent backend drain separately; expiry of either phase triggers SIGTERM, with SIGKILL after
`terminate_timeout` if needed.

A client disconnect during streaming closes the upstream response so gwenedeg cancels generation. Backend
request failures are not automatically retried: the request may already have reached the engine, and an
automatic retry could duplicate work.

## Tests

The Python suite launches actual isolated HTTP child processes, including concurrent competing switches,
stream draining, startup failure/retry, clean close, and direct verification of the inherited OS lock:

```sh
make -j4
PYTHONPATH=meta meta/.venv/bin/python -m unittest discover -s meta/tests -v
```

The C endpoint is covered by the `shutdown/http_*` checks in `tests/server_test.py` (a model is required,
as for the existing server suite).
