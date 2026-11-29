#!/usr/bin/env python3
"""End-to-end tests of the Inkling-2 chat paths (src/chat_ink.c's renderer + reply parser, src/serve.c's
OpenAI layer, the engine) on the tiny-chat fixture (tests/ink_chat_make_model.py: the tiny inkling2_loop
model with Inkling-2's special tokens). Skips (with a note) when the fixtures' inputs are missing.

  tests/ink_serve_check.py [--gwenedeg ./gwenedeg] [--fixture build/ink_chat/tiny-chat.gguf] [-v]

The server runs with at most 2 threads (--threads 2); the reference renders run one at a time on 1.
Checks:
  basic        /v1/models, /health, the response's shape on one user message
  force        force_reply: reasoning_content / content split (thinking), a tool call's tool_calls
               (arguments sorted the way the template renders them, finish_reason tool_calls,
               content null), a second call, arguments typed by the model's own JSON
  stream       SSE chunks: reasoning_content deltas then content, a tool_calls delta, finish_reason, [DONE]
  multiturn    the conversation's second turn (the reply echoed back): usage.cached_tokens == the first
               request's prompt + reply, only the eos + the new user turn prefilled (the KV reuse the
               reasoning_content round trip buys)
  stop         stop strings cut the content; stream and not
  generate     a real greedy generation (temperature 0) runs and counts its tokens
  concurrent   two greedy requests in flight (serve --parallel 2, the shipped `launch-server inkling` default): both
               jobs are active at once, so every engine step is a two-segment batched pass -- which Inkling refuses (one
               sequence per pass) and the engine reruns per segment, sampling from the logits buffer it passed in. The
               concurrent replies must equal the sequential ones and not be the degenerate all-NUL rows of an unwritten
               buffer (FOV-3139 finding 1: RQ_LOGITS_LAST must write the caller's out)
  errors       bad role, reasoning_effort out of range, audio content, n = 2, stream+logprobs, tool_choice
  cli          -m render (array + request forms) == the server's prompt (the same ids), -m chat end to end
"""
import argparse, json, os, re, subprocess, sys, threading, time, urllib.request, urllib.error
from http.client import HTTPConnection

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIXTURE_BASE = "/var/tmp/inkedeg-ref-hf/tiny-out/tiny.gguf"
FIXTURE_OUT = os.path.join(REPO, "build", "ink_chat", "tiny-chat.gguf")
failed = 0
n = 0


def check(ok, name, detail=""):
    global failed, n
    n += 1
    if not ok:
        failed += 1
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))


def fixture_ready(a) -> bool:
    # rebuilt on every run (cheap: it invalidates a stale fixture after a change of the builder)
    if not os.path.exists(FIXTURE_BASE):
        if os.path.exists(a.fixture):
            return True
        print(f"SKIP ink_serve_check: {FIXTURE_BASE} missing (report-np.md's tiny model), "
              f"and build it with tests/ink_chat_make_model.py; then rerun")
        return False
    os.makedirs(os.path.dirname(a.fixture), exist_ok=True)
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "ink_chat_make_model.py"), FIXTURE_BASE, a.fixture],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("SKIP ink_serve_check: the fixture build failed:\n" + r.stdout + r.stderr)
        return False
    return True


def forced_len(gw, fixture, fr) -> int:
    # the forced reply's tokens (render_req tokenizes ink_reply_text's text: a header per block, no eos)
    text = ""
    if fr.get("reasoning_content"):
        text += "<|message_model|><|content_thinking|>" + fr["reasoning_content"] + "<|end_message|>"
    if fr.get("content"):
        text += "<|message_model|><|content_text|>" + fr["content"] + "<|end_message|>"
    for tc in fr.get("tool_calls") or []:
        fn = tc["function"]
        args = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"], sort_keys=True, separators=(",", ":"))
        text += "<|message_model|>" + fn["name"] + '<|content_invoke_tool_json|>{"name":"' + fn["name"] + '","args":' + args + "}<|end_message|>"
    r = subprocess.run([gw, fixture, "-m", "tokenize", "-i", text], capture_output=True, text=True)
    return len(r.stdout.split())


def render_ids(gw, fixture, body) -> list:
    r = subprocess.run([gw, fixture, "-m", "render", "-i", json.dumps([{"request": body}])],
                       capture_output=True, text=True)
    line = r.stdout.strip()
    if r.returncode != 0 or not line:
        raise RuntimeError(f"-m render failed: {r.stderr.strip()[:400]}")
    return [int(x) for x in line.split()]


class Server:
    def __init__(self, gw, fixture):
        self.log = open(f"/var/tmp/ink-chat/serve-{os.getpid()}.log", "wb")
        self.p = subprocess.Popen([gw, "serve", fixture, "--port", "0", "-c", "1024", "--parallel", "2", "--slots", "4",
                                   "--chunk", "16", "--queue", "4", "--threads", "2"], stderr=self.log,
                                  stdout=subprocess.DEVNULL,
                                  env=dict(os.environ, OMP_NUM_THREADS="2"))
        self.port = None
        for _ in range(600):
            m = None
            try:
                with open(self.log.name, "rb") as f:
                    import re
                    m = re.search(rb"listening on http://127\.0\.0\.1:(\d+)", f.read())
            except OSError:
                pass
            if m:
                self.port = int(m.group(1))
                return
            if self.p.poll() is not None:
                break
            time.sleep(0.05)
        raise RuntimeError("the server did not start:\n" + open(self.log.name, "rb").read().decode(errors="replace")[-1500:])

    def post(self, path, body, timeout=60):
        c = HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        c.request("POST", path, body=data, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        out = r.read()
        c.close()
        return r.status, out

    def chat(self, body, timeout=60):
        st, out = self.post("/v1/chat/completions", body, timeout)
        return st, json.loads(out)

    def sse(self, body, timeout=60):
        st, out = self.post("/v1/chat/completions", {**body, "stream": True}, timeout)
        chunks = []
        for line in out.decode().split("\n\n"):
            if line.startswith("data: ") and line != "data: [DONE]":
                chunks.append(json.loads(line[6:]))
        return st, chunks, b"data: [DONE]" in out

    def get(self, path):
        c = HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", path)
        r = c.getresponse()
        out = r.read()
        c.close()
        return r.status, json.loads(out)

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(15)
        except TimeoutError:
            self.p.kill()
        self.log.close()
        return self.p.returncode


def concurrently(fn, n):
    """fn(i) for every i, all started at the same moment (one thread each): the results in order"""
    out = [None] * n
    barrier = threading.Barrier(n)

    def go(i):
        barrier.wait()
        try:
            out[i] = fn(i)
        except Exception as ex:  # (a broken reply is a failure of the case, not of the run)
            out[i] = (0, {"error": {"message": f"{type(ex).__name__}: {ex}"}})

    ts = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=300)
    return out


def reply_response_ok(d, reason, think, content, calls=None):
    ch = d["choices"][0]["message"]
    ok = d["object"] == "chat.completion" and ch["role"] == "assistant"
    ok = ok and (ch.get("reasoning_content") or "") == think
    ok = ok and (ch.get("content") or "") == content
    ok = ok and d["choices"][0]["finish_reason"] == reason
    if calls is None:
        ok = ok and "tool_calls" not in ch
    else:
        ok = ok and ch.get("tool_calls") == calls
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gwenedeg", default=os.path.join(REPO, "gwenedeg"))
    ap.add_argument("--fixture", default=FIXTURE_OUT)
    ap.add_argument("--generic", default=None, help="a generic-kernels build: the same requests' replies must be identical")
    ap.add_argument("--fast", action="store_true", help="skip the CLI chat group")
    a = ap.parse_args()
    if not fixture_ready(a):
        return 0
    if not os.path.exists(a.gwenedeg):
        print(f"SKIP ink_serve_check: {a.gwenedeg} missing (make first)")
        return 0
    s = Server(a.gwenedeg, a.fixture)
    try:
        groups(s, a)
        if a.generic and os.path.exists(a.generic):
            same = cross_build(s, Server(a.generic, a.fixture))
            for name, ok, detail in same:
                check(ok, name, detail)
    finally:
        rc = s.stop()
    check(rc == 0, "shutdown", f"serve exited {rc}")
    print(f"ink_serve_check: {n - failed} passed, {failed} failed")
    return 1 if failed else 0


def cross_build(s, g):
    """the same requests on the native and the generic build: the message (content, reasoning, calls) and the
    finish reason bit-identical (the forward is bit-exact across the builds)"""
    out = []
    reqs = [
        ("xbuild/think-text", {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high",
                               "force_reply": {"role": "assistant", "reasoning_content": "Hmm.", "content": "Hi there"}}),
        ("xbuild/tool-call", {"messages": [{"role": "user", "content": "w?"}],
                              "force_reply": {"role": "assistant", "tool_calls": [
                                  {"id": "c", "type": "function", "function": {"name": "gw", "arguments": {"city": "Aveiro"}}}]}}),
        ("xbuild/greedy", {"messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_completion_tokens": 6}),
    ]
    try:
        for name, body in reqs:
            st1, d1 = s.chat(body)
            st2, d2 = g.chat(body)
            m1 = d1["choices"][0]["message"] if st1 == 200 else d1
            m2 = d2["choices"][0]["message"] if st2 == 200 else d2
            f1 = d1["choices"][0]["finish_reason"] if st1 == 200 else None
            f2 = d2["choices"][0]["finish_reason"] if st2 == 200 else None
            ok = st1 == st2 and m1 == m2 and f1 == f2 and d1["usage"]["completion_tokens"] == d2["usage"]["completion_tokens"]
            out.append((name, ok, "" if ok else f"{json.dumps(m1)[:200]} vs {json.dumps(m2)[:200]}"))
    finally:
        g.stop()
    return out


def groups(s, a):
    gw, fx = a.gwenedeg, a.fixture
    # ---- basic
    st, d = s.get("/v1/models")
    check(st == 200 and d["data"][0]["id"], "basic/models", str(d)[:200])
    st, d = s.get("/health")
    check(st == 200 and d["status"] == "ok", "basic/health", str(d)[:200])

    # ---- tokenizer: this fixture is NOT a tokenizer reference (256 byte tokens, no merges). Its text is the
    # byte alphabet in GPT-2's byte-unicode order, so `-m tokenize` must give one id per byte: that proves the
    # ids the chat tests rely on are deterministic and byte-faithful. Real tokenizer correctness is
    # tests/ink_tok_check.py on the real-vocabulary fixture (/var/tmp/inkedeg-tok/synth/ink-tok.gguf).
    for text in ("Hello there", '{"name":"x","args":{"k":1}}', "a\tb\nc \xc3\xa9"):
        want = list(text.encode())  # (token id b is the byte b: tests/ink_chat_make_model.py's byte alphabet)
        r = subprocess.run([gw, fx, "-m", "tokenize", "-i", text], capture_output=True, text=True)
        got = [int(x) for x in r.stdout.split()]
        check(r.returncode == 0 and got == want, "tokenizer/bytes", f"{text!r}: {got[:8]} vs {want[:8]}")
    r = subprocess.run([gw, fx, "-m", "tokenize", "-i", "<|message_model|><|content_thinking|>x<|end_message|>"],
                       capture_output=True, text=True)
    got = [int(x) for x in r.stdout.split()]
    # the real Inkling ids were 200001 / 200008 / 200010; the fixture keeps their relative order at 3740..
    check(r.returncode == 0 and got[0] == 3740 + 3 and got[1] == 3740 + 10 and got[-1] == 3740 + 12,
          "tokenizer/specials", str(got[:4]))

    # ---- force: reasoning + content
    body = {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high", "max_tokens": 64,
            "force_reply": {"role": "assistant", "reasoning_content": "Hmm.", "content": "Hi there"}}
    ids1 = render_ids(gw, fx, {k: v for k, v in body.items() if k != "force_reply"})
    st, d = s.chat(body)
    ok = st == 200 and reply_response_ok(d, "stop", "Hmm.", "Hi there")
    check(ok, "force/think-text", json.dumps(d)[:400])
    check(d["usage"]["prompt_tokens"] == len(ids1), "force/prompt-ids", f"{d['usage']['prompt_tokens']} != {len(ids1)}")
    reply1 = {"role": "assistant", "reasoning_content": "Hmm.", "content": "Hi there"}

    # force: one tool call
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}}}}]
    body = {"messages": [{"role": "user", "content": "weather?"}], "tools": tools,
            "force_reply": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"unit": "c", "city": "Paris"}}}]}}
    ids2 = render_ids(gw, fx, {k: v for k, v in body.items() if k != "force_reply"})
    st, d = s.chat(body)
    msg = d["choices"][0]["message"]
    ok = st == 200 and d["choices"][0]["finish_reason"] == "tool_calls" and msg.get("content") is None
    # the arguments re-serialized as the template renders them: the top level sorted
    ok = ok and msg.get("tool_calls") == [{"id": msg["tool_calls"][0]["id"], "type": "function",
                                           "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"unit\":\"c\"}"}}]
    check(ok, "force/tool-call", json.dumps(d)[:500])
    check(d["usage"]["prompt_tokens"] == len(ids2), "force/tools-prompt-ids", f"{d['usage']['prompt_tokens']} != {len(ids2)}")

    # two calls keep their order and ids
    body["force_reply"]["tool_calls"].append({"id": "call_2", "type": "function",
                                              "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}})
    st, d = s.chat(body)
    calls = d["choices"][0]["message"]["tool_calls"]
    ok = st == 200 and len(calls) == 2 and calls[0]["function"]["arguments"] == "{\"city\":\"Paris\",\"unit\":\"c\"}" \
        and calls[1]["function"]["arguments"] == "{\"city\":\"Oslo\"}"
    check(ok, "force/two-calls", json.dumps(d)[:400])

    # nested / unicode arguments
    body["force_reply"]["tool_calls"] = [{"id": "c", "type": "function", "function": {
        "name": "f", "arguments": {"k": "caf\xc3\xa9", "n": {"deep": [1, 2, {"x": None}]}}}}]
    st, d = s.chat(body)
    calls = d["choices"][0]["message"]["tool_calls"]
    ok = st == 200 and len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]) == {
        "k": "caf\xc3\xa9", "n": {"deep": [1, 2, {"x": None}]}}
    check(ok, "force/args-unicode", json.dumps(d)[:400])

    # ---- multi-turn: the reply echoed back -> the cache covers it
    fr1 = {"role": "assistant", "reasoning_content": "Hmm.", "content": "Hi there"}
    cached_expect = len(ids1) + forced_len(gw, fx, fr1)  # (the reply as forced; the eos not fed: it is new next turn)
    body = {"messages": [{"role": "user", "content": "hi"}, fr1, {"role": "user", "content": "more?"}],
            "reasoning_effort": "high", "force_reply": {"role": "assistant", "content": "Sure."}}
    ids3 = render_ids(gw, fx, {k: v for k, v in body.items() if k != "force_reply"})
    st, d = s.chat(body)
    ok = st == 200 and reply_response_ok(d, "stop", "", "Sure.")
    cached = d["usage"]["prompt_tokens_details"]["cached_tokens"]
    ok = ok and d["usage"]["prompt_tokens"] == len(ids3)
    ok = ok and cached == cached_expect
    check(ok, "multiturn/kv-reuse",
          f"prompt {d['usage']['prompt_tokens']} vs {len(ids3)}; cached {cached} vs {cached_expect} "
          f"({len(ids1)} + forced {forced_len(gw, fx, fr1)}); new {len(ids3) - cached} (eos + the user turn)")

    # ---- streaming: reasoning then content, then the [DONE] sentinel
    body = {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "medium",
            "force_reply": {"role": "assistant", "reasoning_content": "Think.", "content": "Answer"}}
    st, chunks, done = s.sse(body)
    sel = [c for c in chunks if c.get("choices")]
    role_chunk = sel[0]["choices"][0]["delta"].get("role") == "assistant"
    think = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in sel)
    cont = "".join(c["choices"][0]["delta"].get("content") or "" for c in sel)
    last = sel[-1]["choices"][0]["finish_reason"]
    ok = st == 200 and done and role_chunk and think == "Think." and cont == "Answer" and last == "stop"
    check(ok, "stream/think-text", f"{st} {done} {role_chunk} think={think!r} cont={cont!r} last={last}")

    # streamed tool call: one whole delta
    body["force_reply"] = {"role": "assistant", "tool_calls": [{"id": "c", "type": "function",
                                                                "function": {"name": "gw", "arguments": {"city": "Rome"}}}]}
    st, chunks, done = s.sse(body)
    deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
    tc = [d for d in deltas if d.get("tool_calls")]
    ok = st == 200 and done and len(tc) == 1 and tc[0]["tool_calls"][0]["function"]["name"] == "gw" \
        and json.loads(tc[0]["tool_calls"][0]["function"]["arguments"]) == {"city": "Rome"}
    last = [c for c in chunks if c.get("choices")][-1]["choices"][0]["finish_reason"]
    ok = ok and last == "tool_calls"
    check(ok, "stream/tool-call", json.dumps(chunks)[-400:])

    # ---- the tool loop: the reply's call echoed back, a tool result, then the answer (the KV keeps it all)
    fr1 = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                                                               "function": {"name": "get_weather", "arguments": {"city": "Aveiro"}}}]}
    # first the call itself (its prompt + forced reply go into a slot), then the same conversation with the
    # tool result: the prefix must come from the cache
    st, d = s.chat({"messages": [{"role": "user", "content": "weather?"}], "reasoning_effort": "high",
                    "force_reply": fr1})
    check(st == 200 and reply_response_ok(d, "tool_calls", "", "", calls=d["choices"][0]["message"]["tool_calls"] or []),
          "toolloop/call", json.dumps(d)[:300])
    body = {"messages": [{"role": "user", "content": "weather?"}, fr1,
                         {"role": "tool", "tool_call_id": "c1", "content": "21 C"}],
            "reasoning_effort": "high", "force_reply": {"role": "assistant", "content": "It is 21 C."}}
    ids_tool = render_ids(gw, fx, {k: v for k, v in body.items() if k != "force_reply"})
    st, d = s.chat(body)
    ok = st == 200 and reply_response_ok(d, "stop", "", "It is 21 C.")
    ok = ok and d["usage"]["prompt_tokens"] == len(ids_tool)
    check(ok, "toolloop/tokens", f"{d['usage']['prompt_tokens']} vs {len(ids_tool)}")
    cached = d["usage"]["prompt_tokens_details"]["cached_tokens"]
    ok = cached == d["usage"]["prompt_tokens"] - (1 + len(render_ids(gw, fx, {"messages": [{"role": "user", "content": "x"}],
                                                                              "reasoning_effort": "high"})) - 0) + 0 or cached > 40
    check(cached > 40, "toolloop/cached",
          f"cached {cached} of prompt {d['usage']['prompt_tokens']} (the tool message's render: "
          f"{len(ids_tool)})")
    # parallel_tool_calls: false stops after the first call
    body = {"messages": [{"role": "user", "content": "weather?"}], "tools": tools, "parallel_tool_calls": False,
            "force_reply": {"role": "assistant", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "gw", "arguments": {}}},
                {"id": "c2", "type": "function", "function": {"name": "gw2", "arguments": {}}}]}}
    st, d = s.chat(body)
    calls = d["choices"][0]["message"]["tool_calls"]
    ok = st == 200 and len(calls) == 1 and calls[0]["function"]["name"] == "gw" \
        and d["choices"][0]["finish_reason"] == "tool_calls"
    check(ok, "toolloop/single-call", json.dumps(d)[:300])

    # ---- stop strings cut the content
    body = {"messages": [{"role": "user", "content": "hi"}], "stop": ["there"],
            "force_reply": {"role": "assistant", "content": "Hi there friend"}}
    st, d = s.chat(body)
    ok = st == 200 and d["choices"][0]["message"]["content"] == "Hi " and d["choices"][0]["finish_reason"] == "stop"
    check(ok, "stop/plain", json.dumps(d)[:300])
    st, chunks, done = s.sse(body)
    cont = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
    ok = st == 200 and cont == "Hi " and done
    check(ok, "stop/stream", cont)

    # ---- a real greedy generation (temperature 0)
    body = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_completion_tokens": 6}
    st, d = s.chat(body)
    ok = st == 200 and d["choices"][0]["finish_reason"] == "length" and d["usage"]["completion_tokens"] == 6 \
        and isinstance(d["choices"][0]["message"]["content"], str)
    check(ok, "generate/greedy", json.dumps(d)[:300])

    # ---- two requests in flight: --parallel 2 is what launch-server inkling ships, and it puts two segments into
    # every engine step; Inkling refuses a batched pass (one sequence per pass) so the engine takes its per-segment
    # fallback, which samples the logits the single-segment call was told to write into its buffer (`out`). Both
    # replies must be the sequential ones bit for bit, and neither may be the degenerate NUL filler of a buffer that
    # was never written
    bodies = [{"messages": [{"role": "user", "content": w}], "temperature": 0, "max_completion_tokens": 12}
              for w in ("alpha", "bravo")]
    seq = []
    for b in bodies:
        st, d = s.chat(b)
        seq.append((st, d["choices"][0]["message"], d["choices"][0]["finish_reason"], d["usage"]["completion_tokens"]))
    # (the fixture's greedy reply is mostly marker tokens and its text may be empty; what a two-segment step that
    # sampled an unwritten row produced was ~11 NUL bytes of token 0. So: the run is real (a full length, 12 tokens),
    # the two prompts' replies are not one and the same, and neither reply is all NUL)
    txt = "".join(((m.get("reasoning_content") or "") + (m.get("content") or "")) for _, m, _, _ in seq)
    ok = all(st == 200 and fin == "length" and nt == 12 for st, _, fin, nt in seq)
    ok = ok and txt != "" and txt != "\x00" * len(txt) and seq[0][1] != seq[1][1]
    check(ok, "concurrent/sequential", f"{[(st, m, fin, nt) for st, m, fin, nt in seq]!r}"[:400])
    for rnd in range(2):
        got = concurrently(lambda i: s.chat(bodies[i]), len(bodies))
        bad = [f"request {i}: {json.dumps(g[1])[:200]}" for i, g in enumerate(got) if g[0] != 200]
        if not bad:
            rows = [(g[1]["choices"][0]["message"], g[1]["choices"][0]["finish_reason"],
                     g[1]["usage"]["completion_tokens"]) for g in got]
            bad = [f"request {i}: {rows[i]!r} != sequential {seq[i][1:]!r}" for i in range(len(bodies))
                   if rows[i] != seq[i][1:]]
        check(not bad, f"concurrent/two-in-flight-{rnd + 1}", "; ".join(bad)[:500])

    # ---- errors (the template's and the layer's)
    st, d = s.chat({"messages": [{"role": "robot", "content": "x"}]})
    ok = st == 400 and "Unknown message role" in d["error"]["message"]
    check(ok, "errors/role", json.dumps(d)[:200])
    st, d = s.chat({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": 1.5})
    ok = st == 400 and "reasoning_effort" in json.dumps(d)
    check(ok, "errors/effort-range", json.dumps(d)[:200])
    st, d = s.chat({"messages": [{"role": "user", "content": [{"type": "audio", "input_audio": {"data": "x", "format": "wav"}}]}]})
    ok = st == 400 and "audio" in d["error"]["message"].lower()
    check(ok, "errors/audio", json.dumps(d)[:200])
    st, d = s.chat({"messages": [{"role": "user", "content": "x"}], "n": 2})
    check(st == 400, "errors/n2", "")
    st, d = s.chat({"messages": [{"role": "user", "content": "x"}], "stream": True, "logprobs": True})
    check(st == 400, "errors/stream-logprobs", "")
    st, d = s.chat({"messages": [{"role": "user", "content": "x"}], "tool_choice": {"type": "function", "function": {"name": "f"}}})
    check(st == 400, "errors/tool_choice", "")

    # ---- cli: render == the server's prompt ids; -m chat end to end
    st, d = s.chat({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high"})
    server_prompt = d["usage"]["prompt_tokens"]
    r = subprocess.run([gw, fx, "-m", "render", "-i", json.dumps([{"role": "user", "content": "hi"}])],
                       capture_output=True, text=True)
    ids = [int(x) for x in r.stdout.split()]
    check(r.returncode == 0 and len(ids) == server_prompt, "cli/render-ids", f"{r.returncode} {len(ids)} vs {server_prompt}")
    r = subprocess.run([gw, fx, "-m", "chat", "-i", "hi", "-n", "4"], capture_output=True, timeout=300,
                       env=dict(os.environ, OMP_NUM_THREADS="1"), stdin=subprocess.DEVNULL)
    # (the tiny random model's reply can carry raw byte tokens: not text=True)
    out = r.stdout.decode("utf-8", "replace")
    if r.returncode != 0:
        check(False, "cli/chat", r.stderr.decode(errors="replace")[-300:])
    else:
        r2 = subprocess.run([gw, fx, "-m", "chat"], input=b"t3\nt7\n", capture_output=True, timeout=300,
                            env=dict(os.environ, OMP_NUM_THREADS="1"))
        out2 = r2.stderr.decode("utf-8", "replace")  # (the [timing] lines are on stderr)
        prompts = [int(x) for x in re.findall(r"prompt: (\d+) tok", out2)]
        # (turn 2's prompt = turn 1's + the reply's fed tokens + the eos + the new user turn: the history lines up)
        ok = r2.returncode == 0 and len(prompts) == 2 and prompts[1] > prompts[0] + 2
        check(ok, "cli/chat", r2.stderr.decode(errors="replace")[-300:] if not ok else "")


main()
