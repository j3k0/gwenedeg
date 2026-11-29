#!/usr/bin/env python3
"""The rendered chat goldens through the REAL model file's tokenizer and template, and through the serve
request path (`gwenedeg MODEL -m render -i '[{"request": BODY}]'`): the ids must equal
tests/golden/inkling/chat_golden.json's. TOKENIZER-ONLY work: the model is loaded with the header and the
tokenizer (a few MiB of the mmap); no forward pass runs, no weights are read -- safe beside a running server.

usage: python3 -I tests/ink_golden_render.py MODEL.gguf [--gwenedeg ./gwenedeg] [--all]
Default: 8 representative cases (plain, system, multi-turn thinking, tool call + result, tool args with
unicode, effort none / 0.123 / xhigh). --all: every case of the file.
"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
GOLDEN = os.path.join(HERE, "golden", "inkling", "chat_golden.json")
KEYS = ("messages", "tools", "reasoning_effort")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--gwenedeg", default=os.path.join(REPO, "gwenedeg"))
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    cases = json.load(open(GOLDEN))
    names = {"plain_user", "system_user", "multi_turn_thinking", "tools_call_result", "tool_args_nested_unicode",
             "effort_none", "effort_0.123", "effort_xhigh"}
    if not a.all:
        cases = [c for c in cases if c["name"] in names]
    bad = 0
    for c in cases:
        body = {k: v for k, v in c["kwargs"].items() if k in KEYS and v is not None}
        r = subprocess.run([a.gwenedeg, a.model, "-m", "render", "-i", json.dumps([{"request": body}])],
                           capture_output=True, text=True,
                           env=dict(os.environ, OMP_NUM_THREADS="1"))
        if not body.get("messages"):  # (the OpenAI layer requires messages: the renderer's own text, which
            print(f"SKIP {c['name']} (no messages: the renderer-level case of make ink-chat-test)")  # is the same
            continue
        got = [int(x) for x in r.stdout.split()] if r.returncode == 0 else None
        ok = got == c["ids"]
        if not ok:
            bad += 1
            print(f"FAIL {c['name']}: rc {r.returncode} {r.stderr.strip()[-200:]}")
            if got:
                for i, (x, y) in enumerate(zip(got, c["ids"])):
                    if x != y:
                        print(f"       first difference at {i}: {x} vs {y}")
                        break
                print(f"       lengths {len(got)} vs {len(c['ids'])}")
        else:
            print(f"PASS {c['name']} ({len(got)} ids)")
    print(f"ink_golden_render: {len(cases) - bad} passed, {bad} failed")
    return 1 if bad else 0


sys.exit(main())
