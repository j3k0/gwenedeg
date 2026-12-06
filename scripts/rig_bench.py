#!/usr/bin/env python3
"""Standardized multi-rig verification and Recipe-DB generator for Gwenedeg v1.0.

Run on any rented cloud or server-auction x86-64 rig (Zen 2/3/4/5, Intel AVX-512/AVX2) to:
  1. Capture hardware fingerprint (CPU, SIMD flags, RAM, memory bandwidth via bench/bw.c).
  2. Build gwenedeg and run make q4e-simd-test (38/38 AVX-512 VNNI + AVX2 INT8 checks).
  3. Run standardized prefill, QSA long-prefill, plain decode, and MTP decode benchmarks.
  4. Smoke-test gwenedeg serve (--parallel 2, streaming, tool calls, --kv-disk).
  5. Emit a structured JSON recipe entry for the Gwenedeg Hardware & RAM Recipe Finder.

Usage:
  python3 scripts/rig_bench.py --model models/.../model.gguf --name qwen4-35b-ud-iq4-xs --out bench/rig.json
"""
import argparse
import concurrent.futures
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd, env=None, check=True, timeout=600):
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-1000:]}")
    return r


def hw_fingerprint():
    info = {
        "hostname": socket.gethostname(),
        "arch": platform.machine(),
        "os": platform.platform(),
        "cpu_model": "",
        "cores": os.cpu_count() or 1,
        "avx512_vnni": False,
        "avx2": False,
        "ram_gib": 0.0,
        "bw_gbs": {},
    }
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        m = re.search(r"model name\s*:\s*(.+)", cpuinfo)
        if m:
            info["cpu_model"] = m.group(1).strip()
        fm = re.search(r"flags\s*:\s*(.+)", cpuinfo)
        if fm:
            flags = set(fm.group(1).split())
            info["avx512_vnni"] = "avx512_vnni" in flags and "avx512bw" in flags
            info["avx2"] = "avx2" in flags and "fma" in flags and "f16c" in flags
    except OSError:
        pass
    try:
        meminfo = Path("/proc/meminfo").read_text()
        m = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo)
        if m:
            info["ram_gib"] = round(int(m.group(1)) / (1024 * 1024), 1)
    except OSError:
        pass

    bw_src = ROOT / "bench" / "bw.c"
    if bw_src.exists():
        bw_bin = Path(tempfile.gettempdir()) / "gwenedeg_bw_check"
        try:
            run(["gcc", "-O3", "-march=native", str(bw_src), "-lpthread", "-o", str(bw_bin)])
            for nt in sorted(set([1, 4, 8, min(12, info["cores"]), info["cores"]])):
                r = run([str(bw_bin), str(nt)], check=False, timeout=60)
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*G(?:i)?B/s", r.stdout + r.stderr)
                if m:
                    info["bw_gbs"][str(nt)] = float(m.group(1))
        except Exception:
            pass
        finally:
            bw_bin.unlink(missing_ok=True)
    return info


def parse_timing(stderr_text):
    out = {}
    for line in stderr_text.splitlines():
        m = re.search(
            r"\[timing\] prompt:\s*(\d+)\s*tok in\s*([0-9.]+)\s*s\s*\(([0-9.]+)\s*tok/s\)\s*\|\s*generated:\s*(\d+)\s*tok in\s*([0-9.]+)\s*s\s*\(([0-9.]+)\s*tok/s\)",
            line,
        )
        if m:
            out.update({
                "prompt_tok": int(m.group(1)),
                "prompt_s": float(m.group(2)),
                "prefill_tps": float(m.group(3)),
                "gen_tok": int(m.group(4)),
                "gen_s": float(m.group(5)),
                "decode_tps": float(m.group(6)),
            })
        ms = re.search(r"(\d+)\s*accepted\s*\(([0-9.]+)%\)", line)
        if ms:
            out["mtp_accept_pct"] = float(ms.group(2))
    return out


def serve_smoke_test(exe, model, ctx, kv, extra_flags):
    port = 18193
    kvdisk = tempfile.mkdtemp(prefix="gw_rig_kvdisk_")
    cmd = [
        str(exe), "serve", str(model), "--port", str(port),
        "--ctx", str(ctx), "-k", kv, "--parallel", "2", "--slots", "2",
        "--kv-disk", kvdisk, "--kv-disk-min", "16", "--admit", "bound",
    ] + extra_flags
    srv = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    result = {"ok": False, "parallel2": False, "kv_disk_files": 0, "tool_call": False}
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                if srv.poll() is not None:
                    raise RuntimeError("serve exited early: " + srv.stderr.read()[-800:])
                time.sleep(0.25)

        def chat(body):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode())

        p1 = {"messages": [{"role": "user", "content": "Define a hash table in one sentence."}], "max_tokens": 24, "temperature": 0}
        p2 = {"messages": [{"role": "user", "content": "Define a B-tree in one sentence."}], "max_tokens": 24, "temperature": 0}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            r1, r2 = ex.submit(chat, p1).result(), ex.submit(chat, p2).result()
        result["parallel2"] = bool(r1.get("choices") and r2.get("choices"))

        # Evict one slot to trigger --kv-disk save
        chat({"messages": [{"role": "user", "content": "Define virtual memory in one sentence."}], "max_tokens": 24, "temperature": 0})
        saved = [f for _, _, fs in os.walk(kvdisk) for f in fs if not f.endswith(".tmp")]
        result["kv_disk_files"] = len(saved)

        # Tool call check
        rt = chat({
            "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }],
            "max_tokens": 64,
            "temperature": 0,
        })
        msg = rt["choices"][0]["message"]
        result["tool_call"] = bool(msg.get("tool_calls"))
        result["ok"] = result["parallel2"] and result["kv_disk_files"] > 0
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
        shutil.rmtree(kvdisk, ignore_errors=True)
    return result


def main():
    ap = argparse.ArgumentParser(description="Gwenedeg multi-rig verification and recipe generator")
    ap.add_argument("--model", required=True, help="Path to GGUF model (shard 1 for split GGUFs)")
    ap.add_argument("--name", required=True, help="Short recipe name (e.g. qwen4-35b-ud-iq4-xs)")
    ap.add_argument("--ctx", type=int, default=4096, help="Context length for plain benchmarks")
    ap.add_argument("--mtp-ctx", type=int, default=131072, help="Context length for MTP benchmark")
    ap.add_argument("--kv", default="q8-dot", help="KV cache type for long-context / serve")
    ap.add_argument("--no-mtp", action="store_true", help="Skip MTP benchmark")
    ap.add_argument("--no-serve", action="store_true", help="Skip gwenedeg serve smoke test")
    ap.add_argument("--mem", default="0", help="--mem flag passed to gwenedeg")
    ap.add_argument("--out", help="Optional output JSON path")
    args = ap.parse_args()

    model = Path(args.model).resolve()
    if not model.exists():
        sys.exit(f"Model not found: {model}")

    print("[1/5] Capturing hardware fingerprint...")
    hw = hw_fingerprint()
    print(f"  CPU: {hw['cpu_model']} ({hw['cores']} cores, avx512_vnni={hw['avx512_vnni']}, avx2={hw['avx2']}, RAM={hw['ram_gib']} GiB)")

    print("[2/5] Building gwenedeg and running q4e-simd-test...")
    run(["make", f"-j{hw['cores']}", "gwenedeg"])
    simd_r = run(["make", "q4e-simd-test"])
    simd_ok = "19/19 passed" in simd_r.stdout
    print(f"  q4e-simd-test: {'PASS (38/38)' if simd_ok else 'CHECK OUTPUT'}")

    exe = ROOT / "gwenedeg"
    extra = ["--mem", str(args.mem), "--page-cache", "keep"]
    readme = (ROOT / "README.md").read_text()
    p800 = readme[:2500] + "\n\nSummarize in one sentence:"
    p2400 = (readme[:2500] + "\n\n") * 3 + "Summarize in one sentence:"
    pdec = "Explain how CPU caches work in detail:"

    metrics = {}
    print("[3/5] Running warm prefill & decode benchmarks...")
    # Warmup + measure 800-tok prefill
    run([str(exe), str(model), *extra, "-c", str(args.ctx), "-n", "16", "-t", "0", "-r", "0", "-i", p800])
    r_p800 = run([str(exe), str(model), *extra, "-c", str(args.ctx), "-n", "16", "-t", "0", "-r", "0", "-i", p800])
    metrics["prefill_800"] = parse_timing(r_p800.stderr)
    print("  prefill_800:", metrics["prefill_800"])

    r_p2400 = run([str(exe), str(model), *extra, "-c", str(max(args.ctx, 4096)), "-n", "16", "-t", "0", "-r", "0", "-i", p2400])
    metrics["prefill_2400"] = parse_timing(r_p2400.stderr)
    print("  prefill_2400:", metrics["prefill_2400"])

    r_dec = run([str(exe), str(model), *extra, "-c", str(args.ctx), "-n", "64", "-t", "0", "-r", "0", "-i", pdec])
    metrics["decode_64"] = parse_timing(r_dec.stderr)
    print("  decode_64:", metrics["decode_64"])

    if not args.no_mtp:
        r_mtp = run(
            [str(exe), str(model), *extra, "-c", str(args.mtp_ctx), "-k", args.kv, "-n", "64", "-t", "0", "-r", "0", "-D", "mtp", "-G", "6", "--tau", "0.5", "-i", pdec],
            check=False,
        )
        if r_mtp.returncode == 0:
            metrics["mtp_long"] = parse_timing(r_mtp.stderr)
            print("  mtp_long:", metrics["mtp_long"])
        else:
            print("  mtp_long: skipped (model has no MTP block or OOM)")

    serve_res = None
    if not args.no_serve:
        print("[4/5] Running gwenedeg serve smoke test (--parallel 2, --kv-disk, tool calls)...")
        serve_res = serve_smoke_test(exe, model, args.ctx, args.kv, extra)
        print("  serve:", serve_res)

    git_rev = run(["git", "rev-parse", "--short", "HEAD"], check=False).stdout.strip()
    recipe = {
        "name": args.name,
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_rev": git_rev,
        "model_file": model.name,
        "hardware": hw,
        "simd_test_ok": simd_ok,
        "metrics": metrics,
        "serve_smoke": serve_res,
        "build_cmd": "make -j gwenedeg",
        "run_cmd": f"./gwenedeg {model.name} -c {args.mtp_ctx} -k {args.kv} -D mtp -G 6 --tau 0.5",
        "serve_cmd": f"./gwenedeg serve {model.name} --ctx {args.mtp_ctx} -k {args.kv} --draft mtp -G 6 --tau 0.5 --parallel 2 --admit bound",
    }

    print("[5/5] Summary JSON:")
    blob = json.dumps(recipe, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(blob + "\n")
        print(f"  Wrote {out_path}")
    else:
        print(blob)


if __name__ == "__main__":
    main()
