#!/usr/bin/env python3
"""One rig's verification and benchmark sweep (the multi-CPU recipe runs): hardware, build, tests, gwenedeg, the
server, llama.cpp and ik_llama.cpp on the same box, and the recipe entries.

Run as root on a dedicated machine, from a clone of this repository (root: drop_caches for the cold runs, dmidecode):

  python3 scripts/rig_bench.py --out bench/rigs/NAME                 # every step
  python3 scripts/rig_bench.py --out DIR --steps hw,build,gwenedeg --models qwen3-0.6b-q8   # a part (dry runs)

Steps (in this order; a step whose DIR/<step>.json exists is skipped unless --force, so a rerun resumes):
  hw        lscpu, the SIMD flags, the DIMMs (dmidecode), RAM, the disks; read bandwidth (bench/bw.c) at 1 / 4 / 8 / cores /
            all threads; disk sequential 1 MiB and random 4 KiB reads (fio, direct I/O, a scratch file next to models/)
  models    scripts/download_models.py rig (~96 GB of pinned, checksummed files)
  build     make clean, make gwenedeg gwenedeg-generic (the warnings counted), make q4e-simd-test (every N/N line)
  smoke     gwenedeg serve on Qwen4 IQ4_XS, thinking off, whole greedy outputs compared: API key (401 without it), two
            requests in the same passes (the overlap checked: -v's "2 running", the decode intervals) == each alone, SSE,
            a tool call, prefix reuse == the first answer, --kv-disk eviction and restore == the uninterrupted answer.
            A failure is a finding: recorded, the sweep goes on
  test      make test (models/Qwen3-0.6B-q8.bin: exported by the models step; missing = an error, never a skip), then
            tests/run_tests.sh --models on the 3.5-4b-q8 and 3.8-27b-q4km tags
  gwenedeg  the CLI on every model: a ~512-token prompt + 128 tokens (the line next to llama-bench's pp512 / tg128), the
            model's prefill lengths, MTP decoding at long context; Qwen4 also cold (page cache dropped: weights and the
            SSD-paged Engram read from disk) before the warm runs. Greedy, chat template, thinking off, -b 512
  serve     Qwen3.8-27B IQ3_S under scripts/s9c_bench.py --short (1 client and 4 at once, thinking on and off) with the
            production server arguments
  llamacpp  llama.cpp at a pinned commit (cmake, GGML_NATIVE): llama-bench -p 512 -n 128 on every model
  ikllama   ik_llama.cpp at a pinned commit: the same, with run-time repacking (-rtr 1)
  recipes   recipes.json (CPU family / RAM tier -> model, quant, context, measured tok/s, the commands) + summary.md

Threads: the physical cores (OMP_NUM_THREADS, llama-bench -t) unless --threads. Every command line and its output go to
DIR/logs/; the numbers to DIR/<step>.json. Python stdlib only.
"""
import argparse
import concurrent.futures as cf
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
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
STEPS = ["hw", "models", "build", "smoke", "test", "gwenedeg", "serve", "llamacpp", "ikllama", "recipes"]

# tag: (download set, file under models/, profile)
RIG_MODELS = {
    "qwen4-35b-iq4xs": ("q4e-35b-iq4xs", "Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "qwen4"),
    "qwen4-35b-iq3xxs": ("q4e-35b-iq3xxs", "Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "qwen4"),
    "qwen38-27b-iq3s": ("3.8-27b-iq3s-mtp", "Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf", "qwen38"),
    "qwen38-27b-q4km": ("3.8-27b-q4km", "Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf", "qwen38"),
    "qwen35-4b-q8": ("3.5-4b-q8", "Qwen3.5-4B-GGUF/Qwen3.5-4B-Q8_0.gguf", "small"),
    "qwen35-0.8b-q8": ("3.5-0.8b-q8", "Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf", "small"),
    "qwen3-0.6b-q8": ("q8gguf", "Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf", "small"),
}
# the other engines, pinned (2026-12-06 masters; both load qwen35 and qwen4exp)
ENGINES = {
    "llamacpp": ("https://github.com/ggml-org/llama.cpp", "527b67126edabbaec810786ef4ffa98046f6e7b0",
                 ["-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF"], ["-fa", "on"]),
    "ikllama": ("https://github.com/ikawrakow/ik_llama.cpp", "d6960b3b0d2e8eb8068ea9866d0069bf12aa2e2f",
                ["-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF"], ["-fa", "1", "-rtr", "1"]),
}
SERVE_27B = ("--ctx 98304 --draft mtp -G 6 --tau 0.5 --repack -k q4-dot --slots 6 --parallel 4 --admit bound -v")

OUT = None
THREADS = 0
LOG_N = 0


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(cmd, env=None, timeout=3600, cwd=ROOT, label=None):
    """Run cmd (a list), its output to DIR/logs/NN-label.log; returns (rc, stdout, stderr, seconds)."""
    global LOG_N
    LOG_N += 1
    label = label or Path(cmd[0]).name
    log = OUT / "logs" / f"{LOG_N:03d}-{re.sub(r'[^A-Za-z0-9_.-]+', '_', label)[:60]}.log"
    full_env = dict(os.environ, **(env or {}))
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=cwd, env=full_env, capture_output=True, text=True, timeout=timeout,
                           errors="replace")
        rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = -9, (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), \
            f"TIMEOUT after {timeout} s"
    except FileNotFoundError as e:
        rc, out, err = 127, "", str(e)
    dt = time.time() - t0
    envs = " ".join(f"{k}={v}" for k, v in (env or {}).items())
    log.write_text(f"# {now()} rc={rc} {dt:.1f} s\n# {envs} {' '.join(map(str, cmd))}\n--- stdout\n{out}\n--- stderr\n{err}\n")
    return rc, out, err, dt


def sh(cmd):
    """A quick query (no log); '' on failure."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return ""


def save(step, data):
    (OUT / f"{step}.json").write_text(json.dumps(data, indent=1) + "\n")


def load(step):
    p = OUT / f"{step}.json"
    return json.loads(p.read_text()) if p.exists() else None


def drop_caches():
    subprocess.run(["sync"])
    try:
        Path("/proc/sys/vm/drop_caches").write_text("3\n")
        return True
    except OSError:
        return False


def present_models(selected):
    return {t: m for t, m in RIG_MODELS.items() if t in selected and (MODELS / m[1]).exists()}


# ---- hw

def cpu_family(vendor, fam, model):
    if vendor == "AuthenticAMD":
        if fam == 23:
            return "zen2" if model >= 0x30 else "zen1"
        if fam == 25:
            return "zen4" if (0x10 <= model <= 0x1f or 0x60 <= model <= 0x7f or 0xa0 <= model <= 0xaf) else "zen3"
        if fam == 26:
            return "zen5"
        return f"amd-family{fam}"
    return "intel" if vendor == "GenuineIntel" else vendor or "unknown"


def step_hw(a):
    info = {"date_utc": now(), "hostname": socket.gethostname(), "kernel": platform.release(), "arch": platform.machine()}
    cpuinfo = Path("/proc/cpuinfo").read_text()
    first = cpuinfo.split("\n\n")[0]
    field = lambda k: (re.search(rf"^{k}\s*:\s*(.+)$", first, re.M) or [None, ""])[1].strip()
    info["cpu_model"] = field("model name")
    vendor, fam, mod = field("vendor_id"), int(field("cpu family") or 0), int(field("model") or 0)
    info["cpu_family"] = cpu_family(vendor, fam, mod)
    info["cpuid"] = {"vendor": vendor, "family": fam, "model": mod}
    flags = set(field("flags").split())
    info["simd"] = {f: f in flags for f in ["avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512_vnni", "avx512_bf16",
                                            "avx512_vbmi", "avx_vnni"]}
    info["isa"] = "avx512-vnni" if info["simd"]["avx512_vnni"] and info["simd"]["avx512bw"] else \
        "avx2" if info["simd"]["avx2"] and info["simd"]["fma"] else "generic"
    cores = {tuple(l.split(",")) for l in sh(["lscpu", "-p=Core,Socket"]).splitlines() if l and not l.startswith("#")}
    info["cores"], info["threads"] = len(cores) or os.cpu_count(), os.cpu_count()
    info["lscpu"] = sh(["lscpu"])
    mem = int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024
    info["ram_gib"] = round(mem / 2**30, 1)
    dmi = sh(["dmidecode", "-t", "memory"])
    dimms = [d for d in dmi.split("\n\n") if "Memory Device" in d and re.search(r"Size:\s+\d", d)]
    g = lambda d, k: (re.search(rf"^\s*{k}:\s*(.+)$", d, re.M) or [None, ""])[1].strip()
    info["dimms"] = [{"size": g(d, "Size"), "type": g(d, "Type"), "speed": g(d, "Speed"),
                      "configured_speed": g(d, "Configured Memory Speed"), "part": g(d, "Part Number")} for d in dimms]
    info["disks"] = sh(["lsblk", "-d", "-o", "NAME,MODEL,SIZE,ROTA,TRAN"])
    # memory read bandwidth: bench/bw.c (OpenMP threads, a 4 GiB array, best of its passes)
    bw = Path(tempfile.gettempdir()) / "gwenedeg_rig_bw"
    rc, _, err, _ = run(["gcc", "-O3", "-march=native", "-fopenmp", str(ROOT / "bench" / "bw.c"), "-o", str(bw)], label="bw-build")
    info["bw_gbs"] = {}
    if rc == 0:
        for nt in sorted({1, 4, 8, info["cores"], info["threads"]}):
            if nt > info["threads"]:
                continue
            rc, out, _, _ = run([str(bw), "4096"], env={"OMP_NUM_THREADS": str(nt), "OMP_PROC_BIND": "spread"},
                                timeout=300, label=f"bw-{nt}")
            m = re.search(r"read BW=([0-9.]+) GB/s", out)
            if m:
                info["bw_gbs"][str(nt)] = float(m[1])
    # disk: fio on a scratch file in models/ (the disk the Engram pages come from)
    info["disk"] = {}
    if shutil.which("fio"):
        MODELS.mkdir(exist_ok=True)
        scratch = MODELS / ".rig-fio.tmp"
        for name, rw, bs, depth in [("seq_read_1m", "read", "1M", 16), ("rand_read_4k_qd32", "randread", "4k", 32),
                                    ("rand_read_4k_qd1", "randread", "4k", 1)]:
            rc, out, _, _ = run(["fio", "--name=" + name, f"--filename={scratch}", "--size=8G", f"--rw={rw}", f"--bs={bs}",
                                 f"--iodepth={depth}", "--direct=1", "--ioengine=libaio", "--runtime=20", "--time_based",
                                 "--output-format=json"], timeout=900, label=f"fio-{name}")
            try:
                j = json.loads(out[out.index("{"):])["jobs"][0]["read"]
                info["disk"][name] = {"mb_s": round(j["bw_bytes"] / 1e6, 1), "iops": round(j["iops"])}
            except (ValueError, KeyError, IndexError):
                info["disk"][name] = {"error": "see logs"}
        scratch.unlink(missing_ok=True)
    else:
        info["disk"]["error"] = "fio not installed"
    return info


# ---- models / build / test

TEST_SETS = ["hf", "q8gguf", "q4km", "3.5-0.8b-q8", "3.5-0.8b-q4km", "3.5-0.8b-q3km"]  # make test's files (+ the .bin)
BIN = MODELS / "Qwen3-0.6B-q8.bin"


def step_models(a):
    sets = sorted({RIG_MODELS[t][0] for t in a.models} | set(TEST_SETS))
    rc, out, err, dt = run([sys.executable, str(ROOT / "scripts" / "download_models.py"), *sets], timeout=6 * 3600,
                           label="download")
    res = {"sets": sets, "rc": rc, "seconds": round(dt), "tail": (out + err)[-1500:]}
    if rc != 0:
        raise SystemExit(f"models: download failed (rc {rc}), see {OUT}/logs")
    if not BIN.exists():  # qwen3.c's Q8_0 export of the HF weights (a CPU-torch .venv): make test's main model
        for cmd in (["bash", "scripts/setup_venv.sh"], ["bash", "scripts/export_q8.sh"]):
            rc, out, err, _ = run(cmd, timeout=3600, label=Path(cmd[1]).stem)
            if rc != 0:
                raise SystemExit(f"models: {cmd[1]} failed (rc {rc}), see {OUT}/logs")
    res["bin"] = BIN.exists()
    return res


def step_build(a):
    res = {"cc": sh(["gcc", "--version"]).splitlines()[0] if shutil.which("gcc") else "", "git_rev": git_rev()}
    run(["make", "clean"], label="make-clean")
    rc, out, err, dt = run(["make", f"-j{os.cpu_count()}", "gwenedeg", "gwenedeg-generic"], timeout=1800, label="make")
    res["build_rc"], res["build_s"] = rc, round(dt)
    res["warnings"] = len(re.findall(r"warning:", out + err))
    rc, out, err, _ = run(["make", "q4e-simd-test"], timeout=1800, label="q4e-simd-test")
    passes = re.findall(r"(\d+)/(\d+) passed", out + err)
    res["q4e_simd"] = {"rc": rc, "results": [f"{p}/{t}" for p, t in passes],
                       "ok": rc == 0 and len(passes) >= 1 and all(p == t for p, t in passes)}
    return res


def step_test(a):
    res = {}
    if not BIN.exists():  # (a skipped make test must not pass for a green one)
        raise SystemExit(f"test: {BIN} missing: run the models step (it exports it) or copy it in")
    rc, out, err, dt = run(["make", "test"], env={"TMPDIR": "/var/tmp"}, timeout=3 * 3600, label="make-test")
    summ = re.search(r"Summary: (\d+) passed, (\d+) failed", out)
    res["make_test"] = {"rc": rc, "seconds": round(dt), "passed": int(summ[1]) if summ else None,
                        "failed": int(summ[2]) if summ else None, "failures": re.findall(r"^\s+FAILED: (\S+)", out, re.M),
                        "skipped_notes": [l.strip()[:200] for l in out.splitlines() if re.search(r"\bskipp", l)][:40],
                        "tail": (out + err)[-2000:]}
    tags = [t for t, f in [("3.5-4b-q8", "Qwen3.5-4B-GGUF/Qwen3.5-4B-Q8_0.gguf"),
                           ("3.8-27b-q4km", "Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf")] if (MODELS / f).exists()]
    if tags:
        rc, out, err, dt = run(["bash", "tests/run_tests.sh", "--models", "--model-tags", ",".join(tags)],
                               env={"TMPDIR": "/var/tmp"}, timeout=3 * 3600, label="test-models")
        res["models_test"] = {"tags": tags, "rc": rc, "seconds": round(dt), "tail": (out + err)[-2000:]}
    return res


# ---- gwenedeg CLI

TIMING = re.compile(r"\[timing\] prompt:\s*(\d+)\s*tok in\s*([0-9.]+)\s*s\s*\(([0-9.]+)\s*tok/s\)\s*\|\s*generated:\s*(\d+)"
                    r"\s*tok in\s*([0-9.]+)\s*s\s*\(([0-9.]+)\s*tok/s\)")
SPEC = re.compile(r"\[timing\] speculative: .*?(\d+) drafted, (\d+) accepted \(([0-9.]+)%\), ([0-9.]+) tok/pass")


def prompt(chars, ask="Summarize the code above in one sentence."):
    """A fixed prompt of about chars characters (~4 per token): bench/s9c's long file, then a question."""
    src = (ROOT / "bench" / "s9c" / "long-32k.txt").read_text(encoding="utf-8")
    while len(src) < chars:
        src += src
    cut = src[:chars]
    return cut[:cut.rfind("\n") + 1] + "\n" + ask


DECODE_PROMPT = "Explain how CPU caches work, in detail."
# the line next to llama-bench's pp512 / tg128: ~512 prompt tokens, then an answer long enough for 128 tokens
# (gwenedeg has no ignore-EOS: the question asks for a long one; gen_tok records what was generated)
MICRO = (2050, "Explain the code above in detail, part by part.")


def gw(model, label, p, ctx, n, extra=(), cold=False, timeout=7200):
    env = {"OMP_NUM_THREADS": str(THREADS)}
    if cold and not drop_caches():
        return {"error": "cold run needs root (drop_caches)"}
    cmd = [str(ROOT / "gwenedeg"), str(model), "-c", str(ctx), "-n", str(n), "-t", "0", "-r", "0", "-b", "512",
           "--page-cache", "keep", *extra, "-i", p]
    rc, out, err, dt = run(cmd, env=env, timeout=timeout, label=label)
    m = TIMING.search(err)
    if rc != 0 or not m:
        return {"error": f"rc={rc}", "tail": err[-600:], "cmd": cmdline(cmd, env)}
    r = {"prompt_tok": int(m[1]), "prefill_s": float(m[2]), "prefill_tps": float(m[3]), "gen_tok": int(m[4]),
         "decode_s": float(m[5]), "decode_tps": float(m[6]), "wall_s": round(dt, 1), "cmd": cmdline(cmd, env)}
    s = SPEC.search(err)
    if s:
        r.update({"drafted": int(s[1]), "accepted": int(s[2]), "accept_pct": float(s[3]), "tok_per_pass": float(s[4])})
    mem = re.search(r"\[memory\][^\n]*", err)
    if mem:
        r["memory"] = mem[0]
    return r


def cmdline(cmd, env):
    q = lambda x: x if re.fullmatch(r"[A-Za-z0-9_./=:,+-]+", x) else "'" + x.replace("'", "'\\''")[:60] + "...'"
    return " ".join([f"{k}={v}" for k, v in env.items()] + [q(str(c)) for c in cmd])


def best(runs):
    ok = [r for r in runs if "error" not in r]
    if not ok:
        return runs[-1] if runs else {"error": "no run"}
    b = dict(max(ok, key=lambda r: r["decode_tps"] if r["gen_tok"] > 16 else r["prefill_tps"]))
    b["all_prefill_tps"] = [r["prefill_tps"] for r in ok]
    b["all_decode_tps"] = [r["decode_tps"] for r in ok]
    return b


def step_gwenedeg(a):
    res = {}
    for tag, (_, rel, prof) in present_models(a.models).items():
        model, r = MODELS / rel, {}
        reps = lambda label, *args, **kw: best([gw(model, f"{tag}-{label}", *args, **kw) for _ in range(a.reps)])
        # Qwen4's repack is where its wide-prefill speed-up comes from; benchmark the supported fast path.
        rep = ["--repack"] if "iq3s" in tag or prof == "qwen4" else []
        if prof == "qwen4":
            # cold first (page cache dropped: the trunk and the Engram shard come from the disk), then warm
            r["cold_micro"] = gw(model, f"{tag}-cold-micro", prompt(*MICRO), 4096, 128, rep, cold=True)
            r["micro"] = reps("micro", prompt(*MICRO), 4096, 128, rep)
            r["prefill_800"] = reps("p800", prompt(3200), 4096, 16, rep)
            r["prefill_2400_qsa"] = reps("p2400", prompt(9600), 8192, 16, rep)
            r["mtp_128k"] = reps("mtp128k", DECODE_PROMPT, 131072, 64, rep + ["-k", "q8-dot", "-D", "mtp", "-G", "6", "--tau", "0.5"])
        elif prof == "qwen38":
            r["micro"] = reps("micro", prompt(*MICRO), 4096, 128, rep)
            r["prefill_1500"] = reps("p1500", prompt(6000), 4096, 16, rep)
            r["mtp_98k"] = reps("mtp98k", DECODE_PROMPT, 98304, 64, rep + ["-k", "q4-dot", "-D", "mtp", "-G", "6", "--tau", "0.5"])
        else:
            r["micro"] = reps("micro", prompt(*MICRO), 4096, 128)
            r["prefill_1500"] = reps("p1500", prompt(6000), 4096, 16)
        res[tag] = r
        save("gwenedeg.partial", res)
    return res


# ---- serve

def http(port, path, body=None, key=None, stream=False, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read().decode()
            return r.status, (data if stream else json.loads(data))
    except urllib.error.HTTPError as e:
        return e.code, None


def full_output(r):
    """A response's whole output (content, reasoning, tool calls): what the bit-for-bit comparisons compare."""
    m = ((r or {}).get("choices") or [{}])[0].get("message") or {}
    if not m:
        return None
    return json.dumps([m.get("content"), m.get("reasoning_content"), m.get("tool_calls")], sort_keys=True)


RUNNING = re.compile(r"\[engine\] job -> slot \d+: .*?, (\d+) running")


def serve_smoke(model, draft=("--draft", "mtp", "-G", "6", "--tau", "0.5")):
    """gwenedeg serve's features on one file (qwen4exp: the nseg > 1 pass and --kv-disk format 3 on the real model).
    Every comparison is of whole greedy outputs, thinking off (an empty thinking-only reply would compare as equal)."""
    port, key = 18193, "rig-" + os.urandom(6).hex()
    kvdisk = tempfile.mkdtemp(prefix="gw_rig_kvdisk_", dir="/var/tmp")
    cmd = [str(ROOT / "gwenedeg"), "serve", str(model), "--host", "127.0.0.1", "--port", str(port), "--ctx", "16384",
           "-k", "q8-dot", *draft, "--parallel", "2", "--slots", "2", "-v",
           "--admit", "bound", "--kv-disk", kvdisk, "--kv-disk-min", "16", "--page-cache", "keep"]
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS), GWENEDEG_API_KEY=key)
    log_path = OUT / "logs" / "serve-smoke.log"
    log = open(log_path, "w")
    srv = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    res = {"cmd": cmdline(cmd, {"OMP_NUM_THREADS": str(THREADS), "GWENEDEG_API_KEY": "..."})}
    q = lambda c, n=24: {"messages": [{"role": "user", "content": c}], "max_tokens": n, "temperature": 0,
                         "chat_template_kwargs": {"enable_thinking": False}}
    chat = lambda body: http(port, "/v1/chat/completions", body, key)
    try:
        for _ in range(1200):
            if srv.poll() is not None:
                raise RuntimeError("serve exited early, see logs/serve-smoke.log")
            try:
                if http(port, "/health", timeout=2)[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.5)
        res["no_key_status"] = http(port, "/v1/chat/completions", q("Hi"))[0]

        # two requests in the same passes, then each alone: the same outputs (qwen4exp: nseg > 1 vs 1). Long answers,
        # so that the second is admitted while the first decodes; the overlap is checked, not assumed: the server's -v
        # admission line ("N running") and the two decode intervals (client receipt time - predicted_ms)
        pq = [q("Explain in detail how a hash table works, with an example.", 64),
              q("Explain in detail how a B-tree works, with an example.", 64)]
        log.flush()
        off = log_path.stat().st_size

        def timed(body):
            st, r = chat(body)
            return st, r, time.time()
        with cf.ThreadPoolExecutor(2) as ex:
            (s1, r1, e1), (s2, r2, e2) = [f.result() for f in [ex.submit(timed, b) for b in pq]]
        time.sleep(0.5)
        with open(log_path, errors="replace") as f:
            f.seek(off)
            running = [int(n) for n in RUNNING.findall(f.read())]
        res["parallel2"] = s1 == 200 and s2 == 200 and bool(full_output(r1)) and bool(full_output(r2))
        dec = [(e - r["timings"]["predicted_ms"] / 1e3, e) for r, e in ((r1, e1), (r2, e2)) if r and r.get("timings")]
        overlap = max(0.0, min(d[1] for d in dec) - max(d[0] for d in dec)) if len(dec) == 2 else 0.0
        res["parallel2_running_at_admission"] = running
        res["parallel2_decode_overlap_s"] = round(overlap, 2)
        res["parallel2_gen_tokens"] = [(r or {}).get("timings", {}).get("predicted_n") for r in (r1, r2)]
        overlapped = max(running, default=0) >= 2 and overlap > 0
        a1, a2 = chat(pq[0])[1], chat(pq[1])[1]
        same = full_output(r1) is not None and full_output(r1) == full_output(a1) and full_output(r2) == full_output(a2)
        res["parallel2_same_as_alone"] = same if overlapped else "not overlapped"

        long_q = q(prompt(3000) + "\nName one function above.", 16)
        s, r0 = chat(long_q)
        s, rc_ = chat(long_q)
        res["prefix_reuse_cache_n"] = (rc_ or {}).get("timings", {}).get("cache_n")
        res["prefix_reuse_same_answer"] = full_output(r0) is not None and full_output(rc_) == full_output(r0)
        body = dict(q("Count from 1 to 10.", 32), stream=True)
        s, txt = http(port, "/v1/chat/completions", body, key, stream=True)
        res["stream_chunks"] = txt.count("data: {") if txt else 0
        res["stream_done"] = bool(txt) and "data: [DONE]" in txt
        tool = dict(q("What is the weather in Paris?", 96), tools=[{"type": "function", "function": {
            "name": "get_weather", "description": "Get the current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])
        s, r = chat(tool)
        res["tool_call"] = bool(r and r["choices"][0]["message"].get("tool_calls"))
        for i in range(3):  # more conversations than slots: evictions save to --kv-disk
            chat(q(prompt(400 + 100 * i) + "\nOne word.", 4))
        res["kv_disk_files"] = sum(len([f for f in fs if not f.endswith(".tmp")]) for _, _, fs in os.walk(kvdisk))
        s, r = chat(long_q)  # evicted by now: its prefix comes back from --kv-disk, then the same decoding
        res["kv_disk_restore_cache_n"] = (r or {}).get("timings", {}).get("cache_n")
        res["kv_disk_restore_same_answer"] = full_output(r0) is not None and full_output(r) == full_output(r0)
        # the serializer alone: the restored prefix == the same prefix kept in memory (the same prompt split), so a
        # batch-shape dependence of the forward pass (fresh 747 tokens vs 740 cached + 7) does not count against it
        res["kv_disk_restore_same_as_cached"] = full_output(rc_) is not None and full_output(r) == full_output(rc_)
        # two verdicts: the features work; the outputs do not depend on how the tokens were batched
        res["ok_features"] = (res["no_key_status"] == 401 and res["parallel2"] and (res["prefix_reuse_cache_n"] or 0) > 0
                              and res["stream_done"] and res["tool_call"] and res["kv_disk_files"] > 0
                              and (res["kv_disk_restore_cache_n"] or 0) > 0 and res["kv_disk_restore_same_as_cached"])
        res["bit_exact_across_batch_shapes"] = (res["parallel2_same_as_alone"] is True and res["prefix_reuse_same_answer"]
                                                and res["kv_disk_restore_same_answer"])
        res["ok"] = res["ok_features"] and res["bit_exact_across_batch_shapes"]
    except Exception as e:  # noqa: BLE001 (record whatever broke: a finding, the sweep goes on)
        res["error"] = str(e)[:500]
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
        shutil.rmtree(kvdisk, ignore_errors=True)
    return res


def step_smoke(a):
    pm = present_models(a.models)
    if "qwen4-35b-iq4xs" not in pm:
        return {"skipped": "qwen4-35b-iq4xs not selected or not downloaded"}
    return {"qwen4_smoke": serve_smoke(MODELS / pm["qwen4-35b-iq4xs"][1])}


def step_serve(a):
    res = {}
    pm = present_models(a.models)
    if "qwen38-27b-iq3s" in pm:
        js = OUT / "serve-27b-short.json"
        rc, out, err, dt = run([sys.executable, "scripts/s9c_bench.py", "--model", str(MODELS / pm["qwen38-27b-iq3s"][1]),
                                "--serve-args", SERVE_27B, "--short", "--think", "1,0", "--label", "rig-27b",
                                "--json", str(js)], env={"OMP_NUM_THREADS": str(THREADS)}, timeout=6 * 3600,
                               label="s9c-27b-short")
        res["qwen38_27b_short"] = {"rc": rc, "seconds": round(dt), "summary": out[-2500:], "json": js.name,
                                   "serve_args": SERVE_27B}
    return res


# ---- llama.cpp / ik_llama.cpp

def step_engine(a, name):
    url, sha, cmake, flags = ENGINES[name]
    src = Path(a.engines_dir) / name
    res = {"url": url, "commit": sha}
    if not (src / ".git").exists():
        run(["git", "clone", "-q", url, str(src)], timeout=1800, label=f"{name}-clone")
    rc, _, err, _ = run(["git", "-C", str(src), "checkout", "-q", sha], label=f"{name}-checkout")
    if rc != 0:
        return dict(res, error="checkout failed: " + err[-300:])
    build = src / "build"
    rc, _, err, _ = run(["cmake", "-S", str(src), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release", *cmake], timeout=1800,
                        label=f"{name}-cmake")
    if rc == 0:
        rc, _, err, dt = run(["cmake", "--build", str(build), f"-j{os.cpu_count()}", "--target", "llama-bench",
                              "llama-server"], timeout=3600, label=f"{name}-build")
    if rc != 0:
        return dict(res, error="build failed: " + err[-500:])
    res["cmake"] = cmake
    bench = build / "bin" / "llama-bench"
    for tag, (_, rel, _) in present_models(a.models).items():
        cmd = [str(bench), "-m", str(MODELS / rel), "-t", str(THREADS), "-p", "512", "-n", "128", "-r", "2", *flags,
               "-o", "json"]
        rc, out, err, dt = run(cmd, timeout=7200, label=f"{name}-{tag}")
        try:
            rows = json.loads(out[out.index("["):])
            res[tag] = {"cmd": " ".join(map(str, cmd)), "rows": [
                {"n_prompt": x.get("n_prompt"), "n_gen": x.get("n_gen"), "avg_ts": round(x.get("avg_ts", 0), 2),
                 "stddev_ts": round(x.get("stddev_ts", 0), 2)} for x in rows]}
        except (ValueError, KeyError):
            res[tag] = {"cmd": " ".join(map(str, cmd)), "error": f"rc={rc}", "tail": err[-500:]}
        save(f"{name}.partial", res)
    return res


# ---- recipes

def ram_tier(gib):
    for t in [8, 16, 32, 64, 96, 128, 192, 256, 384, 512]:
        if gib <= t * 1.02:
            return t
    return int(gib)


def step_recipes(a):
    hw, gwr = load("hw") or {}, load("gwenedeg") or {}
    build, serve = load("build") or {}, load("serve") or {}
    lc, ik = load("llamacpp") or {}, load("ikllama") or {}
    rec = []
    for tag, r in gwr.items():
        if tag not in RIG_MODELS:
            continue
        dset, rel, prof = RIG_MODELS[tag]
        long = r.get("mtp_128k") or r.get("mtp_98k")
        micro = r.get("micro", {})
        e = {"cpu_model": hw.get("cpu_model"), "cpu_family": hw.get("cpu_family"), "isa": hw.get("isa"),
             "cores": hw.get("cores"), "ram_gib": hw.get("ram_gib"), "ram_tier_gb": ram_tier(hw.get("ram_gib", 0)),
             "bw_gbs_all": max(hw.get("bw_gbs", {}).values(), default=None), "threads": THREADS,
             "model": tag, "file": Path(rel).name, "git_rev": build.get("git_rev"), "date_utc": now(),
             "prefill_tps_512": micro.get("prefill_tps"), "decode_tps": micro.get("decode_tps"),
             "download_cmd": f"scripts/download_models.py {dset}", "build_cmd": "make gwenedeg"}
        if long and "error" not in long:
            ctx = 131072 if prof == "qwen4" else 98304
            e.update({"max_context_tested": ctx, "mtp_decode_tps": long["decode_tps"], "mtp_accept_pct": long.get("accept_pct"),
                      "run_cmd": long["cmd"].replace(str(ROOT) + "/", "./").replace("/root/gwenedeg/", "./")})
            # (/root/gwenedeg: rig_hetzner.py's clone, when the database is rebuilt from a fetched copy elsewhere)
        for k in ["prefill_800", "prefill_2400_qsa", "prefill_1500"]:
            if k in r and "error" not in r[k]:
                e[k + "_tps"] = r[k]["prefill_tps"]
        if "cold_micro" in r and "error" not in r["cold_micro"]:
            e["cold_prefill_tps_512"], e["cold_decode_tps"] = r["cold_micro"]["prefill_tps"], r["cold_micro"]["decode_tps"]
        for name, eng in [("llamacpp", lc), ("ikllama", ik)]:
            rows = (eng.get(tag) or {}).get("rows") or []
            pp = [x["avg_ts"] for x in rows if x["n_prompt"] and not x["n_gen"]]
            tg = [x["avg_ts"] for x in rows if x["n_gen"] and not x["n_prompt"]]
            if pp or tg:
                e[name] = {"commit": eng.get("commit", "")[:10], "pp512_tps": pp[0] if pp else None, "tg128_tps": tg[0] if tg else None}
        rec.append(e)
    out = {"hw": {k: hw.get(k) for k in ["cpu_model", "cpu_family", "isa", "cores", "threads", "ram_gib", "dimms", "bw_gbs", "disk"]},
           "build": {k: build.get(k) for k in ["git_rev", "cc", "warnings", "q4e_simd"]},
           "tests": {k: v.get("rc", v.get("skipped")) for k, v in (load("test") or {}).items() if isinstance(v, dict)},
           "smoke": load("smoke") or {}, "serve": serve, "recipes": rec}
    lines = [f"# {hw.get('cpu_model')} ({hw.get('cpu_family')}, {hw.get('isa')}), {hw.get('cores')} cores, "
             f"{hw.get('ram_gib')} GiB", "", f"gwenedeg `{build.get('git_rev')}`, {THREADS} threads, {now()}; read "
             f"bandwidth {hw.get('bw_gbs')} GB/s; disk {hw.get('disk')}", "",
             "| model | prefill ~512 | decode | MTP long ctx | llama.cpp pp512 / tg128 | ik_llama.cpp pp512 / tg128 | cold prefill / decode |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    f = lambda x: "—" if x is None else f"{x:.1f}"
    for e in rec:
        l, i = e.get("llamacpp", {}), e.get("ikllama", {})
        lines.append(f"| {e['model']} | {f(e['prefill_tps_512'])} | {f(e['decode_tps'])} | {f(e.get('mtp_decode_tps'))} | "
                     f"{f(l.get('pp512_tps'))} / {f(l.get('tg128_tps'))} | {f(i.get('pp512_tps'))} / {f(i.get('tg128_tps'))} | "
                     f"{f(e.get('cold_prefill_tps_512'))} / {f(e.get('cold_decode_tps'))} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    out["n"] = len(rec)
    return out  # (main saves it as recipes.json: the database itself, not a count over it)


def git_rev():
    return sh(["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"]).strip()


def main():
    global OUT, THREADS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="the results directory (e.g. bench/rigs/zen3-5950x)")
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--models", default=",".join(RIG_MODELS), help="model tags (default all): " + ", ".join(RIG_MODELS))
    ap.add_argument("--threads", type=int, default=0, help="default: the physical cores")
    ap.add_argument("--reps", type=int, default=2, help="warm runs per measurement (the best is kept, all recorded)")
    ap.add_argument("--engines-dir", default="/var/tmp/rig-engines")
    ap.add_argument("--force", action="store_true", help="rerun steps whose results exist")
    a = ap.parse_args()
    a.models = [m for m in a.models.split(",") if m]
    bad = [m for m in a.models if m not in RIG_MODELS] + [s for s in a.steps.split(",") if s not in STEPS]
    if bad:
        ap.error("unknown: " + ", ".join(bad))
    OUT = Path(a.out).resolve()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    cores = {tuple(l.split(",")) for l in sh(["lscpu", "-p=Core,Socket"]).splitlines() if l and not l.startswith("#")}
    THREADS = a.threads or len(cores) or os.cpu_count()
    if os.geteuid() != 0:
        print("note: not root: no cold runs (drop_caches), no DIMM details (dmidecode)", file=sys.stderr)
    steps = [s for s in STEPS if s in a.steps.split(",")]
    for s in steps:
        if load(s) is not None and not a.force and s != "recipes":
            print(f"[{s}] done before ({OUT / (s + '.json')}), skipped")
            continue
        print(f"[{s}] {now()} ...", flush=True)
        t0 = time.time()
        fn = {"hw": step_hw, "models": step_models, "build": step_build, "smoke": step_smoke, "test": step_test,
              "gwenedeg": step_gwenedeg, "serve": step_serve, "recipes": step_recipes}.get(s)
        data = fn(a) if fn else step_engine(a, s)
        data["step_seconds"] = round(time.time() - t0)
        save(s, data)
        (OUT / f"{s}.partial.json").unlink(missing_ok=True)
        print(f"[{s}] {round(time.time() - t0)} s: {json.dumps(data)[:300]}", flush=True)
    print(f"done: {OUT}")


if __name__ == "__main__":
    main()
