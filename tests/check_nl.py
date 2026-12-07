#!/usr/bin/env python3
"""End-to-end check of IQ4_NL / Q2_0 matrices (src/iquants.h, INK.2) through the loader and the forward pass, on
synth-nl.gguf (tests/make_synth_nl.py: a small Qwen3 with dim 576 and ffn 1152, no multiple of 256; every matrix IQ4_NL or
Q2_0, mixed within the fused phases; a Q8_0 tied embedding): `-m logits` of the AVX-512 build at -b 1 / 7 / 64 (decode rows,
the small-batch kernels, the tiled GEMM) and at 3 threads are bit-identical, the generic build's equal them bitwise, and
they match tests/ref_forward.py (fp32 activations on the file's weights dequantized by tests/ggufmini.py: what gwenedeg
computes minus its int8 activations) to cos mean >= 0.99 / min >= 0.95 over all positions.
Usage: python3 -I tests/check_nl.py [--gwenedeg ./gwenedeg] [--generic ./gwenedeg-generic] [--model synth-nl.gguf | --src
Qwen3-0.6B-Q4_K_M.gguf --out DIR]; at most 4 threads. Exit status 1 on a failure.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ggufmini as G  # noqa: E402
import make_synth_nl as MK  # noqa: E402
import ref_forward as R  # noqa: E402
import tmpdir  # noqa: E402  (removed at exit and on a kill too, tests/tmpdir.py)

ROOT = os.path.dirname(HERE)
TEXT = ("The quick brown fox jumps over the lazy dog, and then it kept running through the forest for a very long time "
        "while the sun went down behind the hills.")


def run(cmd, threads):
    return subprocess.run(cmd, env=dict(os.environ, OMP_NUM_THREADS=str(threads)), capture_output=True)


def read_logits(path):
    raw = np.fromfile(path, dtype=np.int32, count=2)
    n = int(raw[0])
    return np.fromfile(path, dtype=np.int32, count=2 + n)[2:], np.fromfile(path, dtype=np.float32, offset=4 * (2 + n)).reshape(n, int(raw[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gwenedeg", default=os.path.join(ROOT, "gwenedeg"))
    ap.add_argument("--generic", default=os.path.join(ROOT, "gwenedeg-generic"))
    ap.add_argument("--model")
    ap.add_argument("--src", default=MK.MS.SRC)
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "synth"))
    a = ap.parse_args()
    if not a.model:
        os.makedirs(a.out, exist_ok=True)
        a.model = os.path.join(a.out, "synth-nl.gguf")
        if not os.path.exists(a.model):
            if not os.path.exists(a.src):
                print(f"missing {a.src} (the tokenizer metadata)", file=sys.stderr)
                return 2
            MK.build(G.GgufFile(a.src), a.model)
    res = []
    tmp = tmpdir.mkdtemp(prefix="nl-")

    def logits(binary, b, th, tag):
        path = os.path.join(tmp, tag + ".bin")
        p = run([binary, a.model, "-c", "4096", "-m", "logits", "-b", str(b), "-i", TEXT, "-o", path], th)
        if p.returncode != 0:
            res.append((False, f"nl/{tag}", "gwenedeg failed: " + p.stderr.decode(errors="replace")[-300:]))
            return None
        return path

    def same(x, y):
        return open(x, "rb").read() == open(y, "rb").read()

    base = logits(a.gwenedeg, 1, 4, "avx_b1")
    if base:
        for b, th in ((7, 4), (64, 4), (64, 3)):
            p = logits(a.gwenedeg, b, th, f"avx_b{b}_t{th}")
            if p:
                res.append((same(base, p), f"nl/batched/b{b}_t{th}", f"-b {b} at {th} threads vs -b 1: " + ("bit-identical" if same(base, p) else "DIFFER")))
        if os.path.isfile(a.generic) and os.access(a.generic, os.X_OK):
            for b in (1, 7, 64):
                p = logits(a.generic, b, 4, f"gen_b{b}")
                if p:
                    res.append((same(base, p), f"nl/kernels/generic_b{b}", f"generic build -b {b} vs the AVX-512 build -b 1: " + ("bit-identical" if same(base, p) else "DIFFER")))
        ids, got = read_logits(base)
        f = G.GgufFile(a.model)
        want = R.forward(f, [[int(t) for t in ids]])[0]
        cos = (got.astype(np.float64) * want).sum(1) / (np.linalg.norm(got.astype(np.float64), axis=1) * np.linalg.norm(want.astype(np.float64), axis=1))
        ok = cos.mean() >= 0.99 and cos.min() >= 0.95
        res.append((ok, "nl/logits_ref", f"{len(ids)} positions vs tests/ref_forward.py: cos mean {cos.mean():.5f}, min {cos.min():.5f}"
                    f", top-1 {int((got.argmax(1) == want.argmax(1)).sum())}/{len(ids)}"))
    for ok, name, msg in res:
        print(("ok   " if ok else "FAIL ") + f"{name}: {msg}")
    return 0 if res and all(r[0] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
