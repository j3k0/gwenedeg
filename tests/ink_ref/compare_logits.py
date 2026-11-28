"""Compare logits against the numpy reference (tests/ink_ref/np_forward.py's logits.npy): per position the cosine,
the top-1 match and KL(ref || candidate); a summary; exit 1 if a threshold fails.

usage: python3 -I compare_logits.py CANDIDATE REF [--min-cos X] [--min-top1 F] [--max-kl X] [--ids 1,2,3] [--quiet]

CANDIDATE: the C engine's `-m logits -o FILE` binary (int32 n, int32 vocab, int32 ids[n], float32 logits[n][vocab])
           or a float32 logits .npy [T, V].
REF:       np_forward's OUTDIR (its logits.npy is read) or a logits .npy directly.
If the vocabularies differ, both are cut to the smaller one (the GGUF's padded rows carry no meaning; np_forward
already drops the rows past vocab_size_unpadded). Thresholds: any of them may be given as -1 to disable it.
"""
import os, sys
sys.dont_write_bytecode = True
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("candidate"); ap.add_argument("ref")
ap.add_argument("--min-cos", type=float, default=0.999)
ap.add_argument("--min-top1", type=float, default=0.95, help="fraction of positions with equal top-1")
ap.add_argument("--max-kl", type=float, default=0.1, help="worst per-position KL(ref || cand), nats")
ap.add_argument("--ids", default=None, help="expected token ids (checked against the engine file's ids)")
ap.add_argument("--quiet", action="store_true")
args = ap.parse_args()

def load(path):
    if os.path.isdir(path): path = os.path.join(path, "logits.npy")
    if path.endswith(".npy"):
        return None, np.load(path).astype(np.float64)
    raw = np.fromfile(path, dtype=np.int32, count=2)
    if raw.size < 2 or raw[0] < 1 or raw[0] > 1 << 20 or raw[1] < 1 or raw[1] > 1 << 22:
        raise SystemExit(f"{path}: not an engine logits file (header {raw.tolist()}) nor a .npy")
    n, v = int(raw[0]), int(raw[1])
    ids = np.fromfile(path, dtype=np.int32, count=n, offset=8)
    lg = np.fromfile(path, dtype=np.float32, count=n * v, offset=8 + 4 * n)
    if lg.size != n * v: raise SystemExit(f"{path}: truncated ({lg.size} of {n * v} logits)")
    return ids, lg.reshape(n, v).astype(np.float64)

cids, cand = load(args.candidate)
_, ref = load(args.ref)
if cids is not None and args.ids is not None:
    want = [int(t) for t in args.ids.split(",")]
    if list(cids[:len(want)]) != want: raise SystemExit(f"engine ids {list(cids)} != expected {want}")
if cand.shape != ref.shape:
    T = min(cand.shape[0], ref.shape[0]); V = min(cand.shape[1], ref.shape[1])
    print(f"shapes differ {cand.shape} vs {ref.shape}: comparing the first {T} positions, {V} vocab entries")
    cand, ref = cand[:T, :V], ref[:T, :V]
if not np.isfinite(cand).all(): raise SystemExit("candidate has non-finite logits")

def logsoftmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))

cos = (cand * ref).sum(-1) / (np.linalg.norm(cand, axis=-1) * np.linalg.norm(ref, axis=-1))
top1 = cand.argmax(-1) == ref.argmax(-1)
lp, lq = logsoftmax(ref), logsoftmax(cand)
kl = (np.exp(lp) * (lp - lq)).sum(-1)
mx = np.abs(cand - ref).max(-1)

ok = True
for t in range(len(cos)):
    if not args.quiet:
        print(f"pos {t:3d}: cos {cos[t]:.7f}  top1 {'==' if top1[t] else '!='} ({int(ref[t].argmax())} vs {int(cand[t].argmax())})"
              f"  KL {kl[t]:.3e}  max|d| {mx[t]:.3e}")
    if args.min_cos >= 0 and cos[t] < args.min_cos: ok = False
    if args.max_kl >= 0 and kl[t] > args.max_kl: ok = False
frac = float(top1.mean())
if args.min_top1 >= 0 and frac < args.min_top1: ok = False
print(f"{len(cos)} positions: cos min {cos.min():.7f} mean {cos.mean():.7f}; top1 {int(top1.sum())}/{len(top1)}"
      f" ({frac:.3f}); KL max {kl.max():.3e} mean {kl.mean():.3e}; max|d| {mx.max():.3e}")
print("thresholds: min-cos %.6g min-top1 %.6g max-kl %.6g -> %s" % (args.min_cos, args.min_top1, args.max_kl, "PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
