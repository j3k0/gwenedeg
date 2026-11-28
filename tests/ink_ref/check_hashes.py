"""sha256 manifest of the deterministic outputs of make_tiny.sh (the generated files themselves are not committed).
usage: python3 -I check_hashes.py BUILDDIR [--write]
  default : verify BUILDDIR against hashes.sha256 next to this script; exit 1 on any mismatch or missing file.
  --write : (re)write hashes.sha256 from BUILDDIR.
.npz files are hashed by content (sorted arrays: name, dtype, shape, bytes) because zip container bytes may differ.
"""
import hashlib, os, sys
sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "hashes.sha256")
FILES = [
    "tiny2/tiny.safetensors", "tiny2/config.json", "tiny2/tiny_cfg_kwargs.json", "tiny2/ref.npz",
    "tiny2/summary.txt", "tiny2.gguf",
    "np-tiny2/logits.npy", "np-tiny2/app_out.npy", "np-tiny2/app_norms.npy", "np-tiny2/top10.txt",
    "tiny/tiny.safetensors", "tiny/config.json", "tiny/tiny_cfg_kwargs.json", "tiny/ref.npz",
    "tiny/logits_prefill16_decode8.npy", "tiny/summary.txt",
    "tiny.gguf", "tiny_bf16.gguf", "tiny_q8.gguf",
    "np-tiny/logits.npy", "np-tiny/app_out.npy", "np-tiny/app_norms.npy", "np-tiny/top10.txt",
    "np-tiny-split16/logits.npy", "np-tiny-split16/app_out.npy",
    "np-tiny-bf16/logits.npy", "np-tiny-q8/logits.npy",
]

def digest(path):
    if path.endswith(".npz"):
        h = hashlib.sha256()
        z = np.load(path)
        for k in sorted(z.files):
            a = z[k]
            h.update(k.encode() + b"\0" + str(a.dtype).encode() + b"\0" + str(a.shape).encode() + b"\0")
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""): h.update(chunk)
    return h.hexdigest()

build = sys.argv[1]
if "--write" in sys.argv:
    with open(MANIFEST, "w") as f:
        for rel in FILES:
            f.write(f"{digest(os.path.join(build, rel))}  {rel}\n")
    print(f"wrote {MANIFEST} ({len(FILES)} entries)")
    sys.exit(0)

want = {}
for line in open(MANIFEST):
    line = line.rstrip("\n")
    if line: h, rel = line.split("  ", 1); want[rel] = h
bad = 0
for rel, h in want.items():
    p = os.path.join(build, rel)
    if not os.path.exists(p): print(f"MISSING {rel}"); bad += 1; continue
    d = digest(p)
    if d != h: print(f"MISMATCH {rel}: {d} != {h}"); bad += 1
    else: print(f"ok       {rel}")
extra = set(FILES) - set(want)
if extra: print("in FILES but not in the manifest:", sorted(extra)); bad += 1
print(f"{len(want) - bad}/{len(want)} match")
sys.exit(1 if bad else 0)
