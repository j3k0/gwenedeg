"""Independent numpy forward of inkling2_loop that READS A GGUF (pread, rows dequantized on demand; experts one at a time).
usage: python3 -I np_forward.py MODEL.gguf OUTDIR --ids 1,2,3 [--ref tiny-out/ref.npz] [--split N] [--gu halves|swap|interleave] [--maxapps N]
 float32 math, <= 2 BLAS threads, state per layer application (K/V history, the four conv histories), chunks: --split N feeds the
 prompt as a first chunk of N tokens, then one token at a time (checks the state handling). Writes OUTDIR/logits.npy [T, vocab_unpadded],
 app_out.npy [napps, T, D], app_norms.npy, top10.txt, timing in log. Layout assumptions = llama.cpp's converter (see report-np.md)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "2"
import sys, time, math, resource, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # tests/ggufmini.py
import numpy as np
import ggufmini as gm

ap = argparse.ArgumentParser()
ap.add_argument("gguf"); ap.add_argument("out"); ap.add_argument("--ids", required=True)
ap.add_argument("--ref"); ap.add_argument("--split", type=int, default=0)
ap.add_argument("--gu", default="halves"); ap.add_argument("--maxapps", type=int, default=0)
ap.add_argument("--tapflip", action="store_true"); ap.add_argument("--dynflip", action="store_true")
ap.add_argument("--dump", default=None, help="write every application's intermediates to DIR (per-application dumps for the C ops)")
ap.add_argument("--dumpatt", default=None, help="DIR: the attention hook dumps (q/k/v/rel/sink/gate/att/in_q/k/v and att_post_conv)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
t00 = time.time()
def log(*a):
    print(f"[{time.time()-t00:7.1f}s rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:6.0f}MB]", *a, flush=True)

F = gm.GgufFile(args.gguf)
fd = os.open(args.gguf, os.O_RDONLY)
kv = F.kv; P = "inkling2_loop."
def K(k): return kv[P + k]
L, D, E, TK, I = int(K("block_count")), int(K("embedding_length")), int(K("expert_count")), int(K("expert_used_count")), int(K("expert_feed_forward_length"))
NH = [int(x) for x in K("attention.head_count")]; NKV = [int(x) for x in K("attention.head_count_kv")]
HD = int(K("attention.key_length")); WIN = int(K("attention.sliding_window")); SWA = [bool(x) for x in K("attention.sliding_window_pattern")]
DR = int(K("attention.relative_length")); QKC = float(K("attention.qk_clip")); RC = float(K("attention.relative_clip"))
FLOOR, ALPHA = float(K("attention.log_scale_floor")), float(K("attention.log_scale_alpha"))
LS, LE, NP = int(K("loop.start")), int(K("loop.end")), int(K("loop.count")); BS = int(K("attn_res.block_size"))
EPS = float(K("attention.layer_norm_rms_epsilon")); SC = float(K("expert_weights_scale"))
GB, UB, SOFTCAP = float(K("activation.situ_beta")), float(K("activation.situ_linear_beta")), float(K("final_logit_softcapping"))
VU = int(K("vocab_size_unpadded")); NCONV = int(K("shortconv.l_cache"))
assert NCONV == 4 and int(K("loop.gate_rank")) > 0 and not K("loop.varying")
# the application schedule: (phys layer, pass or None)
sched = [(l, 0) for l in range(LS)] + [(l, p) for p in range(NP) for l in range(LS, LE)] + [(l, 0) for l in range(LE, L)]
NA = len(sched)
if args.maxapps: sched = sched[:args.maxapps]
log(f"{args.gguf}: L={L} D={D} E={E} top{TK} I={I} apps={NA} (running {len(sched)}) vocab_unpadded={VU}")

def raw(name, r0, n):
    ne, typ, off = F.tensors[name]
    rb = gm.row_bytes(typ, ne[0]); nrows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
    assert 0 <= r0 and r0 + n <= nrows, (name, r0, n, nrows)
    b = os.pread(fd, n * rb, F.data_off + off + r0 * rb)
    assert len(b) == n * rb
    return np.frombuffer(b, np.uint8).reshape(n, rb), typ, ne[0]
def rows(name, r0=0, n=None, chunk=1024):
    ne, typ, _ = F.tensors[name]; nrows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
    n = nrows - r0 if n is None else n
    out = np.empty((n, ne[0]), np.float32)
    for s in range(0, n, chunk):
        m = min(chunk, n - s); d, t, c = raw(name, r0 + s, m); out[s:s + m] = gm.dequant(t, d, m, c)
    return out
def has(name): return name in F.tensors
def vec(name):
    a = rows(name); return a[0] if a.shape[0] == 1 else a

def rms(x, w=None):
    y = x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(EPS), dtype=np.float32))
    return y if w is None else y * w
def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)
def mix(states, q):                                     # [T,S,D], [nq,D] -> [T,nq,D]
    n = rms(states)
    p = softmax(np.einsum("qd,tsd->tqs", q, n) / np.float32(math.sqrt(D)))
    return np.einsum("tqs,tsd->tqd", p, n).astype(np.float32)
def clip(x, thr): return x * np.minimum(np.float32(1.0), thr / (np.linalg.norm(x, axis=-1, keepdims=True) + np.float32(1e-6)))
def control(x, m, b, nm):
    g = np.concatenate([rms(x), rms(m)], -1) @ rows(f"blk.{b}.loop_{nm}_ctrl_down.weight").T
    f = np.tanh(g @ rows(f"blk.{b}.loop_{nm}_ctrl_forget.weight").T); a = np.tanh(g @ rows(f"blk.{b}.loop_{nm}_ctrl_gain.weight").T)
    return x - f * x + a * m

class AppState:                                         # one layer application's state: K/V history and the conv input histories
    def __init__(s, kvh, hd):
        s.k = np.zeros((0, kvh, hd), np.float32); s.v = np.zeros((0, kvh, hd), np.float32)
        s.kin = s.vin = s.ain = s.fin = None
def conv_hist(st, attr, x):                             # x [T,C] new pre-conv inputs -> window source [3+T, C]
    h = getattr(st, attr)
    if h is None: h = np.zeros((NCONV - 1, x.shape[1]), np.float32)
    h = np.concatenate([h, x], 0); setattr(st, attr, h[-(NCONV - 1):]); return h
def static_conv(st, attr, x, w):                        # w [C,4]: tap 3 = current token (llama.cpp / conv1d layout)
    h = conv_hist(st, attr, x); T = len(x); o = np.zeros_like(x)
    for j in range(NCONV): o += h[NCONV - 1 - j:NCONV - 1 - j + T] * w[:, NCONV - 1 - j if not args.tapflip else j]
    return (x + o) / np.float32(math.sqrt(NCONV + 1))
def dyn_conv(st, attr, x, xin, w, proj, kvh, hd):
    h = conv_hist(st, attr, x); T = len(x); o = np.zeros_like(x)
    dyn = (xin @ proj.T).reshape(T, kvh, NCONV)
    for j in range(NCONV):
        jd = NCONV - 1 - j if args.dynflip else j
        tap = w[:, NCONV - 1 - j].reshape(kvh, hd)[None] + dyn[:, :, jd:jd + 1]
        o += h[NCONV - 1 - j:NCONV - 1 - j + T] * tap.reshape(T, -1)
    return (x + o) / np.float32(math.sqrt(2 * NCONV + 1))

LASTATT = {}     # the last attention() call's intermediates (--dumpatt), in call order
def attention(l, st, p0, xq, xk, xv):
    b = f"blk.{l}."; T = len(xq); H, KVh = NH[l], NKV[l]; glob = not SWA[l]
    LASTATT.clear()
    q = (xq @ rows(b + "attn_q.weight").T).reshape(T, H, HD)
    k = xk @ rows(b + "attn_k.weight").T; v = xv @ rows(b + "attn_v.weight").T
    if glob:
        k = dyn_conv(st, "kin", k, xk, rows(b + "attn_k_conv.weight"), rows(b + "attn_k_conv_proj.weight"), KVh, HD)
        v = dyn_conv(st, "vin", v, xv, rows(b + "attn_v_conv.weight"), rows(b + "attn_v_conv_proj.weight"), KVh, HD)
    else:
        k = static_conv(st, "kin", k, rows(b + "attn_k_conv.weight")); v = static_conv(st, "vin", v, rows(b + "attn_v_conv.weight"))
    k = clip(k.reshape(T, KVh, HD), QKC); v = rms(v.reshape(T, KVh, HD))
    q = clip(q * rows(b + "attn_q_clip.weight"), QKC)
    r = (xq @ rows(b + "attn_rel.weight").T).reshape(T, H, DR)
    r = clip(r * rows(b + "attn_rel_clip.weight"), RC)
    pos = np.arange(p0, p0 + T)
    if glob:
        tau = (1 + ALPHA * np.log(np.maximum((pos + 1).astype(np.float32) / FLOOR, 1.0))).astype(np.float32)
        q = q * tau[:, None, None]; r = r * tau[:, None, None]
    st.k = np.concatenate([st.k, k]); st.v = np.concatenate([st.v, v]); Tk = len(st.k)
    rb = rows(b + "attn_rel_bias.weight"); ext = rb.shape[0]            # [ext, d_rel]
    tab = np.einsum("thr,er->the", r, rb)
    dist = pos[:, None] - np.arange(Tk)[None, :]                         # q - k
    bias = np.take_along_axis(tab, np.broadcast_to(np.clip(dist, 0, ext - 1)[:, None, :], (T, H, Tk)), 2)
    bias = np.where(((dist < 0) | (dist >= ext))[:, None, :], 0.0, bias)
    kk = np.repeat(st.k, H // KVh, 1); vv = np.repeat(st.v, H // KVh, 1)
    s = np.einsum("thd,shd->hts", q, kk) / np.float32(math.sqrt(HD)) + bias.transpose(1, 0, 2)
    vis = (dist >= 0) & ((dist < WIN) if not glob else True)
    s = np.where(vis[None], s, -np.inf)
    sink = (xq @ rows(b + "attn_sink_proj.weight").T).T[:, :, None]      # [H,T,1]
    a = softmax(np.concatenate([s, sink], -1))[..., :-1]
    o = np.einsum("hts,shd->thd", a, vv).reshape(T, H * HD)
    LASTATT.update(dict(in_q=xq, in_k=xk, in_v=xv, q=q, k=k, v=v, rel=r, sink=sink[..., 0].T, gate=xq @ rows(b + "attn_gate.weight").T))
    o = o * sigmoid(xq @ rows(b + "attn_gate.weight").T)
    LASTATT["att"] = o
    return (o @ rows(b + "attn_output.weight").T).astype(np.float32)

def moe(l, h, rec, a):
    b = f"blk.{l}."; T = len(h)
    pr = sigmoid(h @ rows(b + "ffn_gate_inp.weight").T)
    sel = np.argsort(-(pr + vec(b + "exp_probs_b.bias")), axis=1, kind="stable")[:, :TK]       # ties: the lowest id
    w = np.take_along_axis(pr, sel, 1); w = w / (w.sum(1, keepdims=True) + np.float32(1e-20)) * np.float32(SC)
    out = np.zeros((T, D), np.float32)
    ne_gu = F.tensors[b + "ffn_gate_up_exps.weight"]; ne_dn = F.tensors[b + "ffn_down_exps.weight"]
    assert ne_gu[0][1] == 2 * I and ne_gu[0][2] == E and ne_dn[0][1] == D
    for e in np.unique(sel):
        tk, jj = np.where(sel == e)
        gu = rows(b + "ffn_gate_up_exps.weight", int(e) * 2 * I, 2 * I)
        z = h[tk] @ gu.T
        if args.gu == "halves": g_, u_ = z[:, :I], z[:, I:]
        elif args.gu == "swap": g_, u_ = z[:, I:], z[:, :I]
        else: g_, u_ = z[:, 0::2], z[:, 1::2]
        act = np.float32(GB) * np.tanh(g_ / np.float32(GB)) * sigmoid(g_) * np.float32(UB) * np.tanh(u_ / np.float32(UB))
        dn = rows(b + "ffn_down_exps.weight", int(e) * D, D)
        out[tk] += w[tk, jj][:, None] * (act @ dn.T)
    rec[f"app{a:02d}_topk_idx"] = np.sort(sel, 1)
    rec[f"app{a:02d}_pr"] = pr
    rec[f"app{a:02d}_sel"] = sel.copy()
    rec[f"app{a:02d}_w"] = w.copy()
    return out

def run_chunk(ids, p0, states, rec, tag=""):
    T = len(ids)
    emb = np.stack([rows("token_embd.weight", int(i), 1)[0] for i in ids])
    x = rms(emb, vec("token_embd_norm.weight"))
    blocks = np.zeros((T, 0, D), np.float32); done = 0
    snap = {}
    def app(a, l, x, blocks, bank):
        b = f"blk.{l}."; st = states[a]; glob = not SWA[l]; ta = time.time()
        nq = 3 if glob else 1
        if l == 0: ins = [x, x, x]
        else:
            m = mix(np.concatenate([blocks, x[:, None]], 1), rows(b + "attn_res_query.weight").reshape(-1, D))
            ins = [m[:, 0]] * 3 if nq == 1 else [m[:, 0], m[:, 1], m[:, 2]]
        msgs = None
        if bank is not None:
            msgs = mix(np.stack(bank, 1), rows(b + "loop_msg_query.weight"))      # rows q, k, v, ffn
            for i, nm in enumerate(("q", "k", "v")): ins[i] = control(ins[i], msgs[:, i], l, nm)
        if glob: n3 = [rms(ins[i], vec(b + f"attn_{c}_inp_norm.weight")) for i, c in enumerate("qkv")]
        else: n3 = [rms(i_, vec(b + "attn_norm.weight")) for i_ in ins]
        ao = attention(l, st, p0, *n3)
        if args.dumpatt:
            os.makedirs(args.dumpatt, exist_ok=True)
            for k_, v_ in LASTATT.items():
                np.save(f"{args.dumpatt}/{k_}.npy", np.asarray(v_, np.float32))
            np.save(f"{args.dumpatt}/att_o.npy", np.asarray(ao, np.float32))
        ao = static_conv(st, "ain", ao, rows(b + "attn_post_conv.weight"))
        if l % BS == 0: blocks = np.concatenate([blocks, x[:, None]], 1); res = ao
        else: res = x + ao
        h = mix(np.concatenate([blocks, res[:, None]], 1), rows(b + "ffn_res_query.weight").reshape(-1, D))[:, 0]
        if msgs is not None: h = control(h, msgs[:, 3], l, "ffn")
        mo = moe(l, rms(h, vec(b + "ffn_norm.weight")), rec, a)
        out = res + static_conv(st, "fin", mo, rows(b + "ffn_post_conv.weight"))
        if msgs is not None: rec[f"app{a:02d}_messages"] = msgs
        rec[f"app{a:02d}_out"] = out
        if args.dump:
            d = os.path.join(args.dump, f"app{a:02d}"); os.makedirs(d, exist_ok=True)
            for k_, v_ in (("in_q", n3[0]), ("in_k", n3[1]), ("in_v", n3[2]), ("att_post_conv", ao), ("res", res),
                           ("ffn_mix", h), ("moe", mo), ("out", out),
                           ("q", LASTATT["q"]), ("k", LASTATT["k"]), ("v", LASTATT["v"]), ("rel", LASTATT["rel"]),
                           ("sink", LASTATT["sink"]), ("gate", LASTATT["gate"]), ("att", LASTATT["att"]),
                           ("pr", rec[f"app{a:02d}_pr"]), ("sel", rec[f"app{a:02d}_sel"]), ("wt", rec[f"app{a:02d}_w"])):
                np.save(os.path.join(d, k_ + ".npy"), np.asarray(v_, np.float32))
            if msgs is not None: np.save(os.path.join(d, "messages.npy"), msgs)
        log(f"{tag}app {a:2d} layer {l:2d} {'G' if glob else 's'} |out| {np.linalg.norm(out, axis=-1).mean():9.3f}  {time.time()-ta:5.1f}s")
        return out, blocks
    a = 0
    def run(lo, hi, bank_src=None):
        nonlocal x, blocks, a
        for l in range(lo, hi):
            if a >= len(sched): return
            bank = None if bank_src is None else bank_src
            x, blocks = app(a, l, x, blocks, bank); a += 1
    run(0, LS); x0, b0 = x, blocks
    run(LS, LE)
    for ps in range(1, NP):
        bank = [blocks[:, i] for i in range(b0.shape[1] + 1, blocks.shape[1])] + [x]
        x, blocks = x0, b0
        run(LS, LE, bank)
    run(LE, L)
    if a < NA: return None
    fm = mix(np.concatenate([blocks, x[:, None]], 1), vec("output_res_query.weight").reshape(-1, D))[:, 0]
    return rms(fm, vec("output_norm.weight"))

ids = [int(t) for t in args.ids.split(",")]
states = [AppState(NKV[l], HD) for l, _ in [(l, 0) for l, _ in sched]]
rec = {}; hs = []
# the bank is a per-chunk object: with the loop passes it must use the blocks pushed in the previous pass; run_chunk handles it per call
first = args.split or len(ids)
chunks = [ids[:first]] + [[t] for t in ids[first:]]
p0 = 0; allrec = []
for ci, ch in enumerate(chunks):
    rec = {}
    hs.append(run_chunk(ch, p0, states, rec, tag=f"c{ci} ")); allrec.append(rec); p0 += len(ch)
if hs[0] is None: log("partial run (--maxapps)"); sys.exit(0)
hfin = np.concatenate(hs, 0)
# logits: stream output.weight (rows beyond the unpadded vocabulary are dropped)
lg = np.empty((len(ids), VU), np.float32)
for s in range(0, VU, 8192):
    m = min(8192, VU - s); lg[:, s:s + m] = hfin @ rows("output.weight", s, m).T
lg = SOFTCAP * np.tanh(lg / np.float32(SOFTCAP))
np.save(f"{args.out}/logits.npy", lg)
napp = len(sched)
aout = np.stack([np.concatenate([r[f"app{a:02d}_out"] for r in allrec], 0) for a in range(napp)])
np.save(f"{args.out}/app_out.npy", aout); np.save(f"{args.out}/app_norms.npy", np.linalg.norm(aout, axis=-1))
# top-10 of the last position, tokens decoded (gpt2 byte-level)
toks = F.kv["tokenizer.ggml.tokens"]
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b_ in range(256):
    if b_ not in bs: bs.append(b_); cs.append(256 + n); n += 1
u2b = {chr(c): b_ for b_, c in zip(bs, cs)}
def dec(t):
    s = t.decode("utf-8", "replace") if isinstance(t, bytes) else t
    try: return bytes(u2b[c] for c in s).decode("utf-8", "replace")
    except KeyError: return s
with open(f"{args.out}/top10.txt", "w") as f:
    for pi in range(len(ids)):
        top = np.argsort(-lg[pi])[:10]
        line = f"pos {pi} (id {ids[pi]}): " + "  ".join(f"{int(t)}:{dec(toks[int(t)])!r}:{lg[pi, t]:.2f}" for t in top)
        f.write(line + "\n")
print(open(f"{args.out}/top10.txt").read())
log("done; peak RSS MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)

if args.ref:
    R = np.load(args.ref); worst = 0.0
    refids = R["input_ids"]
    assert list(refids[:len(ids)]) == ids, "ids differ from the reference prompt"
    for a in range(napp):
        mine = np.concatenate([r[f"app{a:02d}_out"] for r in allrec], 0); ref = R[f"app{a:02d}_out"][:len(ids)]
        e = np.abs(mine - ref).max() / (np.abs(ref).max() + 1e-9); worst = max(worst, e)
        if e > 1e-3: print("MISMATCH out", a, e)
        if f"app{a:02d}_messages" in R.files:
            mm = np.concatenate([r[f"app{a:02d}_messages"] for r in allrec], 0)
            em = np.abs(mm - R[f"app{a:02d}_messages"][:len(ids)]).max() / (np.abs(R[f"app{a:02d}_messages"]).max() + 1e-9)
            if em > 1e-3: print("MISMATCH messages", a, em)
        ti = np.concatenate([r[f"app{a:02d}_topk_idx"] for r in allrec], 0)
        if not np.array_equal(ti, R[f"app{a:02d}_topk_idx"][:len(ids)]): print("MISMATCH topk", a)
    ref = R["logits"][:len(ids)]
    cos = (lg * ref).sum(-1) / (np.linalg.norm(lg, axis=-1) * np.linalg.norm(ref, axis=-1))
    print(f"worst relative max-error of app outputs {worst:.2e}; logits max|diff| {np.abs(lg-ref).max():.2e}, min cos {cos.min():.8f}, top1 equal {(lg.argmax(-1)==ref.argmax(-1)).all()}")
