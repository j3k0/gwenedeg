"""Independent forward of the tiny model written from PLAN-INKLING.md section 1.2 (not from the HF modeling code),
checked against ref.npz (HF). usage: venv/bin/python -I plan_ref.py TINYDIR
Weights are read by their HF state_dict names; semantics (tap order etc.) come from the plan + the corrections in report-hf.md."""
import json, math, os, sys
MUT = os.environ.get('MUT', '')      # negative controls: each mutation breaks one plan assumption and must change the logits
import numpy as np, torch
from safetensors.torch import load_file

d = sys.argv[1]
W = load_file(f"{d}/tiny.safetensors"); R = np.load(f"{d}/ref.npz")
C = json.load(open(f"{d}/tiny_cfg_kwargs.json"))["CFG_kwargs"]
D, L, H, KV, HD = C["hidden_size"], C["num_hidden_layers"], C["num_attention_heads"], C["num_key_value_heads"], C["head_dim"]
DR, EXT, WIN = C["d_rel"], C["rel_extent"], C["sliding_window_size"]
LS, LE, NP = C["loop_layer_index_start"], C["loop_layer_index_end"], C["loop_num_passes"]
BS, TOPK, SC, I = C["n_layers_per_attn_res_block"], C["num_experts_per_tok"], C["route_scale"], C["moe_intermediate_size"]
glob = [t == "hybrid" for t in C["layer_types"]]
ids = torch.from_numpy(R["input_ids"]); T = len(ids); pos = torch.arange(T)
g = lambda n: W[n]

def rms(x, w=None, eps=1e-6):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w
def mix(states, q):                       # states [T,S,D], q [nq,D] -> [T,nq,D]
    n = rms(states)
    p = torch.softmax(torch.einsum("qd,tsd->tqs", q, n) / math.sqrt(D), -1)
    return torch.einsum("tqs,tsd->tqd", p, n)
def control(x, m, p):                     # p = prefix of the 4 weights
    gate = torch.cat([rms(x), rms(m)], -1) @ g(p + "down_proj.weight").T
    f = torch.tanh(gate @ g(p + "forget_gate_proj.weight").T); a = torch.tanh(gate @ g(p + "message_gate_proj.weight").T)
    return x - f * x + a * m
def clip(x, thr): return x * (thr / (x.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)
def tau(): return 1 + C["log_scaling_alpha"] * torch.log(((pos + 1).float() / C["log_scaling_n_floor"]).clamp(min=1.0))
def static_conv(x, w):                    # x [T,C], w [C,1,4] (conv1d layout: index 3 = the current token)
    o = torch.zeros_like(x)
    for j in range(4):
        sh = torch.cat([torch.zeros(j, x.shape[1]), x[: T - j]], 0)
        o = o + sh * w[:, 0, 3 - j if MUT != 'tap_flip' else j]
    return (x + o) / math.sqrt(5)
def dyn_conv(x, xin, static, proj):       # static [4,C] (index = lag, 0 = current), proj [KV*4, D]
    dyn = (xin @ proj.T).view(T, KV, 4)
    o = torch.zeros_like(x)
    for j in range(4):
        sh = torch.cat([torch.zeros(j, x.shape[1]), x[: T - j]], 0)
        tap = static[j].view(KV, HD) + dyn[:, :, j:j + 1]                # [T,KV,HD] by broadcast of the per-head tap
        o = o + sh * tap.reshape(T, -1)
    return (x + o) / 3.0

def attention(l, xq, xk, xv):
    p = f"model.layers.{l}.self_attn."; gl = glob[l]
    q = (xq @ g(p + "q_proj.linear.weight").T).view(T, H, HD)
    k = (xk @ g(p + "k_proj.linear.weight").T); v = (xv @ g(p + "v_proj.linear.weight").T)
    if gl:
        k = dyn_conv(k, xk, g(p + "k_proj.sconv.static_weight"), g(p + "k_proj.sconv.weight_proj.weight"))
        v = dyn_conv(v, xv, g(p + "v_proj.sconv.static_weight"), g(p + "v_proj.sconv.weight_proj.weight"))
    else:
        k = static_conv(k, g(p + "k_proj.sconv.conv1d.weight")); v = static_conv(v, g(p + "v_proj.sconv.conv1d.weight"))
    k = clip(k.view(T, KV, HD), C["qk_l2_clip_threshold"]); v = rms(v.view(T, KV, HD))
    q = clip(q * g(p + "q_proj.norm.scale"), C["qk_l2_clip_threshold"])
    r = (xq @ g(p + "relative_position_bias.linear.weight").T).view(T, H, DR)
    r = clip(r * g(p + "relative_position_bias.norm.scale"), C["rel_l2_clip_threshold"])
    if gl and MUT != "no_tau": q = q * tau()[:, None, None]; r = r * tau()[:, None, None]
    ext = EXT if gl else WIN
    tab = torch.einsum("thr,re->the", r, g(p + "relative_position_bias.proj"))          # [T,H,ext]
    dist = pos[:, None] - pos[None, :]                                                   # q - k
    bias = tab.gather(-1, dist.clamp(0, ext - 1)[:, None, :].expand(T, H, T))
    bias = bias.masked_fill(((dist < 0) | ((dist >= ext) if MUT != "bias_clamp" else False))[:, None, :], 0.0)
    kk = k.repeat_interleave(H // KV, 1); vv = v.repeat_interleave(H // KV, 1)
    s = torch.einsum("thd,shd->hts", q, kk) / math.sqrt(HD) + bias.permute(1, 0, 2)
    vis = (dist >= 0) & ((dist < WIN + (MUT == 'win+1')) if not gl else torch.ones_like(dist, dtype=torch.bool))
    s = s.masked_fill(~vis[None], -float("inf"))
    sink = (xq @ g(p + "sink_proj.weight").T).T[:, :, None]                              # [H,T,1]
    a = torch.softmax(torch.cat([s, sink], -1), -1)[..., :-1]
    o = torch.einsum("hts,shd->thd", a, vv).reshape(T, H * HD)
    o = o * torch.sigmoid(xq @ g(p + "o_proj.gate_proj.weight").T)
    return o @ g(p + "o_proj.linear.weight").T

def moe(l, h):
    p = f"model.layers.{l}.mlp."
    pr = torch.sigmoid(h @ g(p + "gate.weight").T)
    sel = torch.topk(pr + (0 if MUT == 'sel_unbiased' else g(p + "gate.e_score_correction_bias")), TOPK, -1).indices
    w = pr.gather(1, sel); w = w / (w.sum(-1, keepdim=True) + 1e-20) * SC if MUT != 'no_norm' else w * SC
    gu, dn = g(p + "experts.gate_up_proj"), g(p + "experts.down_proj")
    out = torch.zeros_like(h)
    for t in range(T):
        for j in range(TOPK):
            e = sel[t, j]; z = gu[e] @ h[t]; gt, up = (z[:I], z[I:]) if MUT != 'gateup_swap' else (z[I:], z[:I])
            hh = 4 * torch.tanh(gt / 4) * torch.sigmoid(gt) * 25 * torch.tanh(up / 25)
            out[t] += w[t, j] * (dn[e] @ hh)
    return out, sel, w

rec = {}
def layer(a, l, x, blocks, msgs):
    p = f"model.layers.{l}."
    nq = 3 if glob[l] else 1
    if l == 0: ins = [x] * 3
    else:
        m = mix(torch.cat([blocks, x[:, None]], 1), g(p + "attention_input.query").view(-1, D))
        rec[f"app{a:02d}_attn_mix"] = m
        ins = [m[:, 0]] * 3 if nq == 1 else [m[:, 0], m[:, 1], m[:, 2]]
    if msgs is not None:
        for i, n in enumerate(["q", "k", "v"]): ins[i] = control(ins[i], msgs[:, i], p + f"{n}_message_gate.")
    if glob[l]: nq_, nk_, nv_ = [rms(ins[i], g(p + n + "_input_layernorm.weight")) for i, n in enumerate("qkv")]
    else: nq_, nk_, nv_ = [rms(i_, g(p + "input_layernorm.weight")) for i_ in ins]
    ao = static_conv(attention(l, nq_, nk_, nv_), g(p + "post_attention_convolution.conv1d.weight"))
    if l % BS == 0: blocks = torch.cat([blocks, x[:, None]], 1); res = ao
    else: res = x + ao
    h = mix(torch.cat([blocks, res[:, None]], 1), g(p + "mlp_input.query").view(1, D))[:, 0]
    rec[f"app{a:02d}_ffn_mix"] = h[:, None]
    if msgs is not None: h = control(h, msgs[:, 3], p + "mlp_message_gate.")
    mo, sel, w = moe(l, rms(h, g(p + "post_attention_layernorm.weight")))
    rec[f"app{a:02d}_topk"] = (sel, w)
    return res + static_conv(mo, g(p + "post_mlp_convolution.conv1d.weight")), blocks

with torch.no_grad():
    x = rms(g("model.embed_tokens.weight")[ids], g("model.embed_tokens.embed_norm.weight"))
    blocks = torch.zeros(T, 0, D); a = 0
    def run(lo, hi, bank=None):
        global x, blocks, a
        for l in range(lo, hi):
            msgs = None
            if bank is not None:
                msgs = mix(torch.stack(bank[0] + [bank[1]], 1), g("model.message_input.query")[l - LS])   # [T,4,D] order q,k,v,ffn
                if MUT == "msg_order": msgs = msgs[:, [0, 3, 1, 2]]
            nx, blocks = layer(a, l, x, blocks, msgs)
            rec[f"app{a:02d}_out"] = nx; 
            if msgs is not None: rec[f"app{a:02d}_messages"] = msgs
            x = nx; a += 1
    run(0, LS)
    x0, b0 = x, blocks
    run(LS, LE)
    for ps in range(1, NP):
        # bank: the blocks pushed during the previous pass except the first one (the loop start's), then its output
        prev_blocks = [blocks[:, i] for i in range(b0.shape[1] + (0 if MUT == 'bank_all' else 1), blocks.shape[1])]
        prev_out = x
        x, blocks = (x0, b0) if MUT != 'pass_continue' else (x, blocks)
        run(LS, LE, (prev_blocks, prev_out))
    run(LE, L)
    fm = mix(torch.cat([blocks, x[:, None]], 1), g("model.final_input.query").view(1, D))[:, 0]
    z = rms(fm, g("model.norm.weight")) @ g("lm_head.weight").T
    logits = 30 * torch.tanh(z / 30)

print("applications:", a)
worst = 0
for k in sorted(rec):
    if k.endswith("_topk"):
        sel, w = rec[k]; o = torch.argsort(sel, -1)
        ok = np.array_equal(sel.gather(1, o).numpy(), R[k.replace("_topk", "_topk_idx")])
        dw = np.abs(w.gather(1, o).numpy() - R[k.replace("_topk", "_topk_w")]).max()
        if not ok or dw > 1e-4: print("MISMATCH", k, ok, dw)
        continue
    if k not in R.files: print("no HF record for", k); continue
    ref = R[k]; mine = rec[k].numpy()
    ref = ref.reshape(mine.shape) if ref.size == mine.size else ref
    e = np.abs(mine - ref).max() / (np.abs(ref).max() + 1e-9); worst = max(worst, e)
    if e > 1e-4: print("MISMATCH", k, e)
lg = logits.numpy(); ref = R["logits"]
cos = (lg * ref).sum(-1) / (np.linalg.norm(lg, axis=-1) * np.linalg.norm(ref, axis=-1))
print(f"worst relative max-error over intermediates: {worst:.2e}")
print(f"logits: max|diff| {np.abs(lg - ref).max():.2e}  min cos {cos.min():.8f}  top1 equal {(lg.argmax(-1) == ref.argmax(-1)).all()}")
