"""Tiny random inkling2_loop (HF transformers 5.24.1, fp32, CPU): weights + logits + per-application intermediates.

usage: venv/bin/python -I tiny.py OUTDIR      (OUTDIR is created; it must not contain this script)
writes OUTDIR/{config.json, tiny.safetensors, ref.npz, summary.txt}
"""
import json, os, sys
import numpy as np
import torch
from safetensors.torch import save_file
from transformers.models.inkling2_loop import modeling_inkling2_loop as M
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

SEED = 20261128
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(SEED)

# ---- config: the exact HF keys (everything not listed keeps the HF default) ----
# INK_TINY_CFG: a JSON object merged over the keys below (tests/ink_fwd_check.py's tiny2: a shape relation the
# default model cannot express, e.g. hidden_size > n_heads * head_dim). The default run and its hashed outputs
# are unchanged (the RNG stream only depends on the shapes).
import json as _json
if os.environ.get("INK_TINY_CFG"):
    CFG_OVR = _json.loads(os.environ["INK_TINY_CFG"])
else:
    CFG_OVR = {}
CFG = dict(
    vocab_size=512, unpadded_vocab_size=500,              # lm_head has 500 rows, the embedding 512
    hidden_size=128, num_hidden_layers=8,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=32,
    sliding_window_size=8,                                # window of sliding layers = their rel_extent
    d_rel=8, rel_extent=12,                               # global layers: bias only for distance < 12
    log_scaling_n_floor=8, log_scaling_alpha=0.1,         # tau > 1 from position 8
    layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid_sliding",
                 "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],   # global: 1, 5, 7
    conv_kernel_size=4,
    moe_intermediate_size=64, n_routed_experts=16, num_experts_per_tok=4, route_scale=8.0,
    qk_l2_clip_threshold=6.0, rel_l2_clip_threshold=3.0,  # low so that some vectors clip, some do not
    n_layers_per_attn_res_block=2,                        # blocks start at layers 0, 2, 4, 6 (loop start/end % 2 == 0)
    mlp_gate_softcap=4.0, mlp_up_softcap=25.0, final_logit_softcapping=30.0,
    scoring_func="sigmoid", rms_norm_eps=1e-6,
    loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3, loop_gate_rank=16,
    max_position_embeddings=4096, pad_token_id=None, bos_token_id=None, eos_token_id=499,
)
CFG.update(CFG_OVR)
cfg = Inkling2LoopTextConfig(**CFG)
cfg._attn_implementation = "eager"
model = M.Inkling2LoopForCausalLM(cfg).float().eval()

# ---- deterministic re-init with non-degenerate magnitudes (HF default std 0.02 / zero queries would be flat) ----
g = torch.Generator().manual_seed(SEED)
def N(shape, std): return torch.randn(shape, generator=g) * std
D = cfg.hidden_size
with torch.no_grad():
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        s = tuple(p.shape)
        if name.endswith("embed_tokens.weight"): v = N(s, 1.0)
        elif name.endswith("norm.weight") or name.endswith("layernorm.weight"): v = 1 + N(s, 0.1)
        elif "experts.gate_up_proj" in name: v = N(s, D ** -0.5)
        elif "experts.down_proj" in name: v = N(s, cfg.moe_intermediate_size ** -0.5)
        elif name.endswith("mlp.gate.weight"): v = N(s, 1.5 * D ** -0.5)
        elif name.endswith(".query"): v = N(s, 1.0)
        elif name.endswith("norm.scale"): v = 1 + N(s, 0.3)
        elif name.endswith("relative_position_bias.proj"): v = N(s, 0.5)
        elif name.endswith("conv1d.weight"): v = N(s, 0.5)
        elif name.endswith("static_weight"): v = N(s, 0.3)
        elif name.endswith("weight_proj.weight"): v = N(s, 0.3 * D ** -0.5)   # dynamic taps: small vs static
        elif name.endswith("forget_gate_proj.weight") or name.endswith("message_gate_proj.weight"): v = N(s, cfg.loop_gate_rank ** -0.5)
        elif name.endswith("k_proj.linear.weight"): v = N(s, 1.6 * s[1] ** -0.5)   # larger K so that the K clip is exercised
        elif name.endswith(".weight") and len(s) == 2: v = N(s, s[1] ** -0.5)      # every other Linear
        else: raise SystemExit(f"unhandled param {name} {s}")
        p.copy_(v)
    for name, b in sorted(model.named_buffers(), key=lambda kv: kv[0]):
        if name.endswith("e_score_correction_bias"): b.copy_(N(tuple(b.shape), 0.3))
        else: print("buffer left as is:", name, tuple(b.shape))

# ---- hooks: record per layer application ----
rec = {}
state = {"app": -1}
def put(key, t):
    if isinstance(t, (tuple, list)): t = torch.stack(list(t), dim=-2)
    rec[key] = t.detach().float().squeeze(0).numpy().copy()

def layer_pre(mod, args, kwargs):
    state["app"] += 1
    a = state["app"]
    rec[f"app{a:02d}_phys"] = np.array(mod.self_attn.layer_idx)
    put(f"app{a:02d}_in", args[0]); put(f"app{a:02d}_blocks_in", args[1])
    if len(args) > 2 and args[2] is not None: put(f"app{a:02d}_messages", args[2])   # [T, 4, D]: q, k, v, ffn
def layer_post(mod, args, kwargs, out): put(f"app{state['app']:02d}_out", out)
def sub_hook(tag):
    def h(mod, args, out):
        put(f"app{state['app']:02d}_{tag}", out[0] if tag == "attn_o" else out)
    return h
def router_hook(mod, args, out):
    logits, w, idx = out
    order = idx.argsort(-1)
    a = f"app{state['app']:02d}"
    put(f"{a}_router_logits", logits)
    rec[f"{a}_topk_idx"] = idx.gather(1, order).numpy().astype(np.int64).copy()      # sorted by expert id
    rec[f"{a}_topk_w"] = w.gather(1, order).detach().numpy().copy()                  # weights x route_scale
tm = model.model
for l in tm.layers:
    l.register_forward_pre_hook(layer_pre, with_kwargs=True)
    l.register_forward_hook(layer_post, with_kwargs=True)
    if l.attention_input is not None: l.attention_input.register_forward_hook(sub_hook("attn_mix"))   # [T, nq(1|3), D]
    l.mlp_input.register_forward_hook(sub_hook("ffn_mix"))                                            # [T, 1, D]
    l.self_attn.register_forward_hook(sub_hook("attn_o"))        # after o_proj, before the post-attention conv
    l.post_attention_convolution.register_forward_hook(sub_hook("attn_post_conv"))
    l.mlp.register_forward_hook(sub_hook("moe_out"))             # before the post-mlp conv
    l.mlp.gate.register_forward_hook(router_hook)
    l.post_mlp_convolution.register_forward_hook(sub_hook("ffn_post_conv"))
tm.embed_tokens.register_forward_hook(lambda m, a, o: put("embed", o))
tm.final_input.register_forward_hook(lambda m, a, o: put("final_mix", o))
tm.norm.register_forward_hook(lambda m, a, o: put("final_normed", o))

# clip statistics (are the clips exercised?)
clipstat = {}
def clip_pre(tag, scaled):
    def h(mod, args):
        x = args[0].float()
        if scaled: x = x * mod.scale.float()
        n = torch.linalg.vector_norm(x, dim=-1)
        thr = mod.threshold if hasattr(mod, "threshold") else mod.l2_clip.threshold
        clipstat.setdefault(tag, []).append((n > thr).float().mean().item())
    return h
for i, l in enumerate(tm.layers):
    a = l.self_attn
    a.q_proj.norm.register_forward_pre_hook(clip_pre(f"q{i}", True))
    a.k_proj.norm.register_forward_pre_hook(clip_pre(f"k{i}", False))
    a.relative_position_bias.norm.register_forward_pre_hook(clip_pre(f"rel{i}", True))

# ---- run ----
T = 24
rng = np.random.RandomState(SEED)
ids = rng.randint(0, 500, size=(1, T)).astype(np.int64)
ids_t = torch.from_numpy(ids)
with torch.no_grad():
    out = model(input_ids=ids_t, use_cache=False)
logits = out.logits.squeeze(0).numpy().copy()
napps = state["app"] + 1
assert napps == cfg.total_num_hidden_layers == 16, napps

# message_input outputs (the 4 messages per loop layer and pass): recorded as app{n}_messages already (layer input arg)
# prefill + one-token decode with the HF cache, as a consistency check of the per-application state handling
cache_diff = None
try:
    from transformers import DynamicCache
    saved = dict(rec); state["app"] = -1
    with torch.no_grad():
        cache = DynamicCache(config=cfg)
        o1 = model(input_ids=ids_t[:, :16], cache=cache, use_cache=True)
        rows = [o1.logits[0].numpy()]
        for t in range(16, T):
            o = model(input_ids=ids_t[:, t:t + 1], cache=cache, use_cache=True)
            rows.append(o.logits[0].numpy())
    inc = np.concatenate(rows, 0)
    cache_diff = float(np.abs(inc - logits).max())
    rec.clear(); rec.update(saved)
    np.save(os.path.join(OUT, "logits_prefill16_decode8.npy"), inc)
except Exception as e:
    cache_diff = f"FAILED: {type(e).__name__}: {e}"

# ---- save ----
sd = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
save_file(sd, os.path.join(OUT, "tiny.safetensors"))
cfg.save_pretrained(OUT)
json.dump({"CFG_kwargs": CFG, "seed": SEED, "T": T}, open(os.path.join(OUT, "tiny_cfg_kwargs.json"), "w"), indent=1)
np.savez(os.path.join(OUT, "ref.npz"), input_ids=ids[0], logits=logits, **rec)
with open(os.path.join(OUT, "summary.txt"), "w") as f:
    f.write(f"applications: {napps}\nlogits {logits.shape} mean {logits.mean():.4f} std {logits.std():.4f} absmax {np.abs(logits).max():.3f}\n")
    f.write(f"argmax per position: {logits.argmax(-1).tolist()}\n")
    f.write(f"cache path (prefill 16 + 8 decode steps) max|diff| vs full forward: {cache_diff}\n")
    f.write("clip fraction (vectors above threshold), mean over calls:\n")
    for k, v in sorted(clipstat.items()): f.write(f"  {k}: {np.mean(v):.3f}\n")
    f.write("state_dict keys:\n" + "\n".join(f"  {k} {tuple(v.shape)}" for k, v in sd.items()) + "\n")
print(open(os.path.join(OUT, "summary.txt")).read())
