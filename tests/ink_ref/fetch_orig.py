"""Fetch the pieces of the ORIGINAL Inkling-2-Mini checkpoint that check_layout.py compares the GGUF against.
HTTP range requests only (a few MB; the weights file is 30+ GB). usage: python3 -I fetch_orig.py OUTDIR
OUTDIR must be a new empty directory (downloads stay in their own directory, per the project rules)."""
import json, os, struct, sys, urllib.request
OUT = sys.argv[1]
U = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/c9d02830/model-00001-of-00001.safetensors"

def rng(a, b):                                          # bytes a..b inclusive
    req = urllib.request.Request(U, headers={"Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req) as r:
        return r.read()

n = struct.unpack("<Q", rng(0, 7))[0]                   # safetensors: 8-byte header length, then the JSON header
h = json.loads(rng(8, 8 + n - 1)); B = 8 + n
print(f"header {n} bytes, {len(h)} tensors")

def get(key, off=0, n=None, tag=None):
    s, e = h[key]["data_offsets"]; n = (e - s) if n is None else n
    a = B + s + off
    f = f"{OUT}/{tag or key}.bin"
    open(f, "wb").write(rng(a, a + n - 1))
    print(f, n)

L = "model.llm.layers."
for k in ["model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries", L + "5.attn.k_sconv.static_w",
          L + "5.attn.v_sconv.static_w", L + "0.attn_sconv.weight", L + "6.attn.k_sconv.weight", L + "9.mlp.gate.bias",
          L + "7.attn.q_l2_clip.scale", L + "5.attn.k_sconv.weight_proj", L + "5.attn_sconv.weight", L + "11.mlp_sconv.weight",
          "model.llm.attn_res.attn_queries.4", "model.llm.attn_res.output_query", L + "9.mlp.experts.w13_weight_amax",
          L + "9.mlp.experts.w13_weight_outer_scale_denominator", L + "9.mlp.gate.weight", L + "7.controllers.k.down_weight"]:
    get(k)
# expert 5 of layer 9: packed weights [2304, 1152] bytes and block scales [2304, 144]
E5 = 5
get(L + "9.mlp.experts.w13_weight", E5 * 2304 * 1152, 2304 * 1152, "L9_w13_e5")
get(L + "9.mlp.experts.w13_weight_scale", E5 * 2304 * 144, 2304 * 144, "L9_w13_scale_e5")
for c in ("attn", "v", "mlp"):
    for w in ("down_weight", "forget_weight", "gain_weight"):
        get(L + f"7.controllers.{c}.{w}")
get(L + "7.controllers.k.forget_weight"); get(L + "7.controllers.k.gain_weight")
