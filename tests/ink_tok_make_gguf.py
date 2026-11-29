"""Tokenizer-only GGUF (arch qwen3, no tensor data) from the Inkling GGUF's tokenizer metadata (gguf_tok.pkl).
usage (needs numpy, e.g. a venv): ink_tok_make_gguf.py FORK_DIR GGUF_TOK_PKL OUT.gguf"""
import sys, pickle, struct
sys.path.insert(0, sys.argv[1] + "/tests")
import ggufmini as G
g = pickle.load(open(sys.argv[2], "rb"))
kvs = [("general.architecture", G.raw_kv(G.GV_STR, "qwen3"))]
for k, v in [("block_count", 1), ("embedding_length", 64), ("feed_forward_length", 64), ("attention.head_count", 1),
             ("attention.head_count_kv", 1), ("context_length", 4096)]:
    kvs.append(("qwen3." + k, G.raw_kv(G.GV_U32, v)))
kvs.append(("qwen3.rope.freq_base", G.raw_kv(G.GV_F32, 1e6)))
kvs.append(("qwen3.attention.layer_norm_rms_epsilon", G.raw_kv(G.GV_F32, 1e-6)))
kvs.append(("tokenizer.ggml.model", G.raw_kv(G.GV_STR, g["tokenizer.ggml.model"])))
kvs.append(("tokenizer.ggml.pre", G.raw_kv(G.GV_STR, g["tokenizer.ggml.pre"])))
kvs.append(("tokenizer.ggml.tokens", G.raw_kv(G.GV_ARR, g["tokenizer.ggml.tokens"])))
ty = g["tokenizer.ggml.token_type"]
kvs.append(("tokenizer.ggml.token_type", struct.pack("<IIQ", G.GV_ARR, G.GV_I32, len(ty)) + struct.pack(f"<{len(ty)}i", *ty)))
kvs.append(("tokenizer.ggml.merges", G.raw_kv(G.GV_ARR, g["tokenizer.ggml.merges"])))
kvs.append(("tokenizer.ggml.eos_token_id", G.raw_kv(G.GV_U32, g["tokenizer.ggml.eos_token_id"])))
V = 201024  # the Inkling file's vocab_size (embedding rows)
G.write_gguf(sys.argv[3], kvs, [("token_embd.weight", [64, V], 99, None)])
