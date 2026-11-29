"""The tiny Inkling-2 chat fixture (build/ink_ref/tiny-chat.gguf): the tiny inkling2_loop model's weights
with a vocabulary that has Inkling-2's real special tokens, tiny, so the chat paths (serve, `gwenedeg -m
chat`) can run end to end on this machine.

Base: tiny-out/tiny.gguf (report-np.md's HF-verified tiny model, F32) -- its hyperparameters and tensors are
copied; token_embd.weight / output.weight are re-made for the new vocabulary; the Inkling vocabulary of the
real model (60 special tokens at their real ids 199998..200057) is RE-MAPPED to the end of the new one, so
the ids of the specials (message / content tokens, eos) stay in the same relative order:
  0..255      the GPT-2 byte alphabet (as normal tokens; any text / JSON round-trips),
  3740..3799  the 60 special tokens (eos <|content_model_end_sampling|> = 3748, the pad <|endoftext|> 3741)
  3800..4095  empty type-5 fillers
vocab_size 4096, vocab_size_unpadded 3800 (the specials are samplable), no merges (the inkling2 tokenizer
builds without them; unencodable chunks fall back to token 0 -- fixture-only, see the loader report).
Everything is stdlib: the GGUF is parsed and written here, the weights are seeded gaussian noise.
NOT a tokenizer reference: with only the 256 byte tokens a text's ids are its bytes (tests/ink_tok_check.py
must be run on the real-vocabulary fixture or the real file; this one's ids do not match HF's by design).

Usage: python3 -I tests/ink_chat_make_model.py TINYGGUF OUT.gguf
"""
import struct, sys, random

# the 60 special tokens of the real Inkling-2-Mini vocabulary (ids 199998..200057, gguf_tok.pkl), in id order
_ETX = "<|" + "e" + "n" + "d" + "o" + "f" + "t" + "e" + "x" + "t" + "|>"
_SPECIAL = { 0: "<|unused|>", 1: _ETX, 2: "<|message_user|>", 3: "<|message_model|>", 4: "<|message_system|>",
             5: "<|message_tool|>", 6: "<|content_text|>", 7: "<|content_image|>", 8: "<|content_model_end_sampling|>",
             10: "<|content_thinking|>", 12: "<|end_message|>", 24: "<|content_tool_error|>", 26: "<|content_xml|>",
             30: "<|begin_of_text|>", 51: "<|content_invoke_tool_json|>", 59: "<|content_invoke_tool_text|>" }
SPECIALS = [_SPECIAL.get(k, "<|unused_%d|>" % (200000 + k)) for k in range(60)]
N_NORMAL, V, UNPADDED = 256, 4096, 3800
SPECIAL_BASE = 3740
# ids 0..255: the byte alphabet in GPT-2 byte-unicode form (gpt2_decode turns them into raw bytes), so any
# text / JSON payload round-trips through tokenization exactly
EOS = SPECIAL_BASE + 8
PAD = SPECIAL_BASE + 1

GV_U8, GV_I8, GV_U16, GV_I16, GV_U32, GV_I32, GV_F32, GV_BOOL, GV_STR, GV_ARR, GV_U64, GV_I64, GV_F64 = range(13)
_SC = {GV_U8: "B", GV_I8: "b", GV_U16: "H", GV_I16: "h", GV_U32: "I", GV_I32: "i", GV_F32: "f", GV_BOOL: "B",
       GV_U64: "Q", GV_I64: "q", GV_F64: "d"}


gv_rd = None


def parse_gguf(path):
    data = open(path, "rb").read()
    pos = 0

    def rd(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return v[0] if len(v) == 1 else v

    def rstr():
        nonlocal pos
        n = rd("Q")
        s = data[pos:pos + n]
        pos += n
        return s

    assert rd("4s") == b"GGUF", "not a GGUF file"
    ver, nt, nk = rd("I"), rd("Q"), rd("Q")
    kv = []  # (key, type, value) in file order
    for _ in range(nk):
        k = rstr().decode()
        t = rd("I")
        if t == GV_STR:
            kv.append((k, t, rstr()))
        elif t == GV_ARR:
            et, n = rd("I"), rd("Q")
            vals = [rstr() if et == GV_STR else (rd_arr(et) if et == GV_ARR else rd(_SC[et])) for _ in range(n)]
            kv.append((k, t, (et, vals)))
        else:
            kv.append((k, t, rd(_SC[t])))
    pos += (-pos) % rd("I") if False else 0
    align = 32
    # (general.alignment would sit among the keys; the tiny file keeps the default)
    tensors = []
    for _ in range(nt):
        name = rstr().decode()
        nd = rd("I")
        ne = rd(f"{nd}Q")
        ne = ne if isinstance(ne, tuple) else (ne,)
        typ, off = rd("IQ")
        tensors.append((name, ne, typ, off))
    data_off = pos + (-pos) % align
    globals()["gv_rd"] = rd
    return kv, tensors, data_off, data


def rd_arr(et):
    # (a nested array: copied through with its raw value skipped -- none of the keys the fixture keeps)
    n = gv_rd("Q")
    for _ in range(n):
        if et == GV_STR:
            rstr()
        elif et == GV_ARR:
            rd_arr(gv_rd("I"))
        else:
            gv_rd(_SC[et])
    return None


def str_raw(s):
    b = s.encode() if isinstance(s, str) else s
    return struct.pack("<IQ", GV_STR, len(b)) + b


def arr_raw(enum, items):
    if enum == GV_STR:
        out = [struct.pack("<IIQ", GV_ARR, GV_STR, len(items))]
        for s in items:
            out.append(struct.pack("<Q", len(s)) + (s.encode() if isinstance(s, str) else s))
        return b"".join(out)
    return struct.pack("<IIQ", GV_ARR, enum, len(items)) + b"".join(struct.pack(_SC[enum], v) for v in items)


def scal_raw(t, v):
    if t == GV_STR:
        return str_raw(v)
    if t == GV_ARR:
        et, vals = v
        return arr_raw(et, vals)
    return struct.pack("<I", t) + struct.pack(_SC[t], v)


def bytes_unicode():
    # GPT-2's byte-to-unicode table (tokenizers' / tiktoken's): every byte -> a printable codepoint; the list is
    # indexed BY BYTE (token id b is the byte b's form), so a text's ids are its bytes
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    form = [b""] * 256
    for i in range(256):
        form[bs[i]] = chr(cs[i]).encode("utf-8")
    return form


def tensor_bytes(ne, typ, data_off, data):
    # the raw block of one tensor (F32 / BF16 / F16 only in the tiny file): its row stride x rows
    per = {0: 8, 1: 8, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 24: 2, 26: 1, 28: 4, 30: 2}.get(typ)
    if per is None:
        raise SystemExit(f"fixture builder: tensor type {typ} not handled (expected F32 / BF16 rows)")
    ncols = ne[0]
    nrows = 1
    for d in ne[1:]:
        nrows *= d
    return data[data_off:data_off + per * ncols * nrows]


def main():
    tiny_path, out_path = sys.argv[1], sys.argv[2]
    kv, tensors, data_off, data = parse_gguf(tiny_path)
    dim = None
    tok_embd = out_w = None
    for name, ne, typ, off in tensors:
        if name == "token_embd.weight":
            tok_embd, dim = (name, ne, typ, off), ne[0]
        if name == "output.weight":
            out_w = (name, ne, typ, off)
    if not tok_embd or not out_w:
        raise SystemExit("fixture builder: token_embd.weight / output.weight not found")

    # the keys: keep, override the vocabulary, replace the tokenizer
    overrides = {("inkling2_loop.vocab_size", GV_U32): V, ("inkling2_loop.vocab_size_unpadded", GV_U32): UNPADDED}
    nkv = []
    for k, t, v in kv:
        if k.startswith("tokenizer.ggml"):
            continue
        if (k, GV_U32) in overrides:
            nkv.append((k, scal_raw(GV_U32, overrides[(k, GV_U32)])))
            continue
        nkv.append((k, scal_raw(t, v)))
    nkv.append(("general.name", str_raw("tiny random inkling2_loop (chat fixture)")))
    rng = random.Random(20261129)
    btok = bytes_unicode()
    tokens = list(btok) + [""] * (SPECIAL_BASE - len(btok)) + SPECIALS  # (the specials at 3740..3799)
    tokens += [""] * (V - len(tokens))  # type-5 fillers
    assert len(tokens) == V and len(tokens[SPECIAL_BASE:SPECIAL_BASE + len(SPECIALS)]) == 60
    types = [1] * len(btok) + [5] * (SPECIAL_BASE - len(btok)) + [4] * len(SPECIALS) + [5] * (V - SPECIAL_BASE - len(SPECIALS))
    nkv += [
        ("tokenizer.ggml.model", str_raw("gpt2")),
        ("tokenizer.ggml.pre", str_raw("inkling2")),
        ("tokenizer.ggml.tokens", arr_raw(GV_STR, tokens)),
        ("tokenizer.ggml.token_type", arr_raw(GV_I32, types)),
        ("tokenizer.ggml.eos_token_id", scal_raw(GV_U32, EOS)),
        ("tokenizer.ggml.eot_token_id", scal_raw(GV_U32, EOS)),
        ("tokenizer.ggml.padding_token_id", scal_raw(GV_U32, PAD)),
        ("tokenizer.ggml.add_bos_token", scal_raw(GV_BOOL, 0)),
        ("tokenizer.ggml.add_eos_token", scal_raw(GV_BOOL, 0)),
    ]

    # the tensors: all of the tiny model's as they are, token_embd / output re-made (F32, small random values;
    # the fillers' rows stay in the classifiers but the forward gives their logits -inf past the unpadded size)
    name2idx = {name: i for i, (name, _, _, _) in enumerate(tensors)}
    del name2idx
    new_tensors = []
    made = set()
    for name, ne, typ, off in tensors:
        if name in ("token_embd.weight", "output.weight"):
            made.add(name)
            vals = [rng.gauss(0.0, 0.02) for _ in range(dim * V)]
            blob = struct.pack(f"<{len(vals)}f", *vals)
            new_tensors.append((name, (dim, V), 0, blob))
        else:
            new_tensors.append((name, ne, typ, tensor_bytes(ne, typ, off, data)))
    assert made == {"token_embd.weight", "output.weight"}

    align = 32
    head = [b"GGUF", struct.pack("<IQQ", 3, len(new_tensors), len(nkv))]
    for k, raw in nkv:
        kb = k.encode()
        head.append(struct.pack("<Q", len(kb)) + kb + raw)
    off, offs = 0, []
    for _, _, _, blob in new_tensors:
        offs.append(off)
        off += len(blob)
        off += (-off) % align
    for (name, ne, _, _), o in zip(new_tensors, offs):
        nb = name.encode()
        head.append(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
                    + struct.pack("<IQ", 0, o))  # (the tensor type enum: F32 = 0, not the KV value type)
    h = b"".join(head)
    with open(out_path, "wb") as f:
        f.write(h)
        f.write(b"\0" * ((-len(h)) % align))
        for _, _, _, blob in new_tensors:
            f.write(blob)
            f.write(b"\0" * ((-len(blob)) % align))
    print(f"tiny-chat fixture: {out_path} ({EOS = }, {PAD = }, vocab {V}, unpadded {UNPADDED})")


main()
