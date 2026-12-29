/* GGUF reader (llama.cpp's format, versions 2 and 3). Layout (little-endian):
 *   "GGUF", u32 version, u64 n_tensors, u64 n_kv;
 *   n_kv x (string key, u32 value type, value); string = u64 length + bytes (no NUL); array =
 *     u32 element type, u64 count, the elements (no nested arrays here);
 *   n_tensors x (string name, u32 n_dims, u64 ne[n_dims], u32 ggml type, u64 offset);
 *   padding to general.alignment (default 32), then the tensor data, tensor i at data_off + offset.
 * ne[0] is the fastest dimension: a row-major (d, k) matrix has ne = { k, d }.
 * The file is untrusted input: every count, length and offset is checked against the file size
 * (gguf_take, overflow-safe) before use, counts before any allocation, and every tensor's data
 * range when its header is read; errors (gguf_fail) name the file and end the load (LoadErr).
 */
#include "internal.h"
#ifndef _WIN32
#include <sys/mman.h>
#endif

static const uint8_t gv_size[GV_N] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 }; // scalar value bytes

void gguf_fail(const Gguf *g, const char *fmt, const char *arg) {
    // "GGUF <path>: " + fmt with its one %s = arg, then back to rq_model_load
    char m[512];
    snprintf(m, sizeof(m), fmt, arg ? arg : "");
    load_fail(g->err, "GGUF %s: %s", g->path, m);
}

static const uint8_t *gguf_take(const Gguf *g, uint64_t *pos, uint64_t n, const char *what) {
    // n bytes at *pos (advanced past them), all inside the file, else a clean error
    if (*pos > g->size || n > g->size - *pos) gguf_fail(g, "truncated or corrupt (%s runs past the end of the file)", what);
    const uint8_t *p = g->map + *pos;
    *pos += n;
    return p;
}

static uint32_t gguf_u32(const Gguf *g, uint64_t *pos, const char *what) { uint32_t v; memcpy(&v, gguf_take(g, pos, 4, what), 4); return v; }
static uint64_t gguf_u64(const Gguf *g, uint64_t *pos, const char *what) { uint64_t v; memcpy(&v, gguf_take(g, pos, 8, what), 8); return v; }

uint64_t gguf_str(const Gguf *g, uint64_t *pos, const char **s, const char *what) {
    uint64_t n = gguf_u64(g, pos, what);
    *s = (const char *)gguf_take(g, pos, n, what);
    return n;
}

static int gguf_type_bytes(uint32_t type, uint64_t n, uint64_t ne0, uint64_t *bytes) {
    // data size of n elements of a ggml type (rows of ne0, blocks never straddle a row); 0 if the
    // type is unknown here (such a tensor cannot be used) or the shape does not fit its blocks.
    // Block sizes / bytes from ggml.c (type_traits); the k-quants for Step 6b's Q4_K_M
    static const struct { uint32_t type, blk, bytes; } tt[] = {
        { 0, 1, 4 }, { 1, 1, 2 }, { 30, 1, 2 }, { 2, 32, 18 }, { 3, 32, 20 }, { 6, 32, 22 }, { 7, 32, 24 },
        { 8, 32, 34 }, { 10, 256, 84 }, { 11, 256, 110 }, { 12, 256, 144 }, { 13, 256, 176 }, { 14, 256, 210 },
        { 16, 256, 66 }, { 17, 256, 74 }, { 18, 256, 98 }, { 19, 256, 50 }, { 21, 256, 110 }, { 22, 256, 82 },
        { 23, 256, 136 }, { 29, 256, 56 }, { 26, 1, 4 }, { 20, 32, 18 }, { 39, 32, 17 }, { 42, 64, 18 }, // (IQ4_NL, MXFP4, Q2_0)
        // NariQ's TRL1 .. TRL6 (trellis.h; their ids only mean that with trellis.version = 1, model.c): 16 values per 2 bits bytes
        { 44, 16, 2 }, { 45, 16, 4 }, { 46, 16, 6 }, { 47, 16, 8 }, { 48, 16, 10 }, { 49, 16, 12 } }; // (Q2_K and the i-quants: iquants.h; I32)
    for (size_t i = 0; i < sizeof(tt) / sizeof(tt[0]); i++)
        if (tt[i].type == type) {
            if (ne0 % tt[i].blk) return 0;
            *bytes = n / tt[i].blk * tt[i].bytes; // n <= 2^56: no overflow
            return 1;
        }
    return 0;
}

void gguf_parse(Gguf *g) {
    // header, metadata and tensor table of the mapped file g->map (g->size bytes)
    uint64_t pos = 0;
    char what[96];
    if (gguf_u32(g, &pos, "header") != GGUF_MAGIC) gguf_fail(g, "not a GGUF file (bad magic)%s", NULL);
    g->version = gguf_u32(g, &pos, "header");
    if (g->version != 2 && g->version != 3) {
        snprintf(what, sizeof(what), "%u", g->version);
        gguf_fail(g, "unsupported GGUF version %s (need 2 or 3)", what);
    }
    g->n_t = gguf_u64(g, &pos, "header");
    g->n_kv = gguf_u64(g, &pos, "header");
    // every metadata entry takes >= 13 bytes and every tensor entry >= 32: counts the rest of the
    // file cannot hold are corrupt (and must not size an allocation); models have hundreds
    if (g->n_kv > (g->size - pos) / 13 || g->n_t > (g->size - pos) / 32 || g->n_kv > 65536 || g->n_t > 65536)
        gguf_fail(g, "corrupt header (tensor / metadata counts too large)%s", NULL);
    g->kv = calloc(g->n_kv + 1, sizeof(GgufKV));
    g->t = calloc(g->n_t + 1, sizeof(GgufTensor));
    if (!g->kv || !g->t) load_fail(g->err, "malloc failed!");

    g->alignment = 32;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        GgufKV *kv = &g->kv[i];
        snprintf(what, sizeof(what), "metadata entry %llu", (unsigned long long)i);
        kv->key_len = gguf_str(g, &pos, &kv->key, what);
        kv->type = gguf_u32(g, &pos, what);
        kv->n = 1;
        uint32_t et = kv->type;
        if (kv->type == GV_ARR) {
            et = kv->arr_type = gguf_u32(g, &pos, what);
            kv->n = gguf_u64(g, &pos, what);
        }
        if (et >= GV_N || et == GV_ARR) gguf_fail(g, "corrupt metadata (bad value type in %s)", what);
        kv->off = pos;
        if (et == GV_STR) {
            if (kv->n > (g->size - pos) / 8) gguf_fail(g, "truncated or corrupt (%s runs past the end of the file)", what);
            for (uint64_t j = 0; j < kv->n; j++) {
                const char *s;
                gguf_str(g, &pos, &s, what);
            }
        } else {
            if (kv->n > (g->size - pos) / gv_size[et]) gguf_fail(g, "truncated or corrupt (%s runs past the end of the file)", what);
            gguf_take(g, &pos, kv->n * gv_size[et], what);
        }
        if (kv->key_len == 17 && !memcmp(kv->key, "general.alignment", 17)) {
            uint32_t a = 0;
            if (kv->type == GV_U32) memcpy(&a, g->map + kv->off, 4);
            if (a == 0 || a > (1u << 16) || (a & (a - 1))) gguf_fail(g, "bad general.alignment (need a power of two <= 65536, u32)%s", NULL);
            g->alignment = a;
        }
    }

    for (uint64_t i = 0; i < g->n_t; i++) {
        GgufTensor *t = &g->t[i];
        snprintf(what, sizeof(what), "tensor entry %llu", (unsigned long long)i);
        t->name_len = gguf_str(g, &pos, &t->name, what);
        t->n_dims = gguf_u32(g, &pos, what);
        if (t->n_dims < 1 || t->n_dims > 4) gguf_fail(g, "corrupt tensor table (bad dimension count in %s)", what);
        uint64_t n = 1;
        for (uint32_t d = 0; d < 4; d++) {
            t->ne[d] = d < t->n_dims ? gguf_u64(g, &pos, what) : 1;
            if (t->ne[d] == 0 || t->ne[d] > (1ull << 56) / n) gguf_fail(g, "corrupt tensor table (bad shape in %s)", what);
            n *= t->ne[d];
        }
        t->type = gguf_u32(g, &pos, what);
        t->off = gguf_u64(g, &pos, what);
        if (t->type == GGML_Q4T || t->type == GGML_Q3T) {
            if (t->n_dims >= 2 && t->n_dims <= 3 && (t->ne[0] % 64) == 0) {
                uint64_t mt = (t->ne[1] + 15ull) / 16ull;
                uint64_t kt = t->ne[0] / 64ull;
                uint64_t tbytes = (t->type == GGML_Q4T) ? 576ull : 448ull;
                t->size = (64ull + mt * kt * tbytes) * t->ne[2];
            } else {
                t->size = UINT64_MAX;
            }
        } else if (!gguf_type_bytes(t->type, n, t->ne[0], &t->size))
            t->size = UINT64_MAX; // unknown type or shape: unusable (checked if used, gguf_weight)
    }
    g->n_shards = 1;
    g->shard_map[0] = g->map;
    g->shard_size[0] = g->size;
    // the data section starts at the next multiple of the alignment
    g->data_off = pos + (g->alignment - pos % g->alignment) % g->alignment;
    if (g->data_off > g->size) gguf_fail(g, "truncated (no tensor data)%s", NULL);
    for (uint64_t i = 0; i < g->n_t; i++) {
        GgufTensor *t = &g->t[i];
        if (t->off % g->alignment || t->off > g->size - g->data_off ||
            (t->size != UINT64_MAX && t->size > g->size - g->data_off - t->off)) {
            snprintf(what, sizeof(what), "%.*s", (int)(t->name_len < 64 ? t->name_len : 64), t->name);
            gguf_fail(g, "truncated or corrupt (data of tensor '%s' misaligned or past the end of the file)", what);
        }
        t->off += g->data_off;
        t->data = g->map + t->off;
        for (uint64_t j = 0; j < i; j++)
            if (g->t[j].name_len == t->name_len && !memcmp(g->t[j].name, t->name, t->name_len)) {
                snprintf(what, sizeof(what), "%.*s", (int)(t->name_len < 64 ? t->name_len : 64), t->name);
                gguf_fail(g, "corrupt tensor table (duplicate tensor '%s')", what);
            }
    }
}

void gguf_parse_shards(Gguf *g) {
    // Multi-shard GGUF files (*-00001-of-NNNNN.gguf): shard 0 holds the metadata, shards 1..N-1 hold
    // additional tensors. Map every remaining shard and append its tensors to g->t[] with t->data pointing
    // into its shard's mapping.
    int64_t sc = 0, sno = 0;
    if (!gguf_get_int(g, "split.count", &sc) || sc <= 1) return;
    if (gguf_get_int(g, "split.no", &sno) && sno != 0)
        gguf_fail(g, "pass the first shard (split.no = 0, *-00001-of-*)%s", NULL);
    if (sc > GGUF_MAX_SHARDS)
        gguf_fail(g, "too many GGUF shards (max 64)%s", NULL);
#ifdef _WIN32
    gguf_fail(g, "multi-shard GGUF is not supported on Windows%s", NULL);
#else
    // locate "-00001-of-" in g->path
    char tag[32];
    snprintf(tag, sizeof(tag), "-00001-of-%05lld.gguf", (long long)sc);
    const char *p = strstr(g->path, tag);
    if (!p) gguf_fail(g, "split GGUF path must end with %s", tag);
    size_t pref = (size_t)(p - g->path);

    for (int64_t s = 1; s < sc; s++) {
        char spath[4096];
        if (pref + 32 >= sizeof(spath)) gguf_fail(g, "shard path too long%s", NULL);
        snprintf(spath, sizeof(spath), "%.*s-%05lld-of-%05lld.gguf", (int)pref, g->path, (long long)(s + 1), (long long)sc);
        FILE *f = fopen(spath, "rb");
        if (!f) gguf_fail(g, "could not open shard %s", spath);
        fseek(f, 0, SEEK_END);
        long fsz = ftell(f);
        if (fsz < 24) { fclose(f); gguf_fail(g, "shard %s is too small", spath); }
        void *smap = mmap(NULL, (size_t)fsz, PROT_READ, MAP_PRIVATE, fileno(f), 0);
        fclose(f);
        if (smap == MAP_FAILED) gguf_fail(g, "mmap failed on shard %s", spath);
        g->shard_map[g->n_shards] = (const uint8_t *)smap;
        g->shard_size[g->n_shards] = (uint64_t)fsz;
        g->n_shards++;

        // parse shard header using a temporary Gguf view
        Gguf sg;
        memset(&sg, 0, sizeof(sg));
        sg.map = (const uint8_t *)smap;
        sg.size = (uint64_t)fsz;
        sg.path = spath;
        sg.err = g->err;
        gguf_parse(&sg);
        if (sg.n_t > 0) {
            if (g->n_t + sg.n_t > 65536) {
                free(sg.kv);
                free(sg.t);
                gguf_fail(g, "too many tensors across shards%s", NULL);
            }
            GgufTensor *nt = realloc(g->t, (size_t)(g->n_t + sg.n_t + 1) * sizeof(GgufTensor));
            if (!nt) { free(sg.kv); free(sg.t); load_fail(g->err, "malloc failed!"); }
            g->t = nt;
            memcpy(g->t + g->n_t, sg.t, (size_t)sg.n_t * sizeof(GgufTensor));
            g->n_t += sg.n_t;
        }
        free(sg.kv);
        free(sg.t);
    }
#endif
}

static const GgufKV *gguf_find(const Gguf *g, const char *key) {
    size_t n = strlen(key);
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (g->kv[i].key_len == n && !memcmp(g->kv[i].key, key, n))
            return &g->kv[i];
    return NULL;
}

int gguf_get_int(const Gguf *g, const char *key, int64_t *v) {
    // integer scalar metadata (any integer type), 0 if absent; a value of another type fails
    const GgufKV *kv = gguf_find(g, key);
    if (!kv) return 0;
    const uint8_t *p = g->map + kv->off;
    switch (kv->type) {
        case GV_U8: *v = *p; break;
        case GV_I8: *v = (int8_t)*p; break;
        case GV_U16: { uint16_t x; memcpy(&x, p, 2); *v = x; break; }
        case GV_I16: { int16_t x; memcpy(&x, p, 2); *v = x; break; }
        case GV_U32: { uint32_t x; memcpy(&x, p, 4); *v = x; break; }
        case GV_I32: { int32_t x; memcpy(&x, p, 4); *v = x; break; }
        case GV_U64: { uint64_t x; memcpy(&x, p, 8); *v = x > INT64_MAX ? INT64_MAX : (int64_t)x; break; }
        case GV_I64: memcpy(v, p, 8); break;
        default: gguf_fail(g, "metadata %s is not an integer", key);
    }
    return 1;
}

int gguf_get_int_at(const Gguf *g, const char *key, uint64_t idx, int64_t *v) {
    // integer scalar OR element idx of an integer array, 0 if absent or out of bounds
    const GgufKV *kv = gguf_find(g, key);
    if (!kv) return 0;
    if (kv->type != GV_ARR) return gguf_get_int(g, key, v);
    if (idx >= kv->n) return 0;
    const uint8_t *p = g->map + kv->off;
    switch (kv->arr_type) {
        case GV_U8: *v = p[idx]; break;
        case GV_I8: *v = (int8_t)p[idx]; break;
        case GV_U16: { uint16_t x; memcpy(&x, p + 2 * idx, 2); *v = x; break; }
        case GV_I16: { int16_t x; memcpy(&x, p + 2 * idx, 2); *v = x; break; }
        case GV_U32: { uint32_t x; memcpy(&x, p + 4 * idx, 4); *v = x; break; }
        case GV_I32: { int32_t x; memcpy(&x, p + 4 * idx, 4); *v = x; break; }
        case GV_U64: { uint64_t x; memcpy(&x, p + 8 * idx, 8); *v = x > INT64_MAX ? INT64_MAX : (int64_t)x; break; }
        case GV_I64: memcpy(v, p + 8 * idx, 8); break;
        default: gguf_fail(g, "metadata %s is not an integer array", key);
    }
    return 1;
}

int gguf_get_float(const Gguf *g, const char *key, float *v) {
    // f32 (or f64, rounded) scalar metadata, 0 if absent
    const GgufKV *kv = gguf_find(g, key);
    if (!kv) return 0;
    if (kv->type == GV_F32) memcpy(v, g->map + kv->off, 4);
    else if (kv->type == GV_F64) { double d; memcpy(&d, g->map + kv->off, 8); *v = (float)d; }
    else gguf_fail(g, "metadata %s is not a float", key);
    return 1;
}

int gguf_get_bool(const Gguf *g, const char *key, int *v) {
    // boolean scalar metadata, 0 if absent; a value of another type fails
    const GgufKV *kv = gguf_find(g, key);
    if (!kv) return 0;
    if (kv->type != GV_BOOL) gguf_fail(g, "metadata %s is not a boolean", key);
    *v = *(const uint8_t *)(g->map + kv->off) != 0;
    return 1;
}

const char *gguf_get_str(const Gguf *g, const char *key, uint64_t *len) {
    // string metadata (not NUL-terminated: *len bytes), NULL if absent
    const GgufKV *kv = gguf_find(g, key);
    if (!kv) return NULL;
    if (kv->type != GV_STR) gguf_fail(g, "metadata %s is not a string", key);
    uint64_t pos = kv->off;
    const char *s;
    *len = gguf_str(g, &pos, &s, key);
    return s;
}

const GgufKV *gguf_get_array(const Gguf *g, const char *key, uint32_t type) {
    // array metadata with elements of this type, NULL if absent
    const GgufKV *kv = gguf_find(g, key);
    if (kv && (kv->type != GV_ARR || kv->arr_type != type)) gguf_fail(g, "metadata %s: unexpected type", key);
    return kv;
}

const GgufTensor *gguf_tensor(const Gguf *g, const char *name) {
    size_t n = strlen(name);
    for (uint64_t i = 0; i < g->n_t; i++)
        if (g->t[i].name_len == n && !memcmp(g->t[i].name, name, n))
            return &g->t[i];
    return NULL;
}

const uint8_t *gguf_weight(const Gguf *g, const char *name, uint32_t type, uint64_t ne0, uint64_t ne1) {
    // the data of a required tensor of this type and shape ({ ne0 } if ne1 == 0, else { ne0, ne1 })
    const GgufTensor *t = gguf_tensor(g, name);
    if (!t) gguf_fail(g, "tensor %s not found", name);
    int dims = ne1 ? 2 : 1;
    if (t->type != type) {
        char msg[160];
        snprintf(msg, sizeof(msg), "tensor %%s has ggml type %u, need %u (%s)", t->type, type,
                 type == GGML_Q8_0 ? "Q8_0" : type == GGML_F32 ? "F32" : "?");
        gguf_fail(g, msg, name);
    }
    if (t->n_dims != (uint32_t)dims || t->ne[0] != ne0 || (ne1 && t->ne[1] != ne1)) {
        char msg[200];
        snprintf(msg, sizeof(msg), "tensor %%s has shape [%llu, %llu], need [%llu, %llu]", (unsigned long long)t->ne[0],
                 (unsigned long long)(t->n_dims > 1 ? t->ne[1] : 0), (unsigned long long)ne0, (unsigned long long)ne1);
        gguf_fail(g, msg, name);
    }
    if (t->size == UINT64_MAX) gguf_fail(g, "tensor %s: rows are not a whole number of blocks", name);
    return t->data;
}

static void gguf_config_ink(const Gguf *g, Config *c, float *rope_theta, int *rope_dim, Hybrid *hy) {
    // Inkling-2 (inkling2_loop, the looped MoE; PLAN-INKLING.md): the shared shapes into Config here (the
    // tokenizer-only load stops at this), the architecture's own keys and every tensor by the loader's
    // ink_* functions (model.c). head_count / head_count_kv are per-layer arrays (uniform in the files
    // this supports); there is no RoPE (rope.dimension_count 0); the FFN is the routed experts'
    int64_t v[5];
    const char *names[] = { "block_count", "embedding_length", "context_length", "attention.key_length", "attention.value_length" };
    char key[96];
    for (int i = 0; i < 5; i++) {
        snprintf(key, sizeof(key), "inkling2_loop.%s", names[i]);
        if (!gguf_get_int(g, key, &v[i])) gguf_fail(g, "metadata %s missing", key);
        if (v[i] < 1 || v[i] > (i == 0 ? 4096 : (1 << 20))) gguf_fail(g, "metadata %s out of range", key);
    }
    if (v[3] != v[4]) gguf_fail(g, "attention key_length != value_length is not supported%s", NULL);
    const char *hk[2] = { "attention.head_count", "attention.head_count_kv" };
    int hv[2];
    for (int i = 0; i < 2; i++) {
        snprintf(key, sizeof(key), "inkling2_loop.%s", hk[i]);
        const GgufKV *a = gguf_get_array(g, key, GV_I32);
        if (!a) gguf_fail(g, "metadata %s missing", key);
        if (a->n != (uint64_t)v[0]) gguf_fail(g, "metadata %s: need one value per layer", key);
        const int32_t *p = (const int32_t *)(g->map + a->off);
        for (uint64_t l = 1; l < a->n; l++)
            if (p[l] != p[0]) gguf_fail(g, "metadata %s: per-layer head counts are not supported", key);
        if (p[0] < 1 || p[0] > (1 << 16)) gguf_fail(g, "metadata %s out of range", key);
        hv[i] = p[0];
    }
    if (hv[0] % hv[1]) gguf_fail(g, "head_count is not a multiple of head_count_kv%s", NULL);
    if (hv[0] > (1 << 20) / v[3] || hv[1] > (1 << 20) / v[3])
        gguf_fail(g, "head_count x head dimension is too large%s", NULL);
    for (int i = 0; i < 2; i++) { // (the sliding layers' key / value lengths, if present: the same)
        snprintf(key, sizeof(key), "inkling2_loop.attention.%s_length_swa", i ? "value" : "key");
        int64_t swa;
        if (gguf_get_int(g, key, &swa) && swa != v[3 + i]) gguf_fail(g, "metadata %s != attention key / value length", key);
    }
    float eps = 0;
    snprintf(key, sizeof(key), "inkling2_loop.attention.layer_norm_rms_epsilon");
    if (!gguf_get_float(g, key, &eps) || eps != 1e-6f) gguf_fail(g, "%s must be 1e-6 (the engine's RMSNorm)", key);
    int64_t rd = 0;
    snprintf(key, sizeof(key), "inkling2_loop.rope.dimension_count");
    if (gguf_get_int(g, key, &rd) && rd != 0) gguf_fail(g, "RoPE is not part of inkling2_loop (%s != 0)", key);
    int64_t ffl = 0;
    snprintf(key, sizeof(key), "inkling2_loop.expert_feed_forward_length");
    if (!gguf_get_int(g, key, &ffl)) gguf_fail(g, "metadata %s missing", key);
    if (ffl < 1 || ffl > (1 << 20)) gguf_fail(g, "metadata %s out of range", key);
    const GgufTensor *emb = gguf_tensor(g, "token_embd.weight");
    if (!emb || emb->n_dims != 2 || emb->ne[0] != (uint64_t)v[1] || emb->ne[1] > (1 << 24))
        gguf_fail(g, "tensor token_embd.weight missing or not [embedding_length, vocab]%s", NULL);
    memset(c, 0, sizeof(*c));
    c->magic_number = GGUF_MAGIC;
    c->version = (int)g->version;
    c->n_layers = (int)v[0];
    c->dim = (int)v[1];
    c->hidden_dim = (int)ffl; // the routed experts' FFN length
    c->n_heads = hv[0];
    c->n_kv_heads = hv[1];
    c->seq_len = (int)v[2];
    c->head_dim = (int)v[3];
    c->vocab_size = (int)emb->ne[1]; // (padded: the tokenizer's tokens and vocab_size_unpadded are fewer)
    c->group_size = 32;
    memset(hy, 0, sizeof(*hy));
    *rope_theta = 1e6f; // (no RoPE: unused)
    *rope_dim = 0;
}

static void gguf_config_q4e(const Gguf *g, Config *c, float *rope_theta, int *rope_dim, Hybrid *hy) {
    // Qwen3.8-Flash-Next (qwen4exp: hybrid Gated DeltaNet + QSA sparse attention + MoE + HC + PLE)
    char key[96];
    const char *names[] = { "block_count", "embedding_length", "attention.head_count",
                            "attention.head_count_kv", "context_length", "attention.key_length", "attention.value_length" };
    int64_t v[7];
    for (int i = 0; i < 7; i++) {
        snprintf(key, sizeof(key), "qwen4exp.%s", names[i]);
        if (!gguf_get_int(g, key, &v[i])) {
            if (i < 5) gguf_fail(g, "metadata %s missing", key);
            v[i] = i == 5 ? v[1] / (v[2] ? v[2] : 1) : v[5];
        }
        if (v[i] < 1 || v[i] > (1 << 20)) gguf_fail(g, "metadata %s out of range", key);
    }
    if (v[5] != v[6]) gguf_fail(g, "qwen4exp: attention key_length != value_length is not supported%s", NULL);
    if (v[2] % v[3]) gguf_fail(g, "qwen4exp: head_count is not a multiple of head_count_kv%s", NULL);

    float theta = 0, eps = 0;
    if (!gguf_get_float(g, "qwen4exp.rope.freq_base", &theta) || !(theta >= 1e3f && theta <= 1e9f))
        gguf_fail(g, "qwen4exp.rope.freq_base missing or out of range%s", NULL);
    if (!gguf_get_float(g, "qwen4exp.attention.layer_norm_rms_epsilon", &eps) || eps != 1e-6f)
        gguf_fail(g, "qwen4exp.attention.layer_norm_rms_epsilon must be 1e-6%s", NULL);
    int64_t rd = v[5];
    if (gguf_get_int(g, "qwen4exp.rope.dimension_count", &rd) && (rd < 2 || rd > v[5] || rd % 2))
        gguf_fail(g, "qwen4exp.rope.dimension_count must be even and <= head_dim%s", NULL);

    int64_t ffn = 0;
    if (!gguf_get_int(g, "qwen4exp.expert_feed_forward_length", &ffn) || ffn < 1 || ffn > (1 << 20))
        gguf_fail(g, "qwen4exp.expert_feed_forward_length missing or out of range%s", NULL);

    memset(hy, 0, sizeof(*hy));
    int64_t nx = 0;
    if (gguf_get_int(g, "qwen4exp.nextn_predict_layers", &nx) && (nx < 0 || nx >= v[0]))
        gguf_fail(g, "qwen4exp.nextn_predict_layers out of range%s", NULL);
    hy->nextn = (int)nx;
    v[0] -= nx;

    const char *sk[] = { "ssm.conv_kernel", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size" };
    int64_t sv[5];
    for (int i = 0; i < 5; i++) {
        snprintf(key, sizeof(key), "qwen4exp.%s", sk[i]);
        if (!gguf_get_int(g, key, &sv[i]) || sv[i] < 1 || sv[i] > (1 << 16))
            gguf_fail(g, "metadata %s missing or out of range", key);
    }
    int64_t interval = 4;
    gguf_get_int(g, "qwen4exp.full_attention_interval", &interval);
    if (interval < 1) interval = 4;

    hy->on = 1;
    hy->conv = (int)sv[0];
    hy->dk = (int)sv[1];
    hy->nk = (int)sv[2];
    hy->nv = (int)sv[3];
    hy->interval = (int)interval;
    if (sv[4] % sv[3]) gguf_fail(g, "qwen4exp.ssm.inner_size not a multiple of time_step_rank%s", NULL);
    hy->dv = (int)(sv[4] / sv[3]);
    if (hy->nv % hy->nk) gguf_fail(g, "qwen4exp.ssm.time_step_rank not a multiple of group_count%s", NULL);
    hy->conv_dim = 2 * hy->nk * hy->dk + hy->nv * hy->dv;
    hy->vdim = hy->nv * hy->dv;

    const GgufKV *rl = gguf_get_array(g, "qwen4exp.attention.recurrent_layers", GV_BOOL);
    for (int l = 0; l < v[0]; l++) {
        int rec = rl && (uint64_t)l < rl->n ? (g->map[rl->off + l] != 0) : ((l + 1) % hy->interval != 0);
        hy->n_lin += rec;
    }
    if (hy->n_lin == v[0]) gguf_fail(g, "qwen4exp: no full attention layer%s", NULL);

    const GgufTensor *emb = gguf_tensor(g, "token_embd.weight");
    if (!emb || emb->n_dims != 2 || emb->ne[0] != (uint64_t)v[1] || emb->ne[1] > (1 << 24))
        gguf_fail(g, "tensor token_embd.weight missing or not [embedding_length, vocab]%s", NULL);

    memset(c, 0, sizeof(*c));
    c->magic_number = GGUF_MAGIC;
    c->version = (int)g->version;
    c->n_layers = (int)v[0];
    c->dim = (int)v[1];
    c->hidden_dim = (int)ffn;
    c->n_heads = (int)v[2];
    c->n_kv_heads = (int)v[3];
    c->seq_len = (int)v[4];
    c->head_dim = (int)v[5];
    c->vocab_size = (int)emb->ne[1];
    c->shared_classifier = gguf_tensor(g, "output.weight") == NULL;
    c->group_size = 32;
    *rope_theta = theta;
    *rope_dim = (int)rd;
}

static void gguf_config_m5(const Gguf *g, Config *c, float *rope_theta, int *rope_dim, Hybrid *hy) {
    // Mistral 5 / NemoChonk (nemochonk: 3-stream wide residual, GDP linear attention, DSA NoPE MQA, Latent Shortcut MoE)
    char key[96];
    const char *names[] = { "block_count", "embedding_length", "attention.head_count",
                            "context_length", "attention.key_length", "attention.value_length" };
    int64_t v[6];
    for (int i = 0; i < 6; i++) {
        snprintf(key, sizeof(key), "nemochonk.%s", names[i]);
        if (i == 2) {
            if (!gguf_get_int_at(g, key, 0, &v[i])) gguf_fail(g, "metadata %s missing", key);
        } else if (!gguf_get_int(g, key, &v[i])) {
            if (i < 4) gguf_fail(g, "metadata %s missing", key);
            v[i] = i == 4 ? v[1] / (v[2] ? v[2] : 1) : v[4];
        }
        if (v[i] < 1 || v[i] > (1 << 21)) gguf_fail(g, "metadata %s out of range", key);
    }
    if (v[4] != v[5]) gguf_fail(g, "nemochonk: attention key_length != value_length is not supported%s", NULL);

    float rms_eps = 0, ln_eps = 0;
    if (!gguf_get_float(g, "nemochonk.attention.layer_norm_rms_epsilon", &rms_eps) || !(rms_eps > 0.0f && rms_eps < 1e-1f))
        gguf_fail(g, "nemochonk.attention.layer_norm_rms_epsilon missing or out of range%s", NULL);
    if (!gguf_get_float(g, "nemochonk.attention.layer_norm_epsilon", &ln_eps) || !(ln_eps > 0.0f && ln_eps < 1e-1f))
        gguf_fail(g, "nemochonk.attention.layer_norm_epsilon missing or out of range%s", NULL);

    memset(hy, 0, sizeof(*hy));
    int64_t nx = 0;
    if (gguf_get_int(g, "nemochonk.nextn_predict_layers", &nx) && (nx < 0 || nx > 1 || nx >= v[0]))
        gguf_fail(g, "nemochonk.nextn_predict_layers must be 0 or 1%s", NULL);
    hy->nextn = (int)nx;
    int n_trunk = (int)(v[0] - nx);
    int is_mtp_only = (nx == 1 && gguf_tensor(g, "blk.0.attn_norm.weight") == NULL);

    const char *sk[] = { "ssm.conv_kernel", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size" };
    int64_t sv[5];
    for (int i = 0; i < 5; i++) {
        snprintf(key, sizeof(key), "nemochonk.%s", sk[i]);
        if (!gguf_get_int(g, key, &sv[i]) || sv[i] < 1 || sv[i] > (1 << 16))
            gguf_fail(g, "metadata %s missing or out of range", key);
    }
    if (sv[0] != 4 || sv[1] != 128 || sv[2] != sv[3] || sv[2] > 256 || sv[4] != 64 * sv[2])
        gguf_fail(g, "nemochonk: unsupported GDP ssm configuration (need conv=4, state=128, dt_rank=group_count, inner=64*group_count)%s", NULL);

    int n_lin = 0, n_att = 0;
    int64_t max_ff = 1;
    if (is_mtp_only) {
        int64_t nkv = 0, ff = 0, ffe = 0;
        if (!gguf_get_int_at(g, "nemochonk.attention.head_count_kv", (uint64_t)n_trunk, &nkv) || nkv != 1)
            gguf_fail(g, "nemochonk MTP layer must have head_count_kv = 1%s", NULL);
        gguf_get_int_at(g, "nemochonk.feed_forward_length", (uint64_t)n_trunk, &ff);
        if (!gguf_get_int_at(g, "nemochonk.expert_feed_forward_length", (uint64_t)n_trunk, &ffe) || ffe < 1 || ff != 0)
            gguf_fail(g, "nemochonk MTP layer must be MoE (expert_feed_forward_length > 0, feed_forward_length == 0)%s", NULL);
        max_ff = ffe;
        n_att = 1;
    } else {
        for (int l = 0; l < n_trunk; l++) {
            int64_t nkv = -1, ff = 0, ffe = 0;
            if (!gguf_get_int_at(g, "nemochonk.attention.head_count_kv", (uint64_t)l, &nkv) || (nkv != 0 && nkv != 1))
                gguf_fail(g, "nemochonk.attention.head_count_kv must be 0 (GDP) or 1 (MQA) per layer%s", NULL);
            if (nkv == 0) n_lin++;
            else n_att++;
            gguf_get_int_at(g, "nemochonk.feed_forward_length", (uint64_t)l, &ff);
            gguf_get_int_at(g, "nemochonk.expert_feed_forward_length", (uint64_t)l, &ffe);
            if (ff > max_ff) max_ff = ff;
            if (ffe > max_ff) max_ff = ffe;
        }
        if (n_att == 0) gguf_fail(g, "nemochonk: no attention layer%s", NULL);
        if (n_lin > 0) {
            hy->on = 1;
            hy->conv = (int)sv[0];
            hy->dk = (int)sv[1];
            hy->nk = (int)sv[2];
            hy->nv = (int)sv[3];
            hy->dv = (int)(sv[4] / sv[3]); // 64
            hy->vdim = (int)sv[4];
            // GDP conv channels: h * (d + 3 * (d + v))
            hy->conv_dim = hy->nk * (hy->dk + 3 * (hy->dk + hy->dv));
            hy->n_lin = n_lin;
        }
    }

    const GgufTensor *emb = gguf_tensor(g, "token_embd.weight");
    if (!emb || emb->n_dims != 2 || emb->ne[0] != (uint64_t)v[1] || emb->ne[1] > (1 << 24))
        gguf_fail(g, "tensor token_embd.weight missing or not [embedding_length, vocab]%s", NULL);

    memset(c, 0, sizeof(*c));
    c->magic_number = GGUF_MAGIC;
    c->version = (int)g->version;
    c->n_layers = is_mtp_only ? 1 : n_trunk;
    c->dim = (int)v[1];
    c->hidden_dim = (int)max_ff;
    c->n_heads = (int)v[2];
    c->n_kv_heads = 1; // MQA
    c->seq_len = (int)v[3];
    c->head_dim = (int)v[4];
    c->vocab_size = (int)emb->ne[1];
    c->shared_classifier = gguf_tensor(g, "output.weight") == NULL;
    c->group_size = 32;
    *rope_theta = 1e6f;
    *rope_dim = 0; // NoPE
}

void gguf_config(const Gguf *g, Config *c, float *rope_theta, int *rope_dim, Hybrid *hy) {
    // the hyperparameters from the metadata (llama.cpp's qwen3 / qwen35 keys), checked against what this
    // engine implements: Qwen3 (any RoPE theta: 1e6, the 2507 models 5e6; no RoPE scaling) with RMSNorm
    // eps 1e-6 (the constant in rmsnorm); Q8_0 / Q3_K / Q4_K / Q5_K / Q6_K weights (gguf_matrices). Qwen3.5 (qwen35, the
    // hybrid layers: docs/qwen35.md): also the linear-attention shapes (ssm.*), the attention layer interval
    // and the partial RoPE (rope.dimension_count); value heads a multiple of the key heads (4B / 9B / 27B: twice
    // or three times as many), in the order llama.cpp's converter writes them (tiled: value head h uses key head
    // h % nk). Files with Hadamard-folded weights (prism.hadamard.* metadata: other weights, and ssm_out's value
    // heads in HF's grouped order) are rejected
    uint64_t n;
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (g->kv[i].key_len >= 15 && !memcmp(g->kv[i].key, "prism.hadamard.", 15))
            gguf_fail(g, "Hadamard-folded weights (prism.hadamard.* metadata) are not supported%s", NULL);
    const char *arch = gguf_get_str(g, "general.architecture", &n);
    if (arch && n == 13 && !memcmp(arch, "inkling2_loop", 13)) { // (Inkling-2: its own config path)
        gguf_config_ink(g, c, rope_theta, rope_dim, hy);
        return;
    }
    if (arch && n == 8 && !memcmp(arch, "qwen4exp", 8)) { // (Qwen3.8-Flash-Next: its own config path)
        gguf_config_q4e(g, c, rope_theta, rope_dim, hy);
        return;
    }
    if (arch && n == 9 && !memcmp(arch, "nemochonk", 9)) { // (Mistral 5 / NemoChonk: its own config path)
        gguf_config_m5(g, c, rope_theta, rope_dim, hy);
        return;
    }
    int q35 = arch && n == 6 && !memcmp(arch, "qwen35", 6);
    if (!q35 && (!arch || n != 5 || memcmp(arch, "qwen3", 5))) {
        char a[40];
        snprintf(a, sizeof(a), "%.*s", arch ? (int)(n < 32 ? n : 32) : 6, arch ? arch : "(none)");
        gguf_fail(g, "architecture '%s' is not supported (need qwen3, qwen35, qwen4exp, inkling2_loop or nemochonk)", a);
    }
    const char *A = q35 ? "qwen35" : "qwen3";
    char key[96];
    const char *names[] = { "block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                            "attention.head_count_kv", "context_length", "attention.key_length", "attention.value_length" };
    int64_t v[8];
    for (int i = 0; i < 8; i++) {
        snprintf(key, sizeof(key), "%s.%s", A, names[i]);
        if (!gguf_get_int(g, key, &v[i])) {
            if (i < 6) gguf_fail(g, "metadata %s missing", key);
            v[i] = i == 6 ? v[1] / (v[3] ? v[3] : 1) : v[6]; // llama.cpp's defaults: dim / heads
        }
        if (v[i] < 1 || v[i] > (1 << 20)) gguf_fail(g, "metadata %s out of range", key);
    }
    float theta = 0, eps = 0;
    snprintf(key, sizeof(key), "%s.rope.freq_base", A);
    if (!gguf_get_float(g, key, &theta) || !(theta >= 1e3f && theta <= 1e9f))
        gguf_fail(g, "%s missing or out of range (1e3 .. 1e9)", key);
    snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", A);
    if (!gguf_get_float(g, key, &eps) || eps != 1e-6f) gguf_fail(g, "%s must be 1e-6 (the engine's RMSNorm)", key);
    snprintf(key, sizeof(key), "%s.rope.scaling.type", A);
    const char *rs = gguf_get_str(g, key, &n);
    if (rs && !(n == 4 && !memcmp(rs, "none", 4))) gguf_fail(g, "RoPE scaling is not supported%s", NULL);
    if (v[6] != v[7]) gguf_fail(g, "attention key_length != value_length is not supported%s", NULL);
    if (v[3] % v[4]) gguf_fail(g, "head_count is not a multiple of head_count_kv%s", NULL);
    // the rotated dims per head (llama.cpp's n_rot; Qwen3: all of them, Qwen3.5: 64 of 256). (Qwen3.5's
    // rope.dimension_sections, MRoPE: with text the three position ids are equal, which makes it this
    // plain partial RoPE; images are not supported)
    int64_t rd = v[6];
    snprintf(key, sizeof(key), "%s.rope.dimension_count", A);
    if (gguf_get_int(g, key, &rd) && (rd < 2 || rd > v[6] || rd % 2))
        gguf_fail(g, "%s must be even and at most the head dimension", key);
    memset(hy, 0, sizeof(*hy));
    // multi-token prediction blocks (llama.cpp's nextn: Qwen3.8-27B's blk.64 with nextn.* tensors) are the last nextn
    // of block_count: the main model has block_count - nextn layers (their pattern, n_lin, counts those only); the
    // block itself is validated by the weight load (model.c, gguf_map_mtp; a tokenizer-only load does not look at it)
    int64_t nx = 0;
    snprintf(key, sizeof(key), "%s.nextn_predict_layers", A);
    if (gguf_get_int(g, key, &nx) && (nx < 0 || nx >= v[0])) gguf_fail(g, "metadata %s out of range", key);
    hy->nextn = (int)nx;
    v[0] -= nx;
    if (q35) {
        const char *sk[] = { "ssm.conv_kernel", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size",
                             "full_attention_interval" };
        int64_t sv[6];
        for (int i = 0; i < 6; i++) {
            snprintf(key, sizeof(key), "%s.%s", A, sk[i]);
            if (!gguf_get_int(g, key, &sv[i])) gguf_fail(g, "metadata %s missing", key);
            if (sv[i] < 1 || sv[i] > (1 << 16)) gguf_fail(g, "metadata %s out of range", key);
        }
        hy->on = 1;
        hy->conv = (int)sv[0];
        hy->dk = (int)sv[1];
        hy->nk = (int)sv[2];
        hy->nv = (int)sv[3];
        hy->interval = (int)sv[5];
        if (sv[4] % sv[3]) gguf_fail(g, "ssm.inner_size is not a multiple of ssm.time_step_rank%s", NULL);
        hy->dv = (int)(sv[4] / sv[3]);
        if (hy->nv % hy->nk)
            gguf_fail(g, "ssm.time_step_rank (value heads) is not a multiple of ssm.group_count (key heads)%s", NULL);
        // (the kernels: head slices in whole activation groups of 32 and vector widths of 16)
        if (hy->conv < 2 || hy->conv > 8 || hy->dk % 16 || hy->dv % 32 || hy->dk > 512 || hy->dv > 512)
            gguf_fail(g, "unsupported linear attention shape (conv kernel 2..8, head dims multiples of 16 / 32, <= 512)%s", NULL);
        hy->conv_dim = 2 * hy->nk * hy->dk + hy->nv * hy->dv;
        hy->vdim = hy->nv * hy->dv;
        for (int l = 0; l < v[0]; l++)
            hy->n_lin += (l + 1) % hy->interval != 0;
        if (hy->n_lin == v[0]) gguf_fail(g, "no attention layer (full_attention_interval > block_count)%s", NULL);
    }
    const GgufTensor *emb = gguf_tensor(g, "token_embd.weight");
    if (!emb || emb->n_dims != 2 || emb->ne[0] != (uint64_t)v[1] || emb->ne[1] > (1 << 24))
        gguf_fail(g, "tensor token_embd.weight missing or not [embedding_length, vocab]%s", NULL);
    memset(c, 0, sizeof(*c));
    c->magic_number = GGUF_MAGIC;
    c->version = (int)g->version;
    c->n_layers = (int)v[0];
    c->dim = (int)v[1];
    c->hidden_dim = (int)v[2];
    c->n_heads = (int)v[3];
    c->n_kv_heads = (int)v[4];
    c->seq_len = (int)v[5];
    c->head_dim = (int)v[6];
    c->vocab_size = (int)emb->ne[1];
    // absent: tied to token_embd (a NariQ file's classifier in frequency bands has no output.weight either)
    c->shared_classifier = gguf_tensor(g, "output.weight") == NULL && !gguf_find(g, "trellis.lm_head_bands");
    c->group_size = 32; // activation groups: Q8_0 blocks, Q4_K / Q5_K sub-blocks, 2 Q6_K sub-blocks
    *rope_theta = theta;
    *rope_dim = (int)rd;
}

static int has_text(const char *s, uint64_t n, const char *pat) {
    size_t k = strlen(pat);
    for (uint64_t i = 0; k <= n && i <= n - k; i++)
        if (!memcmp(s + i, pat, k)) return 1;
    return 0;
}

int gguf_chat_variant(const Gguf *g) {
    // The chat template variant, from the Jinja source in tokenizer.chat_template (not interpreted:
    // the renderings are built in, model.c). The Qwen3 / Qwen3-2507 templates (HF's and Unsloth's
    // rewrites in their GGUFs) differ in the generation prompt:
    //   hybrid (Qwen3-0.6B .. 14B): enable_thinking; '<|im_start|>assistant\n' + '<think>\n\n</think>\n\n'
    //     when thinking is off
    //   thinking only (Qwen3-*-Thinking-2507): '<|im_start|>assistant\n<think>\n', no enable_thinking
    //   instruct (Qwen3-*-Instruct-2507): '<|im_start|>assistant\n', no think block at all
    // Absent, or not a ChatML template: hybrid (the built-in templates, as before). A qwen35 file: Qwen3.5's
    // (its template has enable_thinking too, but thinking off by default and Thinking-2507's "<think>\n" when on),
    // or Qwen3.8's if its template has reasoning_effort (the reasoning-effort system line, thinking on by default,
    // earlier replies keep their reasoning: Qwen's and Unsloth's 3.8 templates; chat.c)
    uint64_t n = 0, tn = 0;
    const char *arch = gguf_get_str(g, "general.architecture", &n);
    const char *t = gguf_get_str(g, "tokenizer.chat_template", &tn);
    if (arch && n == 13 && !memcmp(arch, "inkling2_loop", 13)) // (its own template: src/chat_ink.c, not ChatML)
        return RQ_CHAT_INKLING;
    if (arch && n == 9 && !memcmp(arch, "nemochonk", 9)) // (Mistral 5 / NemoChonk: src/chat_m5.c)
        return RQ_CHAT_MISTRAL5;
    if ((arch && n == 6 && !memcmp(arch, "qwen35", 6)) || (arch && n == 8 && !memcmp(arch, "qwen4exp", 8)))
        return t && has_text(t, tn, "<|im_start|>") && has_text(t, tn, "reasoning_effort") ? RQ_CHAT_QWEN38 : RQ_CHAT_QWEN35;
    n = tn;
    if (!t || !has_text(t, n, "<|im_start|>") || has_text(t, n, "enable_thinking")) return RQ_CHAT_HYBRID;
    if (has_text(t, n, "<|im_start|>assistant\\n<think>\\n'") || has_text(t, n, "<|im_start|>assistant\n<think>\n'") ||
        has_text(t, n, "<|im_start|>assistant\\n<think>\\n\"") || has_text(t, n, "<|im_start|>assistant\n<think>\n\""))
        return RQ_CHAT_THINKING;
    return RQ_CHAT_INSTRUCT;
}

int gguf_sampling(const Gguf *g, float *temp, float *topp, int *topk) {
    // the recommended sampling settings (general.sampling.temp / top_p / top_k, llama.cpp's keys): a mask of
    // RQ_SAMPLING_* for those present with a usable type and value (others ignored: they are advice, not a
    // reason to refuse the file)
    int set = 0;
    const GgufKV *kv;
    float f;
    if ((kv = gguf_find(g, "general.sampling.temp")) && kv->type == GV_F32) {
        memcpy(&f, g->map + kv->off, 4);
        if (f >= 0 && f <= 100) { *temp = f; set |= RQ_SAMPLING_TEMP; }
    }
    if ((kv = gguf_find(g, "general.sampling.top_p")) && kv->type == GV_F32) {
        memcpy(&f, g->map + kv->off, 4);
        if (f > 0 && f <= 1) { *topp = f; set |= RQ_SAMPLING_TOPP; }
    }
    if ((kv = gguf_find(g, "general.sampling.top_k")) && (kv->type == GV_I32 || kv->type == GV_U32)) {
        int32_t k;
        memcpy(&k, g->map + kv->off, 4);
        if (k >= 0) { *topk = k; set |= RQ_SAMPLING_TOPK; }
    }
    return set;
}
