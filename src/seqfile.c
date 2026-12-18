/* Sequences on disk (gwenedeg.h: rq_seq_save, rq_seq_file_info, rq_seq_file_keep, rq_seq_load): a KV cache tier for
 * gwenedeg serve --kv-disk (engine.c). Its own translation unit: _GNU_SOURCE (O_DIRECT) stays out of forward.c, whose
 * code generation the exact arithmetic depends on. */
#if defined __linux__ && !defined _GNU_SOURCE
#define _GNU_SOURCE // (O_DIRECT, posix_fallocate, posix_fadvise)
#endif
#include "internal.h"
#include "q4e_model.h"

// One file per sequence, every section at a multiple of
// SF_ALIGN bytes, so that the KV blocks go straight from / to the cache with O_DIRECT (the cache is page-aligned
// anonymous memory, alloc_big; a block of ATT_P positions is ATT_P / ATT_T x n_kv_heads tiles (kv_tile_bytes: ATT_P
// x kv_dim x esz bytes for the 16 / 32-bit types), a multiple of 4 KiB for the shapes here; else buffered I/O):
//   the header (SF_ALIGN bytes: SeqFileHdr), the tokens (len ints)
//   the KV cache: per attention layer, K then V, its first nblk blocks of ATT_P positions as in memory (kv_tile's
//   layout; the last block whole: its positions past len hold whatever the cache held, never read before written)
//   Qwen3.5: the recurrent state after position len - 1, then the checkpoints held (their lengths in the header)
// The state sections are ssm_stride = ssm_bytes rounded up to SF_ALIGN, transferred from / into the state buffers
// themselves (alloc_big: whole pages, so the rounded length stays inside their mapping). The I/O runs on the thread
// pool, one item per (attention layer, K / V) and per state section (a deep queue for an SSD: ~1.4 GB/s written,
// up to ~7 GB/s read on the dev box). Not on Windows (RQ_ERR_STATE).
// Version 2 (TODO S9c.2): an MTP view's sequence that keeps the target's hidden state at its last row (RqSeq.hpos ==
// len - 1: gwenedeg serve's view at rest) adds it, so that a loaded or swapped-in view goes on exactly: SeqFileExt after
// the header in its page, the state (dim floats) at off_h = version 1's file_bytes, padded to SF_ALIGN, all of it under
// the hash. Every other sequence is written as version 1, byte for byte as before (a reader of version 1 only refuses a
// version 2 file: RQ_ERR_MISMATCH)
#define SF_ALIGN 4096
#define SF_VERSION 1
#define SF_VERSION_H 2
#define SF_VERSION_Q4E 3
static const char sf_magic[8] = { 'R', 'Q', 'S', 'E', 'Q', '\r', '\n', 0x1a };

typedef struct {
    char magic[8];
    uint32_t version, endian;      // SF_VERSION, 0x01020304 as written
    uint64_t model_fp;             // RqModel.fp
    int32_t n_attn, kv_dim, n_kv_heads, head_dim, att_p, att_t, att, kv_esz, n_lin, len, nblk, nck;
    int32_t ck[RQ_SEQ_CK_MAX];     // the checkpoints' lengths, ascending (nck of them)
    uint64_t ssm_bytes, ssm_stride, blk_bytes; // a state section's bytes / on disk, a K block's bytes (V's: sf_blk_bytes)
    uint64_t off_kv, off_ssm, file_bytes, rng; // (the tokens at SF_ALIGN; the checkpoints after the state)
    uint64_t hash;                 // FNV-1a of this header (hash 0) and the tokens (version 2: SeqFileExt and the state too)
} SeqFileHdr;
_Static_assert(sizeof(SeqFileHdr) == 264, "SeqFileHdr: version 1's layout");

typedef struct {                   // version 2 / 3, after SeqFileHdr
    int32_t hpos, dim;             // the kept state's position (len - 1) and length (0 if no kept state)
    uint64_t off_h;                // its offset (0 if dim == 0)
} SeqFileExt;

typedef struct {                   // version 3 (qwen4exp) only, after SeqFileExt
    int32_t n_pools, idx_dim, kpool, _pad;
    uint64_t off_pool;             // n_attn * n_pools * idx_dim floats, padded to SF_ALIGN
} SeqFileQ4e;

static size_t sf_q4e_extra_floats(const RqModel *m) {
    if (!m->q4e || m->q4e->is_mtp_view) return 0;
    const Q4eModel *q = m->q4e;
    size_t pf = q->ple_on ? (size_t)(q->ple_conv_k - 1) * q->ple_ngram * (size_t)q->hc * m->config.dim : 0;
    int nk = m->n_kvs > 0 ? m->n_kvs : m->n_attn;
    size_t rf = (q->idx_kpool > 0 && nk > 0) ? (size_t)nk * q->idx_kpool * q->idx_head_dim : 0;
    return pf + rf;
}

static inline uint64_t sf_round(uint64_t n) { return (n + SF_ALIGN - 1) / SF_ALIGN * SF_ALIGN; }
// the header's kv_esz: V's bytes per element, rounded down (4, 2; q8 1, q4 0); a K (kv 0) or V (kv 1) block's bytes (all
// its kv heads). On disk per attention layer its K blocks, then its V blocks (equal sizes but for q4: the 16 / 32-bit
// types' files as before)
static inline int32_t sf_esz(int att, int hd) { return (int32_t)(kv_tile_bytes(att, hd, 1) / ((size_t)ATT_T * hd)); }
static inline uint64_t sf_blk_bytes(int att, int nkv, int hd, int kv) { return (uint64_t)(ATT_P / ATT_T) * nkv * kv_tile_bytes(att, hd, kv); }

#if !defined _WIN32
#include <errno.h>
#include <sys/stat.h>

static int sf_io(int fd, int wr, void *buf, size_t n, uint64_t off) {
    // the whole of n bytes at off; 0, or -1 (a read past the end included). O_DIRECT refused for this transfer
    // (EINVAL: the file system's alignment, or none): the descriptor goes on buffered
    char *p = buf;
    while (n) {
        size_t k = n < ((size_t)1 << 28) ? n : (size_t)1 << 28;
        ssize_t r = wr ? pwrite(fd, p, k, (off_t)off) : pread(fd, p, k, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
#ifdef O_DIRECT
        if (r < 0 && errno == EINVAL) {
            int fl = fcntl(fd, F_GETFL);
            if (fl >= 0 && (fl & O_DIRECT) && fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) continue;
        }
#endif
        if (r <= 0) return -1;
        p += r;
        off += (uint64_t)r;
        n -= (size_t)r;
    }
    return 0;
}

static int sf_open(const char *path, int wr) {
    // (O_DIRECT where the file system takes it; macOS: F_NOCACHE)
    int fl = wr ? O_WRONLY | O_CREAT | O_TRUNC : O_RDONLY, fd = -1;
#ifdef O_CLOEXEC
    fl |= O_CLOEXEC;
#endif
#ifdef O_DIRECT
    fd = open(path, fl | O_DIRECT, 0644);
#endif
    if (fd < 0) fd = open(path, fl, 0644);
#ifdef F_NOCACHE
    if (fd >= 0) fcntl(fd, F_NOCACHE, 1);
#endif
    return fd;
}

typedef struct {
    int fd, wr, nblk, nst, next, err; // nblk: KV blocks to transfer per item; nst: state sections
    RqSeq *s;
    const SeqFileHdr *h;
    float *st[1 + RQ_SEQ_CK_MAX];
    uint64_t st_off[1 + RQ_SEQ_CK_MAX];
} SfJob;

static void sf_worker(void *arg, int tid, int nt) {
    // items: (attention layer, K / V) = it < 2 n_attn (a load pre-faults the destination's blocks first, as
    // rq_seq_copy does), then the state sections
    (void)tid; (void)nt;
    SfJob *j = arg;
    RqSeq *s = j->s;
    const RqModel *m = s->m;
    int nkv = 2 * m->n_kvs;
    for (int it; (it = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED)) < nkv + j->nst;) {
        if (__atomic_load_n(&j->err, __ATOMIC_RELAXED)) continue;
        void *buf;
        size_t n;
        uint64_t off;
        if (it < nkv) {
            int l = it / 2, kv = it % 2;
            if (!j->wr) seq_kv_populate(s, j->nblk * ATT_P, it);
            buf = (char *)(kv ? s->value_cache : s->key_cache) + seq_kvb(s, (size_t)l * s->kv_len * m->kv_dim, kv);
            uint64_t bk = j->h->blk_bytes, bv = sf_blk_bytes(j->h->att, j->h->n_kv_heads, j->h->head_dim, 1);
            n = (size_t)j->nblk * (kv ? bv : bk);
            off = j->h->off_kv + (uint64_t)j->h->nblk * ((uint64_t)l * (bk + bv) + (kv ? bk : 0));
        } else {
            buf = j->st[it - nkv];
            n = j->h->ssm_stride;
            off = j->st_off[it - nkv];
        }
        if (sf_io(j->fd, j->wr, buf, n, off)) __atomic_store_n(&j->err, 1, __ATOMIC_RELAXED);
    }
}

static uint64_t sf_hash(const SeqFileHdr *h, const SeqFileExt *x, const SeqFileQ4e *q4, const int *tokens, const float *hs) {
    // version 1: the header (hash 0) and the tokens; version 2: + x + hs; version 3: + x + q4 + hs (if x->dim > 0)
    SeqFileHdr c = *h;
    c.hash = 0;
    uint64_t r = fnv1a64(1469598103934665603ull, &c, sizeof(c));
    if (h->version == SF_VERSION_H || h->version == SF_VERSION_Q4E) r = fnv1a64(r, x, sizeof(*x));
    if (h->version == SF_VERSION_Q4E) r = fnv1a64(r, q4, sizeof(*q4));
    r = fnv1a64(r, tokens, (size_t)h->len * sizeof(int));
    return (x->dim > 0 && hs) ? fnv1a64(r, hs, (size_t)x->dim * sizeof(float)) : r;
}

static void sf_header(const RqSeq *s, SeqFileHdr *h, SeqFileExt *x, SeqFileQ4e *q4) {
    // the header of s as it would be saved (the checkpoints held: taken, not being written); version 2 (x) for an MTP
    // view's sequence with the target's hidden state kept at its last row; version 3 (q4) for qwen4exp
    const RqModel *m = s->m;
    memset(h, 0, sizeof(*h));
    memset(x, 0, sizeof(*x));
    memset(q4, 0, sizeof(*q4));
    memcpy(h->magic, sf_magic, 8);
    h->version = m->q4e ? SF_VERSION_Q4E : SF_VERSION;
    h->endian = 0x01020304;
    h->model_fp = m->fp;
    h->n_attn = m->n_kvs;
    h->kv_dim = m->kv_dim;
    h->n_kv_heads = m->config.n_kv_heads;
    h->head_dim = m->config.head_dim;
    h->att_p = ATT_P;
    h->att_t = ATT_T;
    h->att = s->att;
    h->kv_esz = sf_esz(s->att, m->config.head_dim);
    h->n_lin = m->n_ssm;
    h->len = s->len;
    h->nblk = (s->len + ATT_P - 1) / ATT_P;
    h->nck = m->hy.on ? rq_seq_checkpoints(s, h->ck, RQ_SEQ_CK_MAX) : 0;
    h->ssm_bytes = s->ssm_bytes;
    h->ssm_stride = sf_round(s->ssm_bytes);
    h->blk_bytes = sf_blk_bytes(s->att, m->config.n_kv_heads, m->config.head_dim, 0);
    h->off_kv = SF_ALIGN + sf_round((uint64_t)s->len * sizeof(int));
    h->off_ssm = h->off_kv + (uint64_t)m->n_kvs * h->nblk * (h->blk_bytes + sf_blk_bytes(s->att, m->config.n_kv_heads, m->config.head_dim, 1));
    h->file_bytes = h->off_ssm + (m->hy.on ? (uint64_t)(1 + h->nck) * h->ssm_stride : 0);
    h->rng = s->rng;
    if (m->mtp_of && s->hprev && s->len > 0 && s->hpos == s->len - 1) {
        if (!m->q4e) h->version = SF_VERSION_H;
        x->hpos = s->hpos;
        x->dim = m->q4e ? m->q4e->hc * m->config.dim : m->config.dim;
        x->off_h = h->file_bytes;
        h->file_bytes = x->off_h + sf_round((uint64_t)x->dim * sizeof(float));
    }
    if (m->q4e && m->q4e->idx_kpool > 0 && m->n_kvs > 0) {
        q4->kpool = m->q4e->idx_kpool;
        q4->idx_dim = m->q4e->idx_head_dim;
        q4->n_pools = s->len / q4->kpool;
        if (q4->n_pools > 0) {
            q4->off_pool = h->file_bytes;
            uint64_t pbytes = (uint64_t)m->n_kvs * (uint64_t)q4->n_pools * (uint64_t)q4->idx_dim * sizeof(float);
            h->file_bytes = q4->off_pool + sf_round(pbytes);
        }
    }
}

static int sf_check(const RqModel *m, const SeqFileHdr *h, const SeqFileExt *x, const SeqFileQ4e *q4, uint64_t size) {
    // the header (and version 2/3 extensions) against the model (and itself): RQ_OK or RQ_ERR_MISMATCH.
    SeqFileHdr w;
    int v2 = h->version == SF_VERSION_H && m->mtp_of && !m->q4e;
    int v3 = h->version == SF_VERSION_Q4E && m->q4e != NULL;
    uint64_t exp_ssm = ((uint64_t)m->n_ssm * m->ssm_layer + sf_q4e_extra_floats(m)) * sizeof(float);
    if (memcmp(h->magic, sf_magic, 8) || ((h->version != SF_VERSION || m->q4e) && !v2 && !v3) || h->endian != 0x01020304 || h->model_fp != m->fp ||
        h->n_attn != m->n_kvs || h->kv_dim != m->kv_dim || h->n_kv_heads != m->config.n_kv_heads ||
        h->head_dim != m->config.head_dim || h->att_p != ATT_P || h->att_t != ATT_T || !kv_type_fits(h->att, h->head_dim) ||
        h->kv_esz != sf_esz(h->att, h->head_dim) || h->n_lin != (m->n_ssm) ||
        h->len < 1 || h->len > (m->ctx_max > m->config.seq_len ? m->ctx_max : m->config.seq_len) || h->nblk != (h->len + ATT_P - 1) / ATT_P ||
        h->nck < 0 || h->nck > RQ_SEQ_CK_MAX || (!m->hy.on && h->nck) ||
        h->ssm_bytes != exp_ssm)
        return RQ_ERR_MISMATCH;
    for (int i = 0; i < h->nck; i++)
        if (h->ck[i] < 0 || h->ck[i] > h->len || (i && h->ck[i] <= h->ck[i - 1])) return RQ_ERR_MISMATCH;
    // the derived fields: as sf_header computes them for this shape
    memset(&w, 0, sizeof(w));
    w.ssm_stride = sf_round(h->ssm_bytes);
    w.blk_bytes = sf_blk_bytes(h->att, h->n_kv_heads, h->head_dim, 0);
    w.off_kv = SF_ALIGN + sf_round((uint64_t)h->len * sizeof(int));
    w.off_ssm = w.off_kv + (uint64_t)h->n_attn * h->nblk * (w.blk_bytes + sf_blk_bytes(h->att, h->n_kv_heads, h->head_dim, 1));
    w.file_bytes = w.off_ssm + (m->hy.on ? (uint64_t)(1 + h->nck) * w.ssm_stride : 0);
    if (v2 || (v3 && x->dim > 0)) {
        int exp_dim = m->q4e ? m->q4e->hc * m->config.dim : m->config.dim;
        if (!m->mtp_of || x->hpos != h->len - 1 || x->dim != exp_dim || x->off_h != w.file_bytes) return RQ_ERR_MISMATCH;
        w.file_bytes = x->off_h + sf_round((uint64_t)x->dim * sizeof(float));
    }
    if (v3 && m->q4e->idx_kpool > 0 && m->n_kvs > 0) {
        int exp_pools = h->len / m->q4e->idx_kpool;
        if (q4->kpool != m->q4e->idx_kpool || q4->idx_dim != m->q4e->idx_head_dim || q4->n_pools != exp_pools)
            return RQ_ERR_MISMATCH;
        if (q4->n_pools > 0) {
            if (q4->off_pool != w.file_bytes) return RQ_ERR_MISMATCH;
            uint64_t pbytes = (uint64_t)m->n_kvs * (uint64_t)q4->n_pools * (uint64_t)q4->idx_dim * sizeof(float);
            w.file_bytes = q4->off_pool + sf_round(pbytes);
        }
    }
    if (h->ssm_stride != w.ssm_stride || h->blk_bytes != w.blk_bytes || h->off_kv != w.off_kv ||
        h->off_ssm != w.off_ssm || h->file_bytes != w.file_bytes || size != h->file_bytes)
        return RQ_ERR_MISMATCH;
    return RQ_OK;
}

static int sf_read_head(const RqModel *m, const char *path, int *fd, SeqFileHdr *h, SeqFileExt *x, SeqFileQ4e *q4, char **buf, size_t *bufn) {
    struct stat st;
    size_t bn = SF_ALIGN, hn = 0;
    int e = RQ_ERR_IO;
    char *b = NULL;
    *buf = NULL;
    if ((*fd = sf_open(path, 0)) < 0) return RQ_ERR_IO;
    if (!(b = alloc_big(bn))) { e = RQ_ERR_NOMEM; goto fail; }
    if (fstat(*fd, &st) || (uint64_t)st.st_size < SF_ALIGN || sf_io(*fd, 0, b, SF_ALIGN, 0)) goto fail;
    memcpy(h, b, sizeof(*h));
    memcpy(x, b + sizeof(*h), sizeof(*x));
    memcpy(q4, b + sizeof(*h) + sizeof(*x), sizeof(*q4));
    if ((e = sf_check(m, h, x, q4, (uint64_t)st.st_size)) != RQ_OK) goto fail;
    if (h->version == SF_VERSION_H || (h->version == SF_VERSION_Q4E && x->dim > 0)) hn = sf_round((uint64_t)x->dim * sizeof(float));
    else memset(x, 0, sizeof(*x));
    if (h->version != SF_VERSION_Q4E) memset(q4, 0, sizeof(*q4));
    free_big(b, bn);
    bn = h->off_kv + hn;
    if (!(b = alloc_big(bn))) { e = RQ_ERR_NOMEM; goto fail; }
    e = RQ_ERR_IO;
    if (sf_io(*fd, 0, b, h->off_kv, 0) || (hn && sf_io(*fd, 0, b + h->off_kv, hn, x->off_h))) goto fail;
    e = RQ_ERR_MISMATCH;
    if (sf_hash(h, x, q4, (const int *)(b + SF_ALIGN), hn ? (const float *)(b + h->off_kv) : NULL) != h->hash) goto fail;
    *buf = b;
    *bufn = bn;
    return RQ_OK;
fail:
    free_big(b, bn);
    close(*fd);
    *fd = -1;
    return e;
}

int rq_seq_save(const RqSeq *s, const char *path) {
    if (!s || !path || s->len < 1) return RQ_ERR_ARG;
    if (s->m && (s->m->ink || s->m->m5)) return RQ_ERR_STATE; // (no file format for Inkling's conv histories or Mistral 5's indexer K cache)
    SeqFileHdr h;
    SeqFileExt x;
    SeqFileQ4e q4;
    sf_header(s, &h, &x, &q4);
    size_t pl = strlen(path), hn = x.dim > 0 ? sf_round((uint64_t)x.dim * sizeof(float)) : 0;
    uint64_t pn = q4.n_pools > 0 ? sf_round((uint64_t)h.n_attn * (uint64_t)q4.n_pools * (uint64_t)q4.idx_dim * sizeof(float)) : 0;
    char *tmp = malloc(pl + 5);
    char *b = alloc_big(h.off_kv + hn);
    char *pb = pn ? alloc_big(pn) : NULL;
    int e = RQ_ERR_NOMEM, fd = -1;
    if (!tmp || !b || (pn && !pb)) goto done;
    memcpy(tmp, path, pl);
    memcpy(tmp + pl, ".tmp", 5);
    e = RQ_ERR_IO;
    if ((fd = sf_open(tmp, 1)) < 0) goto done;
#if defined __linux__
    // the blocks up front: a full disk fails here, before anything is written
    if (posix_fallocate(fd, 0, (off_t)h.file_bytes)) goto fail;
#else
    if (ftruncate(fd, (off_t)h.file_bytes)) goto fail;
#endif
    memcpy(b + SF_ALIGN, s->tokens, (size_t)s->len * sizeof(int));
    if (hn) memcpy(b + h.off_kv, s->hprev, (size_t)x.dim * sizeof(float));
    if (h.version == SF_VERSION_H || h.version == SF_VERSION_Q4E)
        memcpy(b + sizeof(h), &x, sizeof(x));
    if (h.version == SF_VERSION_Q4E)
        memcpy(b + sizeof(h) + sizeof(x), &q4, sizeof(q4));
    h.hash = sf_hash(&h, &x, &q4, s->tokens, hn ? s->hprev : NULL);
    memcpy(b, &h, sizeof(h));
    if (pn && s->q4e_idx_pool) {
        size_t cap_pools = (size_t)(s->cap / q4.kpool + 1);
        size_t row_bytes = (size_t)q4.n_pools * (size_t)q4.idx_dim * sizeof(float);
        for (int ai = 0; ai < h.n_attn; ai++)
            memcpy(pb + (size_t)ai * row_bytes,
                   s->q4e_idx_pool + (size_t)ai * cap_pools * (size_t)q4.idx_dim, row_bytes);
    }
    SfJob j = { fd, 1, h.nblk, 0, 0, 0, (RqSeq *)s, &h, { 0 }, { 0 } };
    if (s->m->hy.on) { // the state, then the checkpoints by their lengths
        j.st[0] = s->ssm;
        j.st_off[0] = h.off_ssm;
        for (int i = 0; i < h.nck; i++) {
            int k = 0;
            while (s->ck[k].pos != h.ck[i] || s->ck[k].wr) k++;
            j.st[1 + i] = s->ck[k].st;
            j.st_off[1 + i] = h.off_ssm + (uint64_t)(1 + i) * h.ssm_stride;
        }
        j.nst = 1 + h.nck;
    }
    if (sf_io(fd, 1, b, h.off_kv, 0) || (hn && sf_io(fd, 1, b + h.off_kv, hn, x.off_h)) ||
        (pn && sf_io(fd, 1, pb, pn, q4.off_pool))) goto fail;
    rq_parallel(sf_worker, &j);
    if (j.err || fdatasync(fd)) goto fail;
#if defined POSIX_FADV_DONTNEED
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); // (a buffered write: its pages out of the page cache)
#endif
    if (close(fd)) { fd = -1; goto fail; }
    fd = -1;
    if (rename(tmp, path)) goto fail;
    e = RQ_OK;
    goto done;
fail:
    if (fd >= 0) close(fd);
    fd = -1;
    unlink(tmp);
done:
    if (fd >= 0) close(fd);
    free(tmp);
    free_big(b, h.off_kv + hn);
    free_big(pb, pn);
    return e;
}

long long rq_seq_save_bytes(const RqSeq *s) {
    SeqFileHdr h;
    SeqFileExt x;
    SeqFileQ4e q4;
    if (!s || s->len < 1) return 0;
    sf_header(s, &h, &x, &q4);
    return (long long)h.file_bytes;
}

int rq_seq_file_info(const RqModel *m, const char *path, RqSeqFile *info, int **tokens) {
    if (!m || !path || !info) return RQ_ERR_ARG;
    SeqFileHdr h;
    SeqFileExt x;
    SeqFileQ4e q4;
    char *b;
    size_t bn;
    int fd, e = sf_read_head(m, path, &fd, &h, &x, &q4, &b, &bn);
    if (e != RQ_OK) return e;
    close(fd);
    memset(info, 0, sizeof(*info));
    info->len = h.len;
    info->kv_type = h.att;
    info->linear = h.n_lin > 0;
    info->n_ck = h.nck;
    memcpy(info->ck, h.ck, (size_t)h.nck * sizeof(int));
    info->bytes = (long long)h.file_bytes;
    if (tokens) {
        if (!(*tokens = malloc((size_t)h.len * sizeof(int)))) e = RQ_ERR_NOMEM;
        else memcpy(*tokens, b + SF_ALIGN, (size_t)h.len * sizeof(int));
    }
    free_big(b, bn);
    return e;
}

int rq_seq_load(RqSeq *dst, const char *path, int n) {
    if (!dst || !path || n < 0 || n > dst->cap) return RQ_ERR_ARG;
    const RqModel *m = dst->m;
    if (m && (m->ink || m->m5)) return RQ_ERR_STATE;
    SeqFileHdr h;
    SeqFileExt x;
    SeqFileQ4e q4;
    char *b;
    size_t bn;
    int fd, e = sf_read_head(m, path, &fd, &h, &x, &q4, &b, &bn);
    if (e != RQ_OK) return e;
    RqSeqFile f = { h.len, h.att, h.n_lin > 0, h.nck, { 0 }, (long long)h.file_bytes };
    memcpy(f.ck, h.ck, (size_t)h.nck * sizeof(int));
    int L = rq_seq_file_keep(&f, n);
    if (h.att != dst->att) e = RQ_ERR_MISMATCH;
    else if (n > h.len) e = RQ_ERR_ARG;
    if (e != RQ_OK) goto done;
    rq_seq_reset(dst); // (Qwen3.5: no checkpoints, none pending)
    SfJob j = { fd, 0, (L + ATT_P - 1) / ATT_P, 0, 0, 0, dst, &h, { 0 }, { 0 } };
    seq_hwm(dst, L); // (before the writes: an I/O error leaves them touched)
    if (m->hy.on && L > 0) {
        // the state at L: the saved one (L the saved length) or the checkpoint there; the saved checkpoints at or
        // below L into dst's slots (the highest ones if fewer slots)
        int k = 0, top = 0;
        while (top < h.nck && h.ck[top] <= L) top++;
        j.st[0] = dst->ssm;
        j.st_off[0] = h.off_ssm + (L == h.len ? 0 : (uint64_t)top * h.ssm_stride); // (h.ck[top - 1] == L then)
        for (int i = top - dst->nck > 0 ? top - dst->nck : 0; i < top; i++, k++) {
            if (!dst->ck[k].st && !(dst->ck[k].st = alloc_big(dst->ssm_bytes))) { e = RQ_ERR_NOMEM; goto done; }
            j.st[1 + k] = dst->ck[k].st;
            j.st_off[1 + k] = h.off_ssm + (uint64_t)(1 + i) * h.ssm_stride;
        }
        j.nst = 1 + k;
        rq_parallel(sf_worker, &j);
        if (j.err) { e = RQ_ERR_IO; goto done; }
        for (int i = top - k, q = 0; q < k; i++, q++) {
            dst->ck[q].pos = h.ck[i];
            dst->ck[q].rows = dst->ck[q].wr = 0;
        }
    } else if (L > 0) {
        rq_parallel(sf_worker, &j);
        if (j.err) { e = RQ_ERR_IO; goto done; }
    }
    memcpy(dst->tokens, b + SF_ALIGN, (size_t)L * sizeof(int));
    seq_grow(dst, L);
    dst->rng = h.rng;
    dst->hvalid = L; // (an MTP view's: every row taken as final, internal.h)
    if ((h.version == SF_VERSION_H || h.version == SF_VERSION_Q4E) && x.dim > 0 && L == h.len && dst->hprev) {
        memcpy(dst->hprev, b + h.off_kv, (size_t)x.dim * sizeof(float));
        dst->hpos = x.hpos;
    }
    if (h.version == SF_VERSION_Q4E && q4.n_pools > 0 && L >= q4.kpool) {
        int load_pools = L / q4.kpool;
        if (load_pools > q4.n_pools) load_pools = q4.n_pools;
        size_t cap_pools = (size_t)(dst->cap / q4.kpool + 1);
        size_t pneed = (size_t)h.n_attn * cap_pools * (size_t)q4.idx_dim;
        if (!dst->q4e_idx_pool || dst->q4e_idx_pool_n < pneed) {
            free(dst->q4e_idx_pool);
            dst->q4e_idx_pool = calloc(pneed ? pneed : 1, sizeof(float));
            dst->q4e_idx_pool_n = dst->q4e_idx_pool ? pneed : 0;
        }
        uint64_t pn = sf_round((uint64_t)h.n_attn * (uint64_t)q4.n_pools * (uint64_t)q4.idx_dim * sizeof(float));
        char *pb = dst->q4e_idx_pool ? alloc_big(pn) : NULL;
        if (!dst->q4e_idx_pool || !pb) { e = RQ_ERR_NOMEM; free_big(pb, pn); goto done; }
        if (sf_io(fd, 0, pb, pn, q4.off_pool)) { e = RQ_ERR_IO; free_big(pb, pn); goto done; }
        size_t src_stride = (size_t)q4.n_pools * (size_t)q4.idx_dim * sizeof(float);
        size_t copy_bytes = (size_t)load_pools * (size_t)q4.idx_dim * sizeof(float);
        for (int ai = 0; ai < h.n_attn; ai++)
            memcpy(dst->q4e_idx_pool + (size_t)ai * cap_pools * (size_t)q4.idx_dim,
                   pb + (size_t)ai * src_stride, copy_bytes);
        free_big(pb, pn);
    }
done:
    if (e == RQ_ERR_IO) rq_seq_reset(dst);
    close(fd);
    free_big(b, bn);
    return e;
}

#else // _WIN32: not supported

int rq_seq_save(const RqSeq *s, const char *path) { (void)s; (void)path; return RQ_ERR_STATE; }
long long rq_seq_save_bytes(const RqSeq *s) { (void)s; return 0; }
int rq_seq_file_info(const RqModel *m, const char *path, RqSeqFile *info, int **tokens) {
    (void)m; (void)path; (void)info; (void)tokens;
    return RQ_ERR_STATE;
}
int rq_seq_load(RqSeq *dst, const char *path, int n) { (void)dst; (void)path; (void)n; return RQ_ERR_STATE; }

#endif

int rq_seq_file_keep(const RqSeqFile *f, int n) {
    n = n < 0 ? 0 : n > f->len ? f->len : n;
    if (!f->linear || n == f->len) return n;
    int k = 0;
    for (int i = 0; i < f->n_ck; i++)
        if (f->ck[i] <= n) k = f->ck[i];
    return k;
}
