// IQ4_NL and Q2_0 (src/iquants.h: the block formats of 32 / 64 values, INK.2) on the AVX-512 build: a unit test.
// On random blocks of both types (random fp16 d incl. zero, subnormal and negative; every bit pattern of the codes):
//  - the repacked layout (iq_pack_blocks) dequantized by iq_packed_row == iq_dequant_row on the file's blocks == the
//    test's own decode of the format (ggml's dequantize_row_iq4_nl / _q2_0), bitwise;
//  - the generic definition iq_dot (iq64_dot) == the test's own dot product written from the file's blocks (T = sum v xq in
//    int32, val = val + (D xs) T, fp32 each operation rounded), for 1 .. 77 activation rows, bitwise;
//  - the AVX-512 GEMV / small-batch kernels (iq_rows, iqf_rows) and the tiled GEMM (iqx_gemm_item, iqf_gemm_item: the
//    forward pass's paths) == iq_dot, bitwise; odd 16-row block counts, k = 64 .. 2304 (1152: Inkling-2-Mini's ffn_down_exps).
// A matrix with k % 256 != 0 is the point: the other i-quants' super-blocks are 256 values.
// Without GWENEDEG_VNNI (generic build) only the first two checks run (iq_rows is iq_dot's loop then).
// With an argument: tests/golden/dequant/nl_blocks.bin (tests/make_dequant_golden.py --nl) is checked first.
// Build: make iq64-test  (build/iq64_test; OMP_NUM_THREADS threads)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
#ifdef __AVX512F__
#include "../../src/kernels_avx512.h"
#endif
#include "../../src/iquants.h"

int rq_iq_gather = 0;

static uint32_t rs = 777;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

static uint16_t rnd_d(void) {
    // a finite fp16: mostly exponents 8..14, sometimes zero / subnormal / the largest, either sign
    uint32_t r = rnd() % 16, m = rnd() & 0x3ff, sg = (rnd() & 1) << 15;
    if (r == 0) return (uint16_t)sg;                          // +-0
    if (r == 1) return (uint16_t)(sg | m);                    // subnormal
    if (r == 2) return (uint16_t)(sg | 0x7bff);               // the largest finite
    return (uint16_t)(sg | ((rnd() % 7 + 8) << 10) | m);
}

static void rand_blocks(int type, uint8_t *b, size_t nsb) {
    // nsb super-blocks (64 values) of the file
    int bb = iq_block_bytes(type);
    for (size_t i = 0; i < nsb * bb; i++) b[i] = (uint8_t)rnd();
    for (size_t i = 0; i < nsb; i++) {
        uint8_t *p = b + i * bb;
        for (int h = 0; h < (type == GGML_IQ4_NL ? 2 : 1); h++) {
            uint16_t d = rnd_d();
            memcpy(p + 18 * h, &d, 2);
        }
    }
}

// the test's own decode of the file's formats (ggml's: dequantize_row_iq4_nl / dequantize_row_q2_0), for the group g (32
// values) of a row: value i
static int v_of(int type, const uint8_t *row, int g, int i, float *d) {
    if (type == GGML_IQ4_NL) {
        const uint8_t *b = row + 18 * g;
        uint16_t h;
        memcpy(&h, b, 2);
        *d = fp16_to_f32(h);
        return kvalues_iq4nl[i < 16 ? b[2 + i] & 15 : b[2 + i - 16] >> 4];
    }
    const uint8_t *b = row + 18 * (g / 2);
    uint16_t h;
    memcpy(&h, b, 2);
    *d = fp16_to_f32(h);
    int j = 32 * (g % 2) + i;
    return ((b[2 + j / 4] >> 2 * (j % 4)) & 3) - 1;
}

KQ_EXACT static void ref_dot(int type, float *val, const uint8_t *row, int k, const int8_t *xq, const float *xs) { RQ_FP_EXACT
    // one row . one activation row, from the file's blocks
    float v = 0.0f;
    for (int g = 0; g < k / 32; g++) {
        int32_t T = 0;
        float d = 0;
        for (int i = 0; i < 32; i++) {
            int w = v_of(type, row, g, i, &d);
            T += w * xq[32 * g + i];
        }
        v = v + (d * xs[g]) * (float)T;
    }
    *val = v;
}

static void rand_act(int8_t *xq, float *xs, int32_t *c16, int nb, int k, int extreme) {
    for (size_t i = 0; i < (size_t)nb * k; i++)
        xq[i] = extreme ? (int8_t)(rnd() & 1 ? 127 : -128) : (int8_t)(rnd() % 255 - 127);
    for (size_t i = 0; i < (size_t)nb * k / 32; i++) xs[i] = (float)(rnd() % 10000 + 1) * 1e-5f;
#ifdef GWENEDEG_IQX
    for (int b = 0; b < nb; b++) kq512_c16(c16 + (size_t)b * (k / 16), xq + (size_t)b * k, k);
#else
    (void)c16;
#endif
}

#ifdef IQX_SCRATCH
static void run_gemm(int act256, int type, float *y, int d, const int8_t *xq, int k, const float *xs, const int32_t *c16, int nb,
                     const uint8_t *kp, uint8_t *scr, size_t scr_bytes) {
    // the forward pass's tiled GEMM: (32-row tile, chunk of nbi rows) items, a tile's chunks claimed together
    int nt = omp_get_max_threads(), ntile = (d / 16 + 1) / 2;
    int nbi = iqx_nb(nb, ntile, nt), nchunk = (nb + nbi - 1) / nbi;
    #pragma omp parallel
    {
        uint8_t *s = scr + (size_t)omp_get_thread_num() * scr_bytes;
        const void *last = NULL;
        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < ntile; t++)
            for (int c = 0; c < nchunk; c++)
                (act256 ? iqf_gemm_item : iqx_gemm_item)(y, d, kp, type, d, t, c, nbi, xq, xs, k, nb, k, c16, s, &last);
    }
}
#endif

static int test(int type, int d, int k, int nb, int extreme) {
    int nsb = k / 64, fail = 0;
    size_t rowb = (size_t)nsb * iq_block_bytes(type);
    uint8_t *src = malloc((size_t)d * rowb), *kp = aligned_alloc(64, (iq_size(type, d, k) + 63) / 64 * 64);
    rand_blocks(type, src, (size_t)d * nsb);
    for (size_t i = 0; i < (size_t)d * nsb; i++)
        if (!iq_block_ok(type, src + i * iq_block_bytes(type))) { printf("FAIL %s: iq_block_ok refuses a finite block\n", iq_name(type)); fail = 1; }
    iq_pack_blocks(type, kp, src, d / KQ_ROWS, k);
    // dequantization: the file's blocks, the repacked layout, the test's decode
    float *a = malloc(sizeof(float) * k), *b = malloc(sizeof(float) * k);
    for (int r = 0; r < d && !fail; r++) {
        iq_dequant_row(type, src + (size_t)r * rowb, k, a);
        iq_packed_row(type, kp, r, k, b);
        for (int i = 0; i < k; i++) {
            float dd, w = (float)v_of(type, src + (size_t)r * rowb, i / 32, i % 32, &dd) * dd;
            if (memcmp(&a[i], &w, 4) || memcmp(&b[i], &w, 4)) {
                printf("FAIL %-6s d %d k %d: dequant row %d value %d: blocks %a, packed %a, own %a\n", iq_name(type), d, k, r, i, a[i], b[i], w);
                fail = 1;
                break;
            }
        }
    }
    free(a); free(b);
    int8_t *xq = malloc((size_t)nb * k);
    float *xs = malloc(sizeof(float) * nb * k / 32), *y[4];
    int32_t *c16 = malloc(sizeof(int32_t) * ((size_t)nb * k / 16 + 1));
    for (int i = 0; i < 4; i++) y[i] = malloc(sizeof(float) * nb * d);
    rand_act(xq, xs, c16, nb, k, extreme);
    // the definition (iq_dot, generic) == the dot product of the file's blocks
    float *ref = malloc(sizeof(float) * nb * d);
    for (int c = 0; c < nb; c++)
        for (int r = 0; r < d; r++)
            ref_dot(type, &ref[(size_t)c * d + r], src + (size_t)r * rowb, k, xq + (size_t)c * k, xs + (size_t)c * (k / 32));
    for (int rb = 0; rb < d / KQ_ROWS; rb++)
        for (int c = 0; c < nb; c += KQ_NC)
            iq_dot(type, y[0] + (size_t)c * d + rb * KQ_ROWS, d, kp + (size_t)rb * nsb * iq_sb_bytes(type), k,
                   nb - c < KQ_NC ? nb - c : KQ_NC, xq + (size_t)c * k, k, xs + (size_t)c * k / 32, k / 32);
    if (memcmp(ref, y[0], sizeof(float) * nb * d)) {
        printf("FAIL %-6s d %d k %d nb %d: iq_dot != the dot product of the file's blocks\n", iq_name(type), d, k, nb);
        fail = 1;
    }
    // iq_dot's other entry (--act256's definition: IQ4_NL / Q2_0 have no per-256 fold) and the kernels
    for (int rb = 0; rb < d / KQ_ROWS; rb++)
        for (int c = 0; c < nb; c += KQ_NC)
            iqf_dot(type, y[1] + (size_t)c * d + rb * KQ_ROWS, d, kp + (size_t)rb * nsb * iq_sb_bytes(type), k,
                    nb - c < KQ_NC ? nb - c : KQ_NC, xq + (size_t)c * k, k, xs + (size_t)c * k / 32, k / 32);
    if (memcmp(y[0], y[1], sizeof(float) * nb * d)) {
        printf("FAIL %-6s d %d k %d nb %d: iqf_dot != iq_dot\n", iq_name(type), d, k, nb);
        fail = 1;
    }
    for (int f = 0; f < 2; f++) { // iq_rows, iqf_rows over 16-row blocks, a few at a time (the forward pass's path before the GEMM)
        memset(y[2], 0xff, sizeof(float) * nb * d);
        int nblk = d / KQ_ROWS;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int rb = 0; rb < nblk; rb++)
            (f ? iqf_rows : iq_rows)(type, y[2], d, xq, k, xs, c16, nb, kp, k, rb, rb + 1);
        if (memcmp(y[0], y[2], sizeof(float) * nb * d)) {
            printf("FAIL %-6s d %d k %d nb %d: %s != iq_dot\n", iq_name(type), d, k, nb, f ? "iqf_rows" : "iq_rows");
            fail = 1;
        }
    }
#ifdef IQX_SCRATCH
    for (int f = 0; f < 2; f++) {
        int nt = omp_get_max_threads();
        size_t sb = (IQX_SCRATCH(k) + 63) / 64 * 64;
        uint8_t *scr = aligned_alloc(64, sb * nt);
        memset(y[3], 0xff, sizeof(float) * nb * d);
        run_gemm(f, type, y[3], d, xq, k, xs, c16, nb, kp, scr, sb);
        free(scr);
        if (memcmp(y[0], y[3], sizeof(float) * nb * d)) {
            printf("FAIL %-6s d %d k %d nb %d: %s != iq_dot\n", iq_name(type), d, k, nb, f ? "iqf_gemm_item" : "iqx_gemm_item");
            fail = 1;
        }
    }
#endif
    if (!fail) printf("ok   %-6s d %4d k %5d nb %2d%s\n", iq_name(type), d, k, nb, extreme ? " (x = 127 / -128)" : "");
    free(src); free(kp); free(xq); free(xs); free(c16); free(ref);
    for (int i = 0; i < 4; i++) free(y[i]);
    return fail;
}

static int golden(const char *path) {
    // tests/golden/dequant/nl_blocks.bin (tests/make_dequant_golden.py --nl: raw blocks of Inkling-2-Mini's ffn_down_exps and
    // random ones, the float32 rows of an independent numpy dequantization): iq_dequant_row on the blocks and
    // iq_packed_row on the repacked layout (iq_pack_blocks) == the golden rows, bitwise
    FILE *f = fopen(path, "rb");
    if (!f) { printf("FAIL: cannot open %s\n", path); return 1; }
    int32_t n, fails = 0;
    if (fread(&n, 4, 1, f) != 1) { fclose(f); return 1; }
    for (int c = 0; c < n; c++) {
        int32_t h[3];
        if (fread(h, 4, 3, f) != 3) { fails++; break; }
        int type = h[0], nr = h[1], nc = h[2];
        size_t rowb = (size_t)nc / 64 * iq_block_bytes(type);
        uint8_t *raw = malloc(nr * rowb), *kp = aligned_alloc(64, (iq_size(type, nr, nc) + 63) / 64 * 64);
        float *want = malloc(sizeof(float) * nr * nc), *a = malloc(sizeof(float) * nc), *b = malloc(sizeof(float) * nc);
        if (fread(raw, 1, nr * rowb, f) != nr * rowb || fread(want, 4, (size_t)nr * nc, f) != (size_t)nr * nc) { fails++; break; }
        iq_pack_blocks(type, kp, raw, nr / KQ_ROWS, nc);
        int bad = 0;
        for (int r = 0; r < nr; r++) {
            iq_dequant_row(type, raw + r * rowb, nc, a);
            iq_packed_row(type, kp, r, nc, b);
            for (int i = 0; i < nc; i++)
                if (memcmp(&a[i], &want[(size_t)r * nc + i], 4) || memcmp(&b[i], &want[(size_t)r * nc + i], 4)) {
                    if (!bad) printf("FAIL golden case %d %s row %d value %d: blocks %a packed %a want %a\n", c, iq_name(type), r, i, a[i], b[i], want[(size_t)r * nc + i]);
                    bad = 1;
                }
        }
        if (!bad) printf("ok   golden %-6s %d x %d\n", iq_name(type), nr, nc);
        fails += bad;
        free(raw); free(kp); free(want); free(a); free(b);
    }
    fclose(f);
    return fails;
}

int main(int argc, char **argv) {
    int fails = 0;
    if (argc > 1) fails += golden(argv[1]);
    const int types[] = { GGML_IQ4_NL, GGML_Q2_0 };
    const int nbs[] = { 1, 2, 3, 7, 8, 9, 13, 24, 32, 41, 64, 77 };
    for (int ti = 0; ti < 2; ti++) {
        int type = types[ti];
        if (!iq_type(type) || !iq_is64(type) || iq_unit(type) != 64 || lq_unit(type) != 64) { printf("FAIL %s: iq_type / iq_unit\n", iq_name(type)); fails++; }
        for (size_t j = 0; j < sizeof(nbs) / sizeof(nbs[0]); j++) fails += test(type, 48, 1152, nbs[j], 0);
        fails += test(type, 16, 64, 1, 0);        // the smallest: one 16-row block, one super-block
        fails += test(type, 16, 64, 77, 0);
        fails += test(type, 80, 640, 9, 0);
        fails += test(type, 48, 1152, 5, 1);      // the extreme activations
        fails += test(type, 48, 1152, 41, 1);
        fails += test(type, 32, 2304, 9, 0);
        fails += test(type, 2304, 1152, 3, 0);    // an Inkling-2-Mini expert's ffn_down (d 2304, k 1152)
        fails += test(type, 2304, 1152, 64, 0);
        fails += test(type, 1152, 2304, 33, 0);   // ... and the gate / up: k 2304
        fails += test(type, 32, 17408, 9, 0);
    }
    printf(fails ? "%d FAILED\n" : "all ok\n", fails);
    return fails != 0;
}
