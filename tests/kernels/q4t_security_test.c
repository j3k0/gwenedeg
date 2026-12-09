/* Q4T loader hardening: caller-sized dequantization and header validation.
 * Built with ASan/UBSan by make q4t-security-test. The ncols=4096 case is the original heap-overflow reproduction.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../src/q4t_kern.h"

static int fail;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); fail = 1; } } while (0)

int main(void) {
    const int M = 16, K = 64;
    size_t sz = q4t_tensor_bytes(M, K);
    uint8_t *buf = aligned_alloc(64, (sz + 63) / 64 * 64);
    int8_t lut[16];
    for (int i = 0; i < 16; i++) lut[i] = (int8_t)(i - 8);
    q4t_init_header(buf, M, K, lut);
    CHECK(q4t_header_ok(buf, M, K));

    // The file says 4096 columns, the model/caller has 64: no tile reads or writes past the 64-float output.
    Q4tHeader *H = (Q4tHeader *)buf;
    H->ncols = 4096;
    CHECK(!q4t_header_ok(buf, M, K));
    float *y = malloc(K * sizeof(float) + 64);
    memset(y, 0, K * sizeof(float));
    memset((uint8_t *)y + K * sizeof(float), 0xa5, 64);
    q4t_dequant_row(buf, 0, K, y);
    for (int i = 0; i < 64; i++) CHECK(*((uint8_t *)y + K * sizeof(float) + i) == 0xa5);

    struct { int field; uint32_t value; } bad[] = {
        { 0, 0 }, // magic
        { 1, 2 }, // version
        { 2, 99 }, // nrows
        { 3, 99 }, // ncols (also checked above)
        { 4, 2 }, // unknown flags
        { 5, 0 }, // LUT -128
        { 6, 1 }, // reserved byte
    };
    for (unsigned i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        q4t_init_header(buf, M, K, lut);
        H = (Q4tHeader *)buf;
        switch (bad[i].field) {
        case 0: H->magic[0] = 'X'; break;
        case 1: H->version = (uint16_t)bad[i].value; break;
        case 2: H->nrows = bad[i].value; break;
        case 3: H->ncols = bad[i].value; break;
        case 4: H->flags = (uint16_t)bad[i].value; break;
        case 5: H->lut[0] = (int8_t)-128; break;
        default: H->reserved[7] = 1; break;
        }
        CHECK(!q4t_header_ok(buf, M, K));
    }
    free(y);
    free(buf);
    puts(fail ? "FAIL" : "PASS");
    return fail;
}
