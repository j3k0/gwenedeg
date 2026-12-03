/* Minimal read-only safetensors reader (mmap + src/json.h), used for Looped-Qwen3.8-Flash-Next
 * FP32 adapter overlays. Included by model.c.
 */
#ifndef GWENEDEG_SAFETENSORS_H
#define GWENEDEG_SAFETENSORS_H

#include "json.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    void *map;
    size_t file_size;
    size_t data_off;
    JsDoc *hdr_doc;
    const Js *hdr;
} StFile;

static void st_close(StFile *sf) {
    if (!sf) return;
    if (sf->hdr_doc) json_free(sf->hdr_doc);
#ifdef _WIN32
    free(sf->map);
#else
    if (sf->map && sf->map != MAP_FAILED) munmap(sf->map, sf->file_size);
#endif
    memset(sf, 0, sizeof(*sf));
}

static int st_open(StFile *sf, const char *path, char *err, size_t errlen) {
    memset(sf, 0, sizeof(*sf));
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "cannot open safetensors %s", path);
        return 0;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        snprintf(err, errlen, "cannot seek %s", path);
        return 0;
    }
    long sz = ftell(f);
    if (sz < 16) {
        fclose(f);
        snprintf(err, errlen, "safetensors %s too small (%ld bytes)", path, sz);
        return 0;
    }
    sf->file_size = (size_t)sz;
#ifdef _WIN32
    fseek(f, 0, SEEK_SET);
    sf->map = malloc(sf->file_size);
    if (!sf->map || fread(sf->map, 1, sf->file_size, f) != sf->file_size) {
        fclose(f);
        st_close(sf);
        snprintf(err, errlen, "failed to read %s", path);
        return 0;
    }
#else
    sf->map = mmap(NULL, sf->file_size, PROT_READ, MAP_PRIVATE, fileno(f), 0);
    if (sf->map == MAP_FAILED) {
        sf->map = NULL;
        fclose(f);
        snprintf(err, errlen, "mmap failed for %s", path);
        return 0;
    }
#endif
    fclose(f);

    uint64_t hdr_len = 0;
    memcpy(&hdr_len, sf->map, 8);
    if (hdr_len == 0 || hdr_len > sf->file_size - 8 || hdr_len > (64u << 20)) {
        st_close(sf);
        snprintf(err, errlen, "invalid safetensors header length in %s", path);
        return 0;
    }
    sf->data_off = 8 + (size_t)hdr_len;
    char jerr[128] = {0};
    sf->hdr_doc = json_parse((const char *)sf->map + 8, (size_t)hdr_len, jerr, sizeof(jerr));
    if (!sf->hdr_doc) {
        st_close(sf);
        snprintf(err, errlen, "safetensors JSON header error in %s: %s", path, jerr);
        return 0;
    }
    sf->hdr = json_root(sf->hdr_doc);
    if (!sf->hdr || sf->hdr->t != JS_OBJ) {
        st_close(sf);
        snprintf(err, errlen, "safetensors header is not a JSON object in %s", path);
        return 0;
    }
    return 1;
}

/* Look up an F32 tensor by name. Returns pointer into mmap'd payload or NULL if absent.
 * If shape_out != NULL and ndim_out != NULL, writes shape (up to 4 dims).
 * If expected_nelem > 0, sets *bad = 1 on dtype/size mismatch.
 */
static const float *st_get_f32(const StFile *sf, const char *name,
                               int64_t *shape_out, int *ndim_out,
                               size_t expected_nelem, int *bad) {
    if (bad) *bad = 0;
    const Js *entry = json_get(sf->hdr, name);
    if (!entry || entry->t != JS_OBJ) return NULL;
    const Js *dt = json_get(entry, "dtype");
    const Js *sh = json_get(entry, "shape");
    const Js *of = json_get(entry, "data_offsets");
    if (!dt || !json_str_eq(dt, "F32") || !sh || sh->t != JS_ARR || !of || of->t != JS_ARR || of->n != 2) {
        if (bad) *bad = 1;
        return NULL;
    }
    long long o0 = 0, o1 = 0;
    if (!json_is_int(of->v[0], &o0) || !json_is_int(of->v[1], &o1) || o0 < 0 || o1 < o0 ||
        sf->data_off + (size_t)o1 > sf->file_size) {
        if (bad) *bad = 1;
        return NULL;
    }
    size_t nelem = 1;
    int nd = sh->n;
    if (ndim_out) *ndim_out = nd;
    for (int i = 0; i < nd; i++) {
        long long d = 0;
        if (!json_is_int(sh->v[i], &d) || d <= 0) {
            if (bad) *bad = 1;
            return NULL;
        }
        nelem *= (size_t)d;
        if (shape_out && i < 4) shape_out[i] = (int64_t)d;
    }
    if ((size_t)(o1 - o0) != nelem * sizeof(float)) {
        if (bad) *bad = 1;
        return NULL;
    }
    if (expected_nelem > 0 && nelem != expected_nelem) {
        if (bad) *bad = 1;
        return NULL;
    }
    return (const float *)((const uint8_t *)sf->map + sf->data_off + (size_t)o0);
}

#endif // GWENEDEG_SAFETENSORS_H
