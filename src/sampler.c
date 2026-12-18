/* The sampler: greedy argmax, sampling from the full distribution, top-p (nucleus) sampling, top-k (then
 * top-p among those), with a per-call configuration (RqSampling) and the sequence's RNG; an optional token
 * mask for constrained decoding. */
#include "internal.h"

typedef struct {
    float prob;
    int index;
} ProbIndex; // a top-p candidate

typedef struct {
    int vocab_size;
    ProbIndex *probindex; // buffer used in top-p sampling
    float temperature;
    float topp;
    unsigned long long rng_state;
    int topk;
} Sampler;

void softmax(float *x, int size) {
    // find max value (for numerical stability)
    float max_val = 0;
    for (int i = 0; i < size; i++)
        if (x[i] > max_val)
            max_val = x[i];

    // exp and sum
    float sum = 0;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    // normalize
    for (int i = 0; i < size; i++)
        x[i] /= sum;
}


int sample_argmax(float *probabilities, int n) {
    // return the index that has the highest probability: the first one holding the maximum (as the
    // original scalar loop with a strict >). Two passes that vectorize, the maximum (exact in any
    // order) and the search for its first occurrence: ~125 -> ~20 us per token on 151,936 logits
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++)
        max_p = probabilities[i] > max_p ? probabilities[i] : max_p;
    int i = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    __m512 m = _mm512_set1_ps(max_p);
    for (; i + 16 <= n; i += 16) {
        __mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(probabilities + i), m, _CMP_EQ_OQ);
        if (k)
            return i + __builtin_ctz(k);
    }
#endif
    for (; i < n; i++)
        if (probabilities[i] == max_p)
            return i;
    return 0;
}

int sample_mult(float *probabilities, int n, float coin) {
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from random_f32()
    float cdf = 0;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf)
            return i;
    }
    return n - 1; // in case of rounding errors
}

static inline int topp_before(const ProbIndex *a, const ProbIndex *b) {
    // nucleus order: higher probability first, lower index first on ties. (The old code sorted the
    // candidates, collected in index order, with qsort on the probability only: glibc's qsort is a
    // stable merge sort at these sizes (checked on glibc 2.41), so ties came out by index too)
    return a->prob > b->prob || (a->prob == b->prob && a->index < b->index);
}

static void topp_sift_down(ProbIndex *h, int n, int i) {
    // max-heap (topp_before order) of h[0..n): restore the heap property below i
    ProbIndex x = h[i];
    for (;;) {
        int l = 2 * i + 1;
        if (l >= n) break;
        int m = l + 1 < n && topp_before(&h[l + 1], &h[l]) ? l + 1 : l;
        if (!topp_before(&h[m], &x)) break;
        h[i] = h[m];
        i = m;
    }
    h[i] = x;
}

static int topp_candidates(const float *p, int n, float cutoff, ProbIndex *out) {
    // the (prob, index) of every p[i] >= cutoff, in index order; returns their count. They are few
    // (median ~40 of 151,936 at -t 0.8 -p 0.9), so the scan looks for blocks holding any
    int n0 = 0, i = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    __m512 c = _mm512_set1_ps(cutoff);
    for (; i + 16 <= n; i += 16) // one compare per 16 values, then the set bits
        for (__mmask16 m = _mm512_cmp_ps_mask(_mm512_loadu_ps(p + i), c, _CMP_GE_OQ); m; m &= m - 1) {
            int j = i + __builtin_ctz(m);
            out[n0].index = j;
            out[n0].prob = p[j];
            n0++;
        }
#else
    for (; i + 64 <= n; i += 64) { // blocks of 64: their max in a loop gcc vectorizes, then a scan
        float m = p[i];
        for (int j = 1; j < 64; j++)
            m = p[i + j] > m ? p[i + j] : m;
        if (!(m >= cutoff))
            continue;
        for (int j = i; j < i + 64; j++)
            if (p[j] >= cutoff) {
                out[n0].index = j;
                out[n0].prob = p[j];
                n0++;
            }
    }
#endif
    for (; i < n; i++)
        if (p[i] >= cutoff) {
            out[n0].index = i;
            out[n0].prob = p[i];
            n0++;
        }
    return n0;
}

int sample_topp(float *probabilities, int n, float topp, ProbIndex *probindex, float coin) {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp. This way we never sample tokens that
    // have very low probabilities and are less likely to go "off the rails".
    // coin is a random number in [0, 1), usually from random_f32()
    // Values smaller than (1 - topp) / (n - 1) cannot be part of the result, so only the others
    // are candidates. They are not sorted (was: qsort, ~5 ms at -t 2 with ~44k candidates): a
    // max-heap of them is popped only until the nucleus is complete (heapify O(n0), then
    // O(log n0) per nucleus token). The same order (topp_before), the same sums in the same order,
    // so the same token for the same coin as the old full sort.
    const float cutoff = (1.0f - topp) / (n - 1);
    int n0 = topp_candidates(probabilities, n, cutoff, probindex);
    for (int i = n0 / 2 - 1; i >= 0; i--)
        topp_sift_down(probindex, n0, i);

    // pop the candidates in order (the i-th one lands at probindex[n0 - 1 - i]) until the
    // cumulative probability exceeds topp
    float cumulative_prob = 0;
    int last_idx = n0 - 1; // in case of rounding errors consider all elements
    for (int i = 0; i < n0; i++) {
        int h = n0 - i; // heap size
        ProbIndex top = probindex[0];
        probindex[0] = probindex[h - 1];
        probindex[h - 1] = top;
        topp_sift_down(probindex, h - 1, 0);
        cumulative_prob += top.prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break; // we've exceeded topp by including last_idx
        }
    }

    // sample from the truncated list
    float r = coin * cumulative_prob;
    float cdf = 0;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[n0 - 1 - i].prob;
        if (r < cdf)
            return probindex[n0 - 1 - i].index;
    }
    return probindex[n0 - 1 - last_idx].index; // in case of rounding errors
}

static void topk_sift_down(ProbIndex *h, int n, int i) {
    // min-heap of h[0..n) in topp_before order: the root is the candidate that comes last
    ProbIndex x = h[i];
    for (;;) {
        int l = 2 * i + 1;
        if (l >= n) break;
        int m = l + 1 < n && topp_before(&h[l], &h[l + 1]) ? l + 1 : l; // (the later child)
        if (!topp_before(&x, &h[m])) break;
        h[i] = h[m];
        i = m;
    }
    h[i] = x;
}

int sample_topk(const float *x, int n, int k, float temperature, float topp, ProbIndex *pi, float coin) {
    // top-k sampling of the logits x at a temperature > 0, then top-p among the k (topp in (0, 1)). The
    // exact-order rules (the same token for the same coin in every build; tests/sampler_ref.py replays them in
    // numpy, draw for draw):
    //   candidates: the k largest x[i], ties by the lower index (topp_before), in that order: c_0 .. c_{k-1}
    //     (on the logits: the temperature does not change the order)
    //   weights: w_j = expf((x[c_j] - x[c_0]) * (1 / temperature)) (float, scalar expf), their sum
    //     S = w_0 + w_1 + ... in this order
    //   top-p: the first m with w_0 + .. + w_{m-1} > topp * S (W = that prefix sum), else m = k, W = S
    //   draw: r = coin * W, the first j < m with r < w_0 + .. + w_j; rounding: the last j < m with w_j > 0
    // No normalization: the nucleus and the draw compare the prefix sums with topp * S and coin * W. The
    // temperature is one reciprocal and a multiplication per weight, spelled out: a division per value in a
    // loop is what -Ofast may turn into a multiplication by the reciprocal anyway (sample()'s division of the
    // whole vocabulary mostly is, measured), which a reference could not know. 1 <= k < n
    int n0 = 0, i = 0;
    for (; i < n && n0 < k; i++) { // the first k values, then a min-heap of the best k so far
        pi[n0].index = i;
        pi[n0++].prob = x[i];
    }
    for (int j = k / 2 - 1; j >= 0; j--)
        topk_sift_down(pi, k, j);
    // the rest: a later index never wins a tie, so only x[i] > the root enters. Blocks of 64 whose max is not
    // above the root are skipped (the max: a loop gcc vectorizes; comparisons only, exact in any order)
    for (; i < n && (i & 63); i++)
        if (x[i] > pi[0].prob) { pi[0].index = i; pi[0].prob = x[i]; topk_sift_down(pi, k, 0); }
    for (; i + 64 <= n; i += 64) {
        float m = x[i];
        for (int j = 1; j < 64; j++)
            m = x[i + j] > m ? x[i + j] : m;
        if (!(m > pi[0].prob))
            continue;
        for (int j = i; j < i + 64; j++)
            if (x[j] > pi[0].prob) { pi[0].index = j; pi[0].prob = x[j]; topk_sift_down(pi, k, 0); }
    }
    for (; i < n; i++)
        if (x[i] > pi[0].prob) { pi[0].index = i; pi[0].prob = x[i]; topk_sift_down(pi, k, 0); }
    // heap sort: the root (the last candidate) to the end, k - 1 times: pi[0..k) in candidate order
    for (int h = k; h > 1; h--) {
        ProbIndex t = pi[0];
        pi[0] = pi[h - 1];
        pi[h - 1] = t;
        topk_sift_down(pi, h - 1, 0);
    }
    // weights and their sum in candidate order (volatile: a sequential float sum, never vectorized and
    // reassociated under -Ofast; the expf calls stay scalar with it)
    const float mx = pi[0].prob, inv_t = 1.0f / temperature;
    volatile float vs = 0;
    for (int j = 0; j < k; j++) {
        float w = expf((pi[j].prob - mx) * inv_t);
        pi[j].prob = w;
        vs = vs + w;
    }
    float sum = vs, cum = 0, wsum = sum;
    int m = k;
    if (topp > 0 && topp < 1) {
        const float t = topp * sum;
        for (int j = 0; j < k; j++) {
            cum += pi[j].prob;
            if (cum > t) { m = j + 1; wsum = cum; break; }
        }
    }
    const float r = coin * wsum;
    float cdf = 0;
    int last = 0;
    for (int j = 0; j < m; j++) {
        cdf += pi[j].prob;
        if (r < cdf) return pi[j].index;
        if (pi[j].prob > 0) last = j;
    }
    return pi[last].index; // (rounding)
}

unsigned int random_u32(unsigned long long *state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long *state) { // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}
float rq_rng_f32(unsigned long long *state) { return random_f32(state); }

// (not inlined: as a function of its own, taking the configuration through a pointer, its code is
// the same as before the API. Its temperature division is not one division per value, though: gcc
// -Ofast compiles it as multiplications by 1 / T (vectorized; vrcpps + Newton for some, vdivss for
// the rest, gcc 14; P5 measured it against numpy's division), the same code in both builds; top-k
// does not use it, sample_topk spells out its own reciprocal)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
int sample(Sampler *sampler, float *logits) {
    // sample the token given the logits and some hyperparameters
    if (sampler->temperature == 0) {
        // greedy argmax sampling: take the token with the highest probability
        return sample_argmax(logits, sampler->vocab_size);
    } else {
        if (sampler->topk > 0 && sampler->topk < sampler->vocab_size) // top-k (then top-p among the k)
            return sample_topk(logits, sampler->vocab_size, sampler->topk, sampler->temperature, sampler->topp,
                               sampler->probindex, random_f32(&sampler->rng_state));
        // apply the temperature to the logits
        for (int q = 0; q < sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler->vocab_size);
        // flip a (float) coin (this is our source of entropy for sampling)
        float coin = random_f32(&sampler->rng_state);
        // we sample from this distribution to get the next token
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            // simply sample from the predicted probability distribution
            return sample_mult(logits, sampler->vocab_size, coin);
        } else {
            // top-p (nucleus) sampling, clamping the least likely tokens to zero
            return sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
}

static int sample_row(int V, void *scratch, RqSeq *s, float *logits, const RqSampling *cfg) {
    // rq_sample with the candidate scratch given (vocab_size * 8 bytes)
    if (cfg->temperature < 0 || cfg->temperature != cfg->temperature) return RQ_ERR_ARG;
    if (cfg->allow) {
        // constrained decoding: the disallowed logits become a large negative finite value (no
        // infinities under -Ofast), one that stays so after the temperature division
        int any = 0;
        for (int i = 0; i < V && !any; i++)
            any = cfg->allow[i] != 0;
        if (!any) return RQ_ERR_ARG;
        float low = cfg->temperature > 0 && cfg->temperature < 1 ? -1e30f * cfg->temperature : -1e30f;
        for (int i = 0; i < V; i++)
            if (!cfg->allow[i]) logits[i] = low;
    }
    Sampler smp = { V, scratch, cfg->temperature, cfg->topp, s->rng, cfg->top_k };
    int token = sample(&smp, logits);
    s->rng = smp.rng_state;
    return token;
}

int rq_model_sampling(const RqModel *m, RqSampling *cfg) {
    if (m->samp_set & RQ_SAMPLING_TEMP) cfg->temperature = m->samp_temp;
    if (m->samp_set & RQ_SAMPLING_TOPP) cfg->topp = m->samp_topp;
    if (m->samp_set & RQ_SAMPLING_TOPK) cfg->top_k = m->samp_topk;
    return m->samp_set;
}

int rq_sample(RqCtx *c, RqSeq *s, float *logits, const RqSampling *cfg) {
    return sample_row(ctx_vocab(c), ctx_sampler_scratch(c), s, logits, cfg);
}

int rq_dist_from_logits(const float *logits, int V, const RqSampling *cfg, float *p_out, void *scratch, float *max_p_out) {
    if (!logits || !p_out || V < 1 || !cfg || !(cfg->temperature > 0) || cfg->temperature != cfg->temperature)
        return RQ_ERR_ARG;
    const unsigned char *allow = cfg->allow;
    const float inv_t = 1.0f / cfg->temperature;
    ProbIndex *pi = (ProbIndex *)scratch;

    if (cfg->top_k > 0 && cfg->top_k < V && pi) {
        int k = cfg->top_k;
        int n0 = 0, i = 0;
        if (!allow) {
            for (; i < V && n0 < k; i++) {
                pi[n0].index = i;
                pi[n0++].prob = logits[i];
            }
            for (int j = k / 2 - 1; j >= 0; j--) topk_sift_down(pi, k, j);
            for (; i < V && (i & 63); i++)
                if (logits[i] > pi[0].prob) { pi[0].index = i; pi[0].prob = logits[i]; topk_sift_down(pi, k, 0); }
            for (; i + 64 <= V; i += 64) {
                float m = logits[i];
                for (int j = 1; j < 64; j++)
                    m = logits[i + j] > m ? logits[i + j] : m;
                if (!(m > pi[0].prob)) continue;
                for (int j = i; j < i + 64; j++)
                    if (logits[j] > pi[0].prob) { pi[0].index = j; pi[0].prob = logits[j]; topk_sift_down(pi, k, 0); }
            }
            for (; i < V; i++)
                if (logits[i] > pi[0].prob) { pi[0].index = i; pi[0].prob = logits[i]; topk_sift_down(pi, k, 0); }
        } else {
            for (; i < V; i++) {
                if (!allow[i]) continue;
                float lv = logits[i];
                if (n0 < k) {
                    pi[n0].index = i;
                    pi[n0].prob = lv;
                    n0++;
                    if (n0 == k) {
                        for (int j = k / 2 - 1; j >= 0; j--) topk_sift_down(pi, k, j);
                    }
                } else if (lv > pi[0].prob) {
                    pi[0].index = i;
                    pi[0].prob = lv;
                    topk_sift_down(pi, k, 0);
                }
            }
            if (n0 == 0) return RQ_ERR_ARG;
            if (n0 < k) {
                for (int j = n0 / 2 - 1; j >= 0; j--) topk_sift_down(pi, n0, j);
            }
        }
        for (int h = n0; h > 1; h--) {
            ProbIndex t = pi[0];
            pi[0] = pi[h - 1];
            pi[h - 1] = t;
            topk_sift_down(pi, h - 1, 0);
        }
        float mx = pi[0].prob;
        double sum = 0.0;
        for (int j = 0; j < n0; j++) {
            float w = expf((pi[j].prob - mx) * inv_t);
            pi[j].prob = w;
            sum += w;
        }
        int m = n0;
        double wsum = sum;
        if (cfg->topp > 0 && cfg->topp < 1) {
            double thr = (double)cfg->topp * sum, cum = 0.0;
            for (int j = 0; j < n0; j++) {
                cum += pi[j].prob;
                if (cum > thr) { m = j + 1; wsum = cum; break; }
            }
        }
        memset(p_out, 0, (size_t)V * sizeof(float));
        float inv_w = wsum > 0.0 ? (float)(1.0 / wsum) : 0.0f;
        for (int j = 0; j < m; j++)
            p_out[pi[j].index] = pi[j].prob * inv_w;
        if (max_p_out) *max_p_out = m > 0 ? pi[0].prob * inv_w : 0.0f;
        return RQ_OK;
    }

    float mx = -1e30f;
    int any = 0;
    if (!allow) {
        any = 1;
        int i = 0;
        mx = logits[0];
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
        if (V >= 16) {
            __m512 vm = _mm512_loadu_ps(logits);
            for (i = 16; i + 16 <= V; i += 16)
                vm = _mm512_max_ps(vm, _mm512_loadu_ps(logits + i));
            mx = _mm512_reduce_max_ps(vm);
        }
#elif defined(__AVX2__) && !defined(GWENEDEG_GENERIC)
        if (V >= 8) {
            __m256 vm = _mm256_loadu_ps(logits);
            for (i = 8; i + 8 <= V; i += 8)
                vm = _mm256_max_ps(vm, _mm256_loadu_ps(logits + i));
            __m128 hi = _mm256_extractf128_ps(vm, 1);
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), hi);
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            mx = _mm_cvtss_f32(m4);
        }
#endif
        for (; i < V; i++)
            if (logits[i] > mx) mx = logits[i];
    } else {
        for (int i = 0; i < V; i++)
            if (allow[i]) {
                if (!any || logits[i] > mx) mx = logits[i];
                any = 1;
            }
    }
    if (!any) return RQ_ERR_ARG;

    const float cut = mx - 24.0f * cfg->temperature;
    double sum = 0.0;
    if (!allow) {
        int i = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
        __m512 vcut = _mm512_set1_ps(cut);
        __m512 vz = _mm512_setzero_ps();
        for (; i + 16 <= V; i += 16) {
            __m512 vl = _mm512_loadu_ps(logits + i);
            __mmask16 m = _mm512_cmp_ps_mask(vl, vcut, _CMP_GE_OQ);
            if (!m) {
                _mm512_storeu_ps(p_out + i, vz);
            } else {
                for (int j = 0; j < 16; j++) {
                    if (m & (1u << j)) {
                        float w = expf((logits[i + j] - mx) * inv_t);
                        p_out[i + j] = w;
                        sum += w;
                    } else {
                        p_out[i + j] = 0.0f;
                    }
                }
            }
        }
#elif defined(__AVX2__) && !defined(GWENEDEG_GENERIC)
        __m256 vcut = _mm256_set1_ps(cut);
        __m256 vz = _mm256_setzero_ps();
        for (; i + 8 <= V; i += 8) {
            __m256 vl = _mm256_loadu_ps(logits + i);
            int m = _mm256_movemask_ps(_mm256_cmp_ps(vl, vcut, _CMP_GE_OQ));
            if (!m) {
                _mm256_storeu_ps(p_out + i, vz);
            } else {
                for (int j = 0; j < 8; j++) {
                    if (m & (1 << j)) {
                        float w = expf((logits[i + j] - mx) * inv_t);
                        p_out[i + j] = w;
                        sum += w;
                    } else {
                        p_out[i + j] = 0.0f;
                    }
                }
            }
        }
#endif
        for (; i < V; i++) {
            float lv = logits[i];
            if (lv >= cut) {
                float w = expf((lv - mx) * inv_t);
                p_out[i] = w;
                sum += w;
            } else {
                p_out[i] = 0.0f;
            }
        }
    } else {
        for (int i = 0; i < V; i++) {
            float lv = logits[i];
            if (allow[i] && lv >= cut) {
                float w = expf((lv - mx) * inv_t);
                p_out[i] = w;
                sum += w;
            } else {
                p_out[i] = 0.0f;
            }
        }
    }
    float inv_s = sum > 0.0 ? (float)(1.0 / sum) : 0.0f;
    float pmax = inv_s; // expf((mx - mx)*inv_t) == 1.0f, so max prob is exact inv_s!
    {
        int i = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
        __m512 vinv = _mm512_set1_ps(inv_s);
        for (; i + 16 <= V; i += 16)
            _mm512_storeu_ps(p_out + i, _mm512_mul_ps(_mm512_loadu_ps(p_out + i), vinv));
#elif defined(__AVX2__) && !defined(GWENEDEG_GENERIC)
        __m256 vinv = _mm256_set1_ps(inv_s);
        for (; i + 8 <= V; i += 8)
            _mm256_storeu_ps(p_out + i, _mm256_mul_ps(_mm256_loadu_ps(p_out + i), vinv));
#endif
        for (; i < V; i++) p_out[i] *= inv_s;
    }

    if (cfg->topp > 0 && cfg->topp < 1 && pi) {
        float cutoff = (1.0f - cfg->topp) / (float)(V - 1);
        int n0 = topp_candidates(p_out, V, cutoff, pi);
        if (n0 == 0) {
            int bi = sample_argmax(p_out, V);
            memset(p_out, 0, (size_t)V * sizeof(float));
            p_out[bi] = 1.0f;
            if (max_p_out) *max_p_out = 1.0f;
            return RQ_OK;
        }
        for (int j = n0 / 2 - 1; j >= 0; j--) topp_sift_down(pi, n0, j);
        int h = n0, m = 0;
        double cum = 0.0;
        while (h > 0) {
            ProbIndex top = pi[0];
            pi[0] = pi[--h];
            if (h > 0) topp_sift_down(pi, h, 0);
            pi[h] = top; // store extracted at end [h..n0-1]
            m++;
            cum += top.prob;
            if (cum > (double)cfg->topp) break;
        }
        memset(p_out, 0, (size_t)V * sizeof(float));
        float inv_c = cum > 0.0 ? (float)(1.0 / cum) : 0.0f;
        for (int j = n0 - m; j < n0; j++)
            p_out[pi[j].index] = pi[j].prob * inv_c;
        pmax = pi[n0 - 1].prob * inv_c;
    }
    if (max_p_out) *max_p_out = pmax;
    return RQ_OK;
}

int rq_sample_from_dist(const float *p, int V, float coin) {
    double cdf = 0.0;
    int last = 0, i = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    __m512 vz = _mm512_setzero_ps();
    for (; i + 16 <= V; i += 16) {
        __m512 vp = _mm512_loadu_ps(p + i);
        __mmask16 m = _mm512_cmp_ps_mask(vp, vz, _CMP_GT_OQ);
        if (!m) continue;
        while (m) {
            int j = __builtin_ctz(m);
            m &= m - 1;
            cdf += p[i + j];
            last = i + j;
            if ((double)coin < cdf) return last;
        }
    }
#endif
    for (; i < V; i++) {
        float v = p[i];
        if (v > 0.0f) {
            cdf += v;
            last = i;
            if ((double)coin < cdf) return i;
        }
    }
    return last;
}

int rq_sample_residual(const float *p, const float *q, int V, float coin) {
    double rsum = 0.0;
    int i = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    __m512 vz = _mm512_setzero_ps();
    __m512 vsum = vz;
    for (; i + 16 <= V; i += 16) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(p + i), _mm512_loadu_ps(q + i));
        vsum = _mm512_add_ps(vsum, _mm512_max_ps(diff, vz));
    }
    rsum = (double)_mm512_reduce_add_ps(vsum);
#endif
    for (; i < V; i++) {
        float d = p[i] - q[i];
        if (d > 0.0f) rsum += d;
    }
    if (!(rsum > 0.0)) return rq_sample_from_dist(p, V, coin);
    double target = (double)coin * rsum, cdf = 0.0;
    int last = 0;
    i = 0;
#if defined(__AVX512F__) && !defined(GWENEDEG_GENERIC)
    for (; i + 16 <= V; i += 16) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(p + i), _mm512_loadu_ps(q + i));
        __mmask16 m = _mm512_cmp_ps_mask(diff, vz, _CMP_GT_OQ);
        if (!m) continue;
        while (m) {
            int j = __builtin_ctz(m);
            m &= m - 1;
            cdf += (double)(p[i + j] - q[i + j]);
            last = i + j;
            if (target < cdf) return last;
        }
    }
#endif
    for (; i < V; i++) {
        float d = p[i] - q[i];
        if (d > 0.0f) {
            cdf += d;
            last = i;
            if (target < cdf) return i;
        }
    }
    return last;
}

typedef struct {
    int V, n, ncfg, next;
    char *scratch;
    RqSeq *const *seqs;
    float *logits;
    const RqSampling *cfg;
    int *tokens;
} SampleJob;

static void sample_worker(void *arg, int tid, int nt) {
    // rows claimed one at a time from a shared counter, each sampled with this thread's scratch
    (void)nt;
    SampleJob *j = arg;
    for (int i; (i = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED)) < j->n;)
        j->tokens[i] = sample_row(j->V, j->scratch + (size_t)tid * j->V * 8, j->seqs[i], j->logits + (size_t)i * j->V,
                                  &j->cfg[j->ncfg > 1 ? i : 0]);
}

int rq_sample_batch(RqCtx *c, RqSeq *const *seqs, float *logits, int n, const RqSampling *cfg, int ncfg, int *tokens) {
    int V = ctx_vocab(c), nt = rq_threads();
    if (n < 1 || (ncfg != 1 && ncfg != n)) return RQ_ERR_ARG;
    if (n == 1 || nt == 1) {
        for (int i = 0; i < n; i++)
            tokens[i] = sample_row(V, ctx_sampler_scratch(c), seqs[i], logits + (size_t)i * V, &cfg[ncfg > 1 ? i : 0]);
        return RQ_OK;
    }
    SampleJob j = { V, n, ncfg, 0, ctx_sampler_scratch_threads(c, nt), seqs, logits, cfg, tokens };
    if (!j.scratch) return RQ_ERR_NOMEM;
    rq_parallel(sample_worker, &j);
    return RQ_OK;
}
