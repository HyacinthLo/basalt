// src/kernels/cpu/mxfp4_avx512.cpp - MXFP4 expert rows against Q8_0 activations, several tokens at once, in 512-bit
// lanes (AVX-512 VNNI).
//
// Each pair of block_mxfp4 (64 values = 2 Q8_0 blocks) is decoded once into unsigned biased bytes (kvalues_mxfp4 + 12
// in [0..24]) in one 512-bit vector for all NT tokens.  Each token precomputes `seed = -12 * four-wise byte sums of a`,
// so every (row, token) pair needs only one `vpdpbusd(seed, wu, a)` and one `vfmadd231ps` without sign-mask flips.
// Low 256 bits hold ggml's `accum1`, high 256 bits hold `accum2`, and the final reduction folds them with the same
// `hsum_float_8(accum1 + accum2)` as `ggml_vec_dot_mxfp4_q8_0`, so every output float is bitwise identical to ggml's
// single-token dot for all valid Q8_0 activations (bytes in [-127, 127]).
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "sectors/down.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

// E8M0 half-scales as ggml's dot decodes them (GGML_CPU_E8M0_TO_FP32_HALF). Built at compile time so no static
// constructor runs in an AVX-512 translation unit before CPUID probing.
struct E8M0HalfLut {
    float v[256];
    constexpr E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = std::bit_cast<float>(bits);
        }
    }
};
constexpr E8M0HalfLut kE8m0Lut{};

// kvalues_mxfp4 + 12 in [0..24], so every weight byte is unsigned for vpdpbusd without sign-mask flips.
// For any Q8_0 byte y in [-128, 127], sum_4 (w + 12) * y - 12 * sum_4 y == sum_4 w * y exactly in int32.
alignas(16) constexpr uint8_t kValuesU8[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;
constexpr int kMaxPairs = kMaxN / 64;

// Pre-packed Q8_0 pair for 64 values (2 block_q8_0) per token: low 256 bits = block 2*ip, high 256 bits = 2*ip + 1.
// `seed` holds -12 * four-wise byte sums of `a` to cancel the +12 unsigned weight bias in one vpdpbusd.
struct alignas(64) TokPair512 {
    __m512i a;
    __m512i seed;
    __m512 d;
};

struct alignas(64) TokCache512 {
    TokPair512 slots[kMaxT][kMaxPairs];
    uint64_t epoch[kMaxT] = {};
    const void* ptr[kMaxT] = {};
    int npairs[kMaxT] = {};
    int next = 0;
};

TokCache512& tok_cache() {
    alignas(64) static thread_local TokCache512 cache;
    return cache;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline float hsum16(__m512 x) {
    return hsum8(_mm256_add_ps(_mm512_castps512_ps256(x), _mm512_extractf32x8_ps(x, 1)));
}

struct DecPair {
    __m512i wu;
    __m512 ws;
};

// One decoded pair of block_mxfp4 (64 values): unsigned biased weights (kvalues_mxfp4 + 12 in [0..24]) and 16-lane
// E8M0 half-scales. Broadcasts each 16-byte block directly into ZMM lanes to avoid ymm->zmm stack store-forwarding.
BASALT_FORCEINLINE DecPair decode_pair(const block_mxfp4* x, const __m512i values_u8, const __m512i m4b,
                                       const __mmask16 hi_half, const __mmask32 hi_nibble) {
    const __m512i b0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) x[0].qs));
    const __m512i repeated = _mm512_mask_broadcast_i32x4(b0, hi_half, _mm_loadu_si128((const __m128i*) x[1].qs));
    const __m512i nibbles = _mm512_mask_srli_epi16(repeated, hi_nibble, repeated, 4);
    const __m512i wu = _mm512_shuffle_epi8(values_u8, _mm512_and_si512(nibbles, m4b));
    const __m512 s0 = _mm512_set1_ps(kE8m0Lut.v[x[0].e]);
    const __m512 ws = _mm512_mask_broadcastss_ps(s0, hi_half, _mm_load_ss(&kE8m0Lut.v[x[1].e]));
    return {wu, ws};
}

BASALT_NOINLINE void prep_one_token(const block_q8_0* y, int npairs, TokPair512* dst) {
    const __m512i bias = _mm512_set1_epi8(12);
    const __m512i zero = _mm512_setzero_si512();
    const __mmask8 hi_256 = (__mmask8) 0xf0u;
    const __mmask16 hi_half = (__mmask16) 0xff00u;
    for (int ip = 0; ip < npairs; ++ip) {
        const __m512i a0 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) y[2 * ip + 0].qs));
        const __m512i a = _mm512_mask_broadcast_i64x4(
            a0, hi_256, _mm256_loadu_si256((const __m256i*) y[2 * ip + 1].qs));
        dst[ip].a = a;
        dst[ip].seed = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias, a));
        const __m512 d0 = _mm512_set1_ps(h2f(y[2 * ip + 0].d));
        dst[ip].d = _mm512_mask_broadcastss_ps(d0, hi_half, _mm_set_ss(h2f(y[2 * ip + 1].d)));
    }
}

template <int NT>
void prep_tokens(const block_q8_0* const* y, int npairs, const TokPair512** tk) {
    TokCache512& cache = tok_cache();
    const uint64_t tag = native_act_epoch();
    if (tag == 0) {
        for (int t = 0; t < NT; ++t) {
            cache.epoch[t] = 0;
            prep_one_token(y[t], npairs, cache.slots[t]);
            tk[t] = cache.slots[t];
        }
        return;
    }
    uint8_t pinned = 0;
    int slot_of[NT];
    for (int t = 0; t < NT; ++t) {
        int found = -1;
        for (int s = 0; s < kMaxT; ++s) {
            if (cache.epoch[s] == tag && cache.ptr[s] == y[t] && cache.npairs[s] == npairs) {
                found = s;
                break;
            }
        }
        slot_of[t] = found;
        if (found >= 0) pinned |= (uint8_t) (1u << found);
    }
    for (int t = 0; t < NT; ++t) {
        int s = slot_of[t];
        if (s < 0) {
            for (int t2 = 0; t2 < t; ++t2) {
                if (y[t2] == y[t]) {
                    s = slot_of[t2];
                    break;
                }
            }
        }
        if (s < 0) {
            while (pinned & (1u << cache.next)) cache.next = (cache.next + 1) & (kMaxT - 1);
            s = cache.next;
            cache.next = (cache.next + 1) & (kMaxT - 1);
            pinned |= (uint8_t) (1u << s);
            prep_one_token(y[t], npairs, cache.slots[s]);
            cache.epoch[s] = tag;
            cache.ptr[s] = y[t];
            cache.npairs[s] = npairs;
        }
        slot_of[t] = s;
        tk[t] = cache.slots[s];
    }
}

BASALT_FORCEINLINE __m512 fma_one_tok(__m512 acc, const DecPair& dp, const TokPair512& tok) {
    const __m512i p = _mm512_dpbusd_epi32(tok.seed, dp.wu, tok.a);
    return _mm512_fmadd_ps(_mm512_mul_ps(tok.d, dp.ws), _mm512_cvtepi32_ps(p), acc);
}

// Named ZMM accumulator fields (up to 8 tokens) so MSVC scalar-replaces every accumulator into registers without
// allocating an indexable stack array.
template <int NT>
struct TokAcc {
    __m512 v0{}, v1{}, v2{}, v3{}, v4{}, v5{}, v6{}, v7{};

    BASALT_FORCEINLINE void zero() {
        const __m512 z = _mm512_setzero_ps();
        v0 = z;
        if constexpr (NT >= 2) v1 = z;
        if constexpr (NT >= 3) v2 = z;
        if constexpr (NT >= 4) v3 = z;
        if constexpr (NT >= 5) v4 = z;
        if constexpr (NT >= 6) v5 = z;
        if constexpr (NT >= 7) v6 = z;
        if constexpr (NT >= 8) v7 = z;
    }

    BASALT_FORCEINLINE void fma_pair(const DecPair& dp, const TokPair512* const* tk, int ip) {
        v0 = fma_one_tok(v0, dp, tk[0][ip]);
        if constexpr (NT >= 2) v1 = fma_one_tok(v1, dp, tk[1][ip]);
        if constexpr (NT >= 3) v2 = fma_one_tok(v2, dp, tk[2][ip]);
        if constexpr (NT >= 4) v3 = fma_one_tok(v3, dp, tk[3][ip]);
        if constexpr (NT >= 5) v4 = fma_one_tok(v4, dp, tk[4][ip]);
        if constexpr (NT >= 6) v5 = fma_one_tok(v5, dp, tk[5][ip]);
        if constexpr (NT >= 7) v6 = fma_one_tok(v6, dp, tk[6][ip]);
        if constexpr (NT >= 8) v7 = fma_one_tok(v7, dp, tk[7][ip]);
    }

    BASALT_FORCEINLINE void store_hsum(float* dst) const {
        dst[0] = hsum16(v0);
        if constexpr (NT >= 2) dst[1] = hsum16(v1);
        if constexpr (NT >= 3) dst[2] = hsum16(v2);
        if constexpr (NT >= 4) dst[3] = hsum16(v3);
        if constexpr (NT >= 5) dst[4] = hsum16(v4);
        if constexpr (NT >= 6) dst[5] = hsum16(v5);
        if constexpr (NT >= 7) dst[6] = hsum16(v6);
        if constexpr (NT >= 8) dst[7] = hsum16(v7);
    }
};

// R rows against NT tokens: res[k][t]. R * NT <= 16 keeps every accumulator in a ZMM register; each row is decoded
// and accumulated in turn so only one decoded row (wu, ws) is live at once, avoiding ZMM stack spills across all
// (R, NT) combinations.
template <int R, int NT>
BASALT_NOINLINE void rows_dot(const block_mxfp4* const* w, int npairs, const TokPair512* const* tk, float (*res)[kMaxT]) {
    static_assert(R >= 1 && R <= 2 && R * NT <= 16, "accumulators fit the 32 ZMM registers with the decoded row");
    const __m512i values_u8 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kValuesU8));
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __mmask16 hi_half = (__mmask16) 0xff00u;
    const __mmask32 hi_nibble = (__mmask32) 0xff00ff00u;

    const block_mxfp4* w0 = w[0];
    [[maybe_unused]] const block_mxfp4* w1 = R >= 2 ? w[1] : nullptr;

    TokAcc<NT> acc0;
    [[maybe_unused]] TokAcc<NT> acc1;
    acc0.zero();
    if constexpr (R >= 2) acc1.zero();

    for (int ip = 0; ip < npairs; ++ip) {
        if constexpr (NT == 1) {
            const __m512i a = tk[0][ip].a;
            const __m512i seed = tk[0][ip].seed;
            const __m512 d = tk[0][ip].d;
            {
                const DecPair dp = decode_pair(w0 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                acc0.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc0.v0);
            }
            if constexpr (R >= 2) {
                const DecPair dp = decode_pair(w1 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                acc1.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc1.v0);
            }
        } else {
            acc0.fma_pair(decode_pair(w0 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk, ip);
            if constexpr (R >= 2) acc1.fma_pair(decode_pair(w1 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk, ip);
        }
    }
    acc0.store_hsum(res[0]);
    if constexpr (R >= 2) acc1.store_hsum(res[1]);
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
             float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    const TokPair512* tk[NT];
    prep_tokens<NT>(y, npairs, tk);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_mxfp4* w[2] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                   (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row)};
        rows_dot<2, NT>(w, npairs, tk, res);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
    }
}

// Main hot loop of down_rows: R rows per pass across [r0, r1_aligned), prefetching 2*R rows ahead into L1.
// Kept out-of-line as one loop frame so values_u8/m4b stay in ZMM registers across all rows without per-block call
// overhead or register interference from the R=2/R=1 tail paths.
template <int R, int NT>
BASALT_NOINLINE void down_rows_main(const uint8_t* w0, size_t row_bytes, int npairs, const TokPair512* const* tk,
                                    float* const* out, int r0, int r1) {
    static_assert(R >= 1 && R <= 4 && R * NT <= 16, "accumulators fit the 32 ZMM registers with the decoded row");
    const __m512i values_u8 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kValuesU8));
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __mmask16 hi_half = (__mmask16) 0xff00u;
    const __mmask32 hi_nibble = (__mmask32) 0xff00ff00u;

    for (int r = r0; r + R <= r1; r += R) {
        const block_mxfp4* p0 = (const block_mxfp4*) (w0 + (size_t) (r + 0) * row_bytes);
        [[maybe_unused]] const block_mxfp4* p1 = R >= 2 ? (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes) : nullptr;
        [[maybe_unused]] const block_mxfp4* p2 = R >= 3 ? (const block_mxfp4*) (w0 + (size_t) (r + 2) * row_bytes) : nullptr;
        [[maybe_unused]] const block_mxfp4* p3 = R >= 4 ? (const block_mxfp4*) (w0 + (size_t) (r + 3) * row_bytes) : nullptr;
        const int pf_i0 = r + 2 * R + 0 < r1 ? r + 2 * R + 0 : r1 - 1;
        [[maybe_unused]] const int pf_i1 = r + 2 * R + 1 < r1 ? r + 2 * R + 1 : r1 - 1;
        [[maybe_unused]] const int pf_i2 = r + 2 * R + 2 < r1 ? r + 2 * R + 2 : r1 - 1;
        [[maybe_unused]] const int pf_i3 = r + 2 * R + 3 < r1 ? r + 2 * R + 3 : r1 - 1;
        const block_mxfp4* pf0 = (const block_mxfp4*) (w0 + (size_t) pf_i0 * row_bytes);
        [[maybe_unused]] const block_mxfp4* pf1 = R >= 2 ? (const block_mxfp4*) (w0 + (size_t) pf_i1 * row_bytes) : nullptr;
        [[maybe_unused]] const block_mxfp4* pf2 = R >= 3 ? (const block_mxfp4*) (w0 + (size_t) pf_i2 * row_bytes) : nullptr;
        [[maybe_unused]] const block_mxfp4* pf3 = R >= 4 ? (const block_mxfp4*) (w0 + (size_t) pf_i3 * row_bytes) : nullptr;

        TokAcc<NT> acc0;
        [[maybe_unused]] TokAcc<NT> acc1;
        [[maybe_unused]] TokAcc<NT> acc2;
        [[maybe_unused]] TokAcc<NT> acc3;
        acc0.zero();
        if constexpr (R >= 2) acc1.zero();
        if constexpr (R >= 3) acc2.zero();
        if constexpr (R >= 4) acc3.zero();

        for (int ip = 0; ip < npairs; ++ip) {
            if ((ip & 1) == 0) {
                _mm_prefetch((const char*) (pf0 + 2 * ip), _MM_HINT_T0);
                if constexpr (R >= 2) _mm_prefetch((const char*) (pf1 + 2 * ip), _MM_HINT_T0);
                if constexpr (R >= 3) _mm_prefetch((const char*) (pf2 + 2 * ip), _MM_HINT_T0);
                if constexpr (R >= 4) _mm_prefetch((const char*) (pf3 + 2 * ip), _MM_HINT_T0);
            }
            if constexpr (NT == 1) {
                const __m512i a = tk[0][ip].a;
                const __m512i seed = tk[0][ip].seed;
                const __m512 d = tk[0][ip].d;
                {
                    const DecPair dp = decode_pair(p0 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                    acc0.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc0.v0);
                }
                if constexpr (R >= 2) {
                    const DecPair dp = decode_pair(p1 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                    acc1.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc1.v0);
                }
                if constexpr (R >= 3) {
                    const DecPair dp = decode_pair(p2 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                    acc2.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc2.v0);
                }
                if constexpr (R >= 4) {
                    const DecPair dp = decode_pair(p3 + 2 * ip, values_u8, m4b, hi_half, hi_nibble);
                    acc3.v0 = _mm512_fmadd_ps(_mm512_mul_ps(d, dp.ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(seed, dp.wu, a)), acc3.v0);
                }
            } else {
                acc0.fma_pair(decode_pair(p0 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk, ip);
                if constexpr (R >= 2) acc1.fma_pair(decode_pair(p1 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk, ip);
                if constexpr (R >= 3) acc2.fma_pair(decode_pair(p2 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk, ip);
                if constexpr (R >= 4) acc3.fma_pair(decode_pair(p3 + 2 * ip, values_u8, m4b, hi_half, hi_nibble), tk, ip);
            }
        }
        float res[R][kMaxT];
        acc0.store_hsum(res[0]);
        if constexpr (R >= 2) acc1.store_hsum(res[1]);
        if constexpr (R >= 3) acc2.store_hsum(res[2]);
        if constexpr (R >= 4) acc3.store_hsum(res[3]);
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < R; ++k) out[t][r + k] = res[k][t];
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    const TokPair512* tk[NT];
    prep_tokens<NT>(y, npairs, tk);
    // R rows a pass (4 for up to 4 tokens, else 2), prefetching 2*R rows ahead into L1.
    constexpr int R = NT <= 4 ? 4 : 2;
    const int n_main = ((r1 - r0) / R) * R;
    if (n_main > 0) down_rows_main<R, NT>(w0, row_bytes, npairs, tk, out, r0, r1);
    int r = r0 + n_main;
    float res[2][kMaxT];
    const auto row = [&](int i) { return (const block_mxfp4*) (w0 + (size_t) i * row_bytes); };
    for (; r + 2 <= r1; r += 2) {
        const block_mxfp4* w[2] = {row(r), row(r + 1)};
        rows_dot<2, NT>(w, npairs, tk, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t];
            out[t][r + 1] = res[1][t];
        }
    }
    if (r < r1) {
        const block_mxfp4* w[1] = {row(r)};
        rows_dot<1, NT>(w, npairs, tk, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
    }
}

// ---- sparse W_down over the column-major layout (mxfp4_permute_down_colmajor) ----
// A W_down [n_embd][n_ff] in groups of 32 columns, each n_embd * 17 bytes: the n_embd rows' E8M0 scales of the group's
// block, then its 32 columns of n_embd / 2 bytes. In column j, byte ch * 32 + k holds the 4-bit code of row ch * 64 + k
// (low nibble) and of row ch * 64 + 32 + k (high). A token's ReLU2 hidden values are mostly exact zeros, so the product
// reads only the columns some token in the batch needs, in FP32 (the h values are not quantized). A NaN h counts as
// nonzero, so it reaches the outputs as it would in the dense rows.
constexpr int kMaxGroups = kMaxN / 32;
static_assert(kMaxGroups == SparseDownPlan::kMaxGroups);

inline __m512 decode_e8m0_half_16(const uint8_t* p) {
    const __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) p));
    const __m512i normal = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __mmask16 sub_m = _mm512_cmplt_epu32_mask(e, _mm512_set1_epi32(2));
    if (sub_m == 0) [[likely]] return _mm512_castsi512_ps(normal);
    const __m512i sub = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(normal, sub_m, sub));
}

template <int NT>
void build_sparse_plan(int n_groups, const float* const* ff, SparseDownPlan& plan) {
    const __m512 z = _mm512_setzero_ps();
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            const uint32_t m0 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp), z, _CMP_NEQ_UQ);
            const uint32_t m1 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp + 16), z, _CMP_NEQ_UQ);
            mask |= m0 | (m1 << 16);
        }
        if (mask != 0) {
            plan.masks[n_active] = mask;
            plan.active_cg[n_active] = cg;
            ++n_active;
        }
    }
    plan.n_active = n_active;
}

template <int NT>
void sparse_down_128(const uint8_t* w, int n_embd, const float* const* ff, float* const* out, int r0, int r1,
                     const SparseDownPlan& plan) {
    const int n_active = plan.n_active;
    if (n_active == 0) {
        for (int t = 0; t < NT; ++t) std::memset(out[t] + r0, 0, (size_t) (r1 - r0) * sizeof(float));
        return;
    }
    const uint32_t* masks = plan.masks;
    const int* active_cg = plan.active_cg;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m512i values = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_mxfp4));
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __m512 z = _mm512_setzero_ps();

    constexpr int kPfAhead = 3;
    for (int r_base = r0; r_base < r1; r_base += 128) {
        const size_t ch0_byte = (size_t) (r_base >> 6) * 32u;
        __m512 acc[NT][8];
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < 8; ++k) acc[t][k] = z;

        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
            _mm_prefetch((const char*) (pg + (size_t) r_base + 64), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch0_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);

        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            uint32_t mask = masks[ai];

            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols = g_ptr + (size_t) n_embd + ch0_byte;
            __m512 g[NT][8];
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 8; ++k) g[t][k] = z;

            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const __m512i q = _mm512_loadu_si512((const void*) (cols + (size_t) j * col_stride));
                const __m512i lo = _mm512_and_si512(q, m4b);
                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), m4b);
                const __m512i w_lo = _mm512_shuffle_epi8(values, lo);
                const __m512i w_hi = _mm512_shuffle_epi8(values, hi);

                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_lo)));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 1)));
                const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_hi)));
                const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 1)));
                const __m512 w4 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 2)));
                const __m512 w5 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_lo, 3)));
                const __m512 w6 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 2)));
                const __m512 w7 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_hi, 3)));

                const int col = cg * 32 + j;
                for (int t = 0; t < NT; ++t) {
                    const __m512 a = _mm512_set1_ps(ff[t][col]);
                    g[t][0] = _mm512_fmadd_ps(w0, a, g[t][0]);
                    g[t][1] = _mm512_fmadd_ps(w1, a, g[t][1]);
                    g[t][2] = _mm512_fmadd_ps(w2, a, g[t][2]);
                    g[t][3] = _mm512_fmadd_ps(w3, a, g[t][3]);
                    g[t][4] = _mm512_fmadd_ps(w4, a, g[t][4]);
                    g[t][5] = _mm512_fmadd_ps(w5, a, g[t][5]);
                    g[t][6] = _mm512_fmadd_ps(w6, a, g[t][6]);
                    g[t][7] = _mm512_fmadd_ps(w7, a, g[t][7]);
                }
            }

            const uint8_t* sc = g_ptr + (size_t) r_base;
            const __m512 s0 = decode_e8m0_half_16(sc + 0);
            const __m512 s1 = decode_e8m0_half_16(sc + 16);
            const __m512 s2 = decode_e8m0_half_16(sc + 32);
            const __m512 s3 = decode_e8m0_half_16(sc + 48);
            const __m512 s4 = decode_e8m0_half_16(sc + 64);
            const __m512 s5 = decode_e8m0_half_16(sc + 80);
            const __m512 s6 = decode_e8m0_half_16(sc + 96);
            const __m512 s7 = decode_e8m0_half_16(sc + 112);
            for (int t = 0; t < NT; ++t) {
                acc[t][0] = _mm512_fmadd_ps(g[t][0], s0, acc[t][0]);
                acc[t][1] = _mm512_fmadd_ps(g[t][1], s1, acc[t][1]);
                acc[t][2] = _mm512_fmadd_ps(g[t][2], s2, acc[t][2]);
                acc[t][3] = _mm512_fmadd_ps(g[t][3], s3, acc[t][3]);
                acc[t][4] = _mm512_fmadd_ps(g[t][4], s4, acc[t][4]);
                acc[t][5] = _mm512_fmadd_ps(g[t][5], s5, acc[t][5]);
                acc[t][6] = _mm512_fmadd_ps(g[t][6], s6, acc[t][6]);
                acc[t][7] = _mm512_fmadd_ps(g[t][7], s7, acc[t][7]);
            }
        }

        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base;
            for (int k = 0; k < 8; ++k) _mm512_storeu_ps(dst + k * 16, acc[t][k]);
        }
    }
}

template <int NT>
void sparse_down_64_tile(const uint8_t* w, int n_embd, size_t group_bytes, size_t col_stride, const float* const* ff,
                         const uint32_t* masks, const int* active_cg, int ai0, int ai1, int r_base, bool pf_cols,
                         float acc_buf[NT][64], bool init_zero, float* const* out_dst) {
    const __m512i values = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_mxfp4));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m512 z = _mm512_setzero_ps();
    const size_t ch_byte = (size_t) (r_base >> 6) * 32u;

    __m512 acc[NT][4];
    if (init_zero) {
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < 4; ++k) acc[t][k] = z;
    } else {
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < 4; ++k) acc[t][k] = _mm512_load_ps(acc_buf[t] + k * 16);
    }

    constexpr int kPfAhead = 2;
    const auto pf_group = [&](int idx) {
        const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
        _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
        if (!pf_cols) return;
        const uint8_t* pcols = pg + (size_t) n_embd + ch_byte;
        uint32_t pm = masks[idx];
        while (pm) {
            const int pj = std::countr_zero(pm);
            pm &= pm - 1;
            _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
        }
    };
    const int prime = ai0 + kPfAhead < ai1 ? ai0 + kPfAhead : ai1;
    for (int pi = ai0; pi < prime; ++pi) pf_group(pi);

    for (int ai = ai0; ai < ai1; ++ai) {
        if (ai + kPfAhead < ai1) pf_group(ai + kPfAhead);
        const int cg = active_cg[ai];
        uint32_t mask = masks[ai];

        const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
        const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
        __m512 g[NT][4];
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < 4; ++k) g[t][k] = z;

        while (mask) {
            const int j = std::countr_zero(mask);
            mask &= mask - 1;
            const __m256i q = _mm256_loadu_si256((const __m256i*) (cols + (size_t) j * col_stride));
            const __m256i lo = _mm256_and_si256(q, m4b);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
            const __m512i codes = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            const __m512i w_i8 = _mm512_shuffle_epi8(values, codes);

            const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w_i8)));
            const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_i8, 1)));
            const __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_i8, 2)));
            const __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w_i8, 3)));

            const int col = cg * 32 + j;
            for (int t = 0; t < NT; ++t) {
                const __m512 a = _mm512_set1_ps(ff[t][col]);
                g[t][0] = _mm512_fmadd_ps(w0, a, g[t][0]);
                g[t][1] = _mm512_fmadd_ps(w1, a, g[t][1]);
                g[t][2] = _mm512_fmadd_ps(w2, a, g[t][2]);
                g[t][3] = _mm512_fmadd_ps(w3, a, g[t][3]);
            }
        }

        const uint8_t* sc = g_ptr + (size_t) r_base;
        const __m512 s0 = decode_e8m0_half_16(sc + 0);
        const __m512 s1 = decode_e8m0_half_16(sc + 16);
        const __m512 s2 = decode_e8m0_half_16(sc + 32);
        const __m512 s3 = decode_e8m0_half_16(sc + 48);
        for (int t = 0; t < NT; ++t) {
            acc[t][0] = _mm512_fmadd_ps(g[t][0], s0, acc[t][0]);
            acc[t][1] = _mm512_fmadd_ps(g[t][1], s1, acc[t][1]);
            acc[t][2] = _mm512_fmadd_ps(g[t][2], s2, acc[t][2]);
            acc[t][3] = _mm512_fmadd_ps(g[t][3], s3, acc[t][3]);
        }
    }

    if (out_dst != nullptr) {
        for (int t = 0; t < NT; ++t) {
            float* dst = out_dst[t] + r_base;
            for (int k = 0; k < 4; ++k) _mm512_storeu_ps(dst + k * 16, acc[t][k]);
        }
    } else {
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < 4; ++k) _mm512_store_ps(acc_buf[t] + k * 16, acc[t][k]);
    }
}

template <int NT>
void sparse_down_64(const uint8_t* w, int n_embd, const float* const* ff, float* const* out, int r0, int r1,
                    const SparseDownPlan& plan) {
    const int n_active = plan.n_active;
    if (n_active == 0) {
        for (int t = 0; t < NT; ++t) std::memset(out[t] + r0, 0, (size_t) (r1 - r0) * sizeof(float));
        return;
    }
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    // Two adjacent 64-row halves of a 128-row aligned pair share each 64-byte column cache line (bytes [0..31] and
    // [32..63]). Blocking active groups keeps the tile's lines hot in L1D across both halves without changing FMA order.
    constexpr int kTileGroups = 24;
    for (int r_base = r0; r_base < r1;) {
        if ((r_base & 127) == 0 && r_base + 128 <= r1 && n_active > kTileGroups) {
            alignas(64) float acc0[NT][64];
            alignas(64) float acc1[NT][64];
            for (int ai0 = 0; ai0 < n_active; ai0 += kTileGroups) {
                const int ai1 = ai0 + kTileGroups < n_active ? ai0 + kTileGroups : n_active;
                const bool first = ai0 == 0;
                float* const* dst = ai1 == n_active ? out : nullptr;
                sparse_down_64_tile<NT>(w, n_embd, group_bytes, col_stride, ff, plan.masks, plan.active_cg, ai0, ai1,
                                        r_base, true, acc0, first, dst);
                sparse_down_64_tile<NT>(w, n_embd, group_bytes, col_stride, ff, plan.masks, plan.active_cg, ai0, ai1,
                                        r_base + 64, false, acc1, first, dst);
            }
            r_base += 128;
        } else {
            alignas(64) float scratch[NT][64];
            sparse_down_64_tile<NT>(w, n_embd, group_bytes, col_stride, ff, plan.masks, plan.active_cg, 0, n_active,
                                    r_base, true, scratch, true, out);
            r_base += 64;
        }
    }
}

}  // namespace

bool mxfp4_512_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            default: gu_rows<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
        }
    }
}

void mxfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, a, o, r0, r1); break;
            default: down_rows<8>(w, row_bytes, n, a, o, r0, r1); break;
        }
    }
}

void mxfp4_512_sparse_down_plan(int n_ff, const float* const* ff, int nt, SparseDownPlan* plans) {
    if (nt <= 0 || n_ff <= 0 || plans == nullptr) return;
    constexpr int kSparseMaxT = 6;
    const int n_groups = n_ff / 32;
    int chunk = 0;
    for (int t0 = 0; t0 < nt; t0 += kSparseMaxT, ++chunk) {
        const int k = nt - t0 < kSparseMaxT ? nt - t0 : kSparseMaxT;
        const float* const* f = ff + t0;
        switch (k) {
            case 1: build_sparse_plan<1>(n_groups, f, plans[chunk]); break;
            case 2: build_sparse_plan<2>(n_groups, f, plans[chunk]); break;
            case 3: build_sparse_plan<3>(n_groups, f, plans[chunk]); break;
            case 4: build_sparse_plan<4>(n_groups, f, plans[chunk]); break;
            case 5: build_sparse_plan<5>(n_groups, f, plans[chunk]); break;
            default: build_sparse_plan<6>(n_groups, f, plans[chunk]); break;
        }
    }
}

void mxfp4_512_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1, const SparseDownPlan* plans) {
    if (nt <= 0 || r0 >= r1) return;
    constexpr int kSparseMaxT = 6;
    const int n_groups = n_ff / 32;
    const bool align128 = ((r1 - r0) % 128) == 0 && (r0 % 128) == 0;
    int chunk = 0;
    for (int t0 = 0; t0 < nt; t0 += kSparseMaxT, ++chunk) {
        const int k = nt - t0 < kSparseMaxT ? nt - t0 : kSparseMaxT;
        const float* const* f = ff + t0;
        float* const* o = out + t0;
        SparseDownPlan local;
        const SparseDownPlan* p = plans ? &plans[chunk] : &local;
        if (!plans) {
            switch (k) {
                case 1: build_sparse_plan<1>(n_groups, f, local); break;
                case 2: build_sparse_plan<2>(n_groups, f, local); break;
                case 3: build_sparse_plan<3>(n_groups, f, local); break;
                case 4: build_sparse_plan<4>(n_groups, f, local); break;
                case 5: build_sparse_plan<5>(n_groups, f, local); break;
                default: build_sparse_plan<6>(n_groups, f, local); break;
            }
        }
        if (align128 && k == 1) {
            sparse_down_128<1>(w_colmajor, n_embd, f, o, r0, r1, *p);
        } else if (align128 && k == 2) {
            sparse_down_128<2>(w_colmajor, n_embd, f, o, r0, r1, *p);
        } else {
            switch (k) {
                case 1: sparse_down_64<1>(w_colmajor, n_embd, f, o, r0, r1, *p); break;
                case 2: sparse_down_64<2>(w_colmajor, n_embd, f, o, r0, r1, *p); break;
                case 3: sparse_down_64<3>(w_colmajor, n_embd, f, o, r0, r1, *p); break;
                case 4: sparse_down_64<4>(w_colmajor, n_embd, f, o, r0, r1, *p); break;
                case 5: sparse_down_64<5>(w_colmajor, n_embd, f, o, r0, r1, *p); break;
                default: sparse_down_64<6>(w_colmajor, n_embd, f, o, r0, r1, *p); break;
            }
        }
    }
}

void mxfp4_512_relu2_cap(float* const* ff, int nt, int r0, int r1, float cap) noexcept {
    if (nt <= 0 || r0 >= r1) return;
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_cap = _mm512_set1_ps(cap);
    const __m512 v_inv_cap = _mm512_set1_ps(1.0f / cap);
    const __m512 v_clamp = _mm512_set1_ps(7.9053111f);
    const __m512 a13 = _mm512_set1_ps(-2.76076847742355e-16f);
    const __m512 a11 = _mm512_set1_ps(2.00018790482477e-13f);
    const __m512 a9 = _mm512_set1_ps(-8.60467152213735e-11f);
    const __m512 a7 = _mm512_set1_ps(5.12229709037114e-08f);
    const __m512 a5 = _mm512_set1_ps(1.48572235717979e-05f);
    const __m512 a3 = _mm512_set1_ps(6.37261928875436e-04f);
    const __m512 a1 = _mm512_set1_ps(4.89352455891786e-03f);
    const __m512 b6 = _mm512_set1_ps(1.19825839466702e-06f);
    const __m512 b4 = _mm512_set1_ps(1.18534705686654e-04f);
    const __m512 b2 = _mm512_set1_ps(2.26843463243900e-03f);
    const __m512 b0 = _mm512_set1_ps(4.89352518554385e-03f);

    const auto eval16 = [&](__m512 x) -> __m512 {
        const __mmask16 le0 = _mm512_cmp_ps_mask(x, v_zero, _CMP_LE_OQ);
        // Clamp second operand z so x86 vminps preserves NaNs verbatim.
        const __m512 z = _mm512_min_ps(v_clamp, _mm512_mul_ps(x, v_inv_cap));
        const __m512 z2 = _mm512_mul_ps(z, z);
        __m512 num = _mm512_fmadd_ps(a13, z2, a11);
        num = _mm512_fmadd_ps(num, z2, a9);
        num = _mm512_fmadd_ps(num, z2, a7);
        num = _mm512_fmadd_ps(num, z2, a5);
        num = _mm512_fmadd_ps(num, z2, a3);
        num = _mm512_fmadd_ps(num, z2, a1);
        num = _mm512_mul_ps(num, z);
        __m512 den = _mm512_fmadd_ps(b6, z2, b4);
        den = _mm512_fmadd_ps(den, z2, b2);
        den = _mm512_fmadd_ps(den, z2, b0);
        const __m512 v = _mm512_mask_mov_ps(_mm512_mul_ps(v_cap, _mm512_div_ps(num, den)), le0, v_zero);
        return _mm512_mul_ps(v, v);
    };

    for (int t = 0; t < nt; ++t) {
        float* p = ff[t];
        int r = r0;
        for (; r + 16 <= r1; r += 16) _mm512_storeu_ps(p + r, eval16(_mm512_loadu_ps(p + r)));
        if (r < r1) {
            const __mmask16 m = (__mmask16) ((1u << (r1 - r)) - 1u);
            _mm512_mask_storeu_ps(p + r, m, eval16(_mm512_maskz_loadu_ps(m, p + r)));
        }
    }
}

}  // namespace basalt::kernels::cpu
