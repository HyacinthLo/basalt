// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#include "basalt/kernels/cpu/expert_layout.hpp"

#define BASALT_MXFP4_VNNI 0
#define BASALT_MXFP4_EXPORT(name) name##_base
#include "mxfp4_avx2_rows.inc"

namespace basalt::kernels::cpu {

bool mxfp4_256_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_gu_rows_vnni(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
    else mxfp4_256_gu_rows_base(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
}

void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_down_rows_vnni(w, row_bytes, n, act, nt, out, r0, r1);
    else mxfp4_256_down_rows_base(w, row_bytes, n, act, nt, out, r0, r1);
}

// Column-major sparse W_down. Keep the AVX-512 order of FP32 FMAs within a group and across its half-scales.
// Each pass uses at most eight YMM group sums. Accumulators between groups live in L1.
namespace {
constexpr int kMaxGroups = kMaxN / 32;
static_assert(kMaxGroups == SparseDownPlan::kMaxGroups);

inline __m256 e8m0_half_8(const uint8_t* p) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) p));
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i sub_m = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    if (_mm256_testz_si256(sub_m, sub_m)) [[likely]] return _mm256_castsi256_ps(normal);
    const __m256i sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, sub, sub_m));
}

// The 8 int8 weights of rows [8v, 8v + 8) of a pass, as floats: from the pass's decoded bytes `wi8` (lane v of 16 bytes
// per 128-bit register) in the order the AVX-512 rows convert them.
inline __m256 cvt8(__m128i wi8, int half) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(half ? _mm_srli_si128(wi8, 8) : wi8));
}

template <int NT>
void build_sparse_plan(int n_groups, const float* const* ff, SparseDownPlan& plan) {
    const __m256 z = _mm256_setzero_ps();
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            for (int q = 0; q < 4; ++q)
                mask |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp + 8 * q), z, _CMP_NEQ_UQ)) << (8 * q);
        }
        if (mask != 0) {
            plan.masks[n_active] = mask;
            plan.active_cg[n_active] = cg;
            ++n_active;
        }
    }
    plan.n_active = n_active;
}

template <int NT, int RP>
void rows(const uint8_t* w, int n_embd, const float* const* ff, float* const* out, int r0, int r1,
          const SparseDownPlan& plan) {
    static_assert(RP == 16 || RP == 32 || RP == 64);
    constexpr int V = RP / 8;
    static_assert(NT * V <= 8);
    const int n_active = plan.n_active;
    if (n_active == 0) {
        for (int t = 0; t < NT; ++t) std::memset(out[t] + r0, 0, (size_t) (r1 - r0) * sizeof(float));
        return;
    }
    const uint32_t* masks = plan.masks;
    const int* active_cg = plan.active_cg;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();

    constexpr int kPfAhead = 2;
    for (int r_base = r0; r_base < r1; r_base += 64) {
        const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        for (int p = 0; p < 64; p += RP) {
            // rows r_base + p ..: the low nibbles of the column's bytes p.. for the first 32 rows, the high ones of
            // bytes p - 32.. for the last 32
            const int b0 = p & 31, hi_half = p >= 32;
            alignas(32) float acc[NT][RP];
            for (int t = 0; t < NT; ++t)
                for (int v = 0; v < V; ++v) _mm256_store_ps(acc[t] + 8 * v, z);
            if (p == 0) {
                const int prime = n_active < kPfAhead ? n_active : kPfAhead;
                for (int pi = 0; pi < prime; ++pi) pf_group(pi);
            }
            for (int ai = 0; ai < n_active; ++ai) {
                if (p == 0 && ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
                const int cg = active_cg[ai];
                uint32_t mask = masks[ai];
                const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
                const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
                __m256 g[NT][V];
                for (int t = 0; t < NT; ++t)
                    for (int v = 0; v < V; ++v) g[t][v] = z;
                while (mask) {
                    const int j = std::countr_zero(mask);
                    mask &= mask - 1;
                    const uint8_t* cp = cols + (size_t) j * col_stride;
                    const int col = cg * 32 + j;
                    __m256 a[NT];
                    for (int t = 0; t < NT; ++t) a[t] = _mm256_set1_ps(ff[t][col]);
                    if constexpr (RP == 64) {
                        const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
                        const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
                        const __m128i wq[4] = {
                            _mm_shuffle_epi8(values, _mm_and_si128(q0, m4b)),
                            _mm_shuffle_epi8(values, _mm_and_si128(q1, m4b)),
                            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q0, 4), m4b)),
                            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q1, 4), m4b))};
                        // Constant indices let the compiler keep all eight group sums in registers.
                        static_assert(NT == 1);
                        const auto add = [&](int v) {
                            const __m256 wv = cvt8(wq[v >> 1], v & 1);
                            g[0][v] = _mm256_fmadd_ps(wv, a[0], g[0][v]);
                        };
                        add(0); add(1); add(2); add(3);
                        add(4); add(5); add(6); add(7);
                    } else {
                        const __m128i q = _mm_loadu_si128((const __m128i*) (cp + b0));
                        __m128i nib = hi_half ? _mm_srli_epi16(q, 4) : q;
                        const __m128i w0 = _mm_shuffle_epi8(values, _mm_and_si128(nib, m4b));
                        __m128i w1 = w0;
                        if constexpr (RP == 32) {
                            const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + b0 + 16));
                            nib = hi_half ? _mm_srli_epi16(q1, 4) : q1;
                            w1 = _mm_shuffle_epi8(values, _mm_and_si128(nib, m4b));
                        }
                        for (int v = 0; v < V; ++v) {
                            const __m256 wv = cvt8(v < 2 ? w0 : w1, v & 1);
                            for (int t = 0; t < NT; ++t) g[t][v] = _mm256_fmadd_ps(wv, a[t], g[t][v]);
                        }
                    }
                }
                const uint8_t* sc = g_ptr + (size_t) r_base + (size_t) p;
                for (int v = 0; v < V; ++v) {
                    const __m256 s = e8m0_half_8(sc + 8 * v);
                    for (int t = 0; t < NT; ++t)
                        _mm256_store_ps(acc[t] + 8 * v, _mm256_fmadd_ps(g[t][v], s, _mm256_load_ps(acc[t] + 8 * v)));
                }
            }
            for (int t = 0; t < NT; ++t) {
                float* dst = out[t] + r_base + p;
                for (int v = 0; v < V; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_load_ps(acc[t] + 8 * v));
            }
        }
    }
}
}  // namespace

void mxfp4_256_sparse_down_plan(int n_ff, const float* const* ff, int nt, SparseDownPlan* plans) {
    if (nt <= 0 || n_ff <= 0 || plans == nullptr) return;
    const int n_groups = n_ff / 32;
    int chunk = 0;
    for (int t = 0; t < nt; t += 4, ++chunk) {
        switch (nt - t) {
            case 1: build_sparse_plan<1>(n_groups, ff + t, plans[chunk]); break;
            case 2: build_sparse_plan<2>(n_groups, ff + t, plans[chunk]); break;
            case 3: build_sparse_plan<3>(n_groups, ff + t, plans[chunk]); break;
            default: build_sparse_plan<4>(n_groups, ff + t, plans[chunk]); break;
        }
    }
}

void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1, const SparseDownPlan* plans) {
    if (nt <= 0 || r0 >= r1) return;
    const int n_groups = n_ff / 32;
    int chunk = 0;
    for (int t = 0; t < nt; t += 4, ++chunk) {
        SparseDownPlan local;
        const SparseDownPlan* p = plans ? &plans[chunk] : &local;
        const int rem = nt - t;
        if (!plans) {
            switch (rem) {
                case 1: build_sparse_plan<1>(n_groups, ff + t, local); break;
                case 2: build_sparse_plan<2>(n_groups, ff + t, local); break;
                case 3: build_sparse_plan<3>(n_groups, ff + t, local); break;
                default: build_sparse_plan<4>(n_groups, ff + t, local); break;
            }
        }
        switch (rem) {
            case 1: rows<1, 64>(w_colmajor, n_embd, ff + t, out + t, r0, r1, *p); break;
            case 2: rows<2, 32>(w_colmajor, n_embd, ff + t, out + t, r0, r1, *p); break;
            case 3: rows<3, 16>(w_colmajor, n_embd, ff + t, out + t, r0, r1, *p); break;
            default: rows<4, 16>(w_colmajor, n_embd, ff + t, out + t, r0, r1, *p); break;
        }
    }
}

void mxfp4_256_relu2_cap(float* const* ff, int nt, int r0, int r1, float cap) noexcept {
    if (nt <= 0 || r0 >= r1) return;
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_cap = _mm256_set1_ps(cap);
    const __m256 v_inv_cap = _mm256_set1_ps(1.0f / cap);
    const __m256 v_clamp = _mm256_set1_ps(7.9053111f);
    const __m256 a13 = _mm256_set1_ps(-2.76076847742355e-16f);
    const __m256 a11 = _mm256_set1_ps(2.00018790482477e-13f);
    const __m256 a9 = _mm256_set1_ps(-8.60467152213735e-11f);
    const __m256 a7 = _mm256_set1_ps(5.12229709037114e-08f);
    const __m256 a5 = _mm256_set1_ps(1.48572235717979e-05f);
    const __m256 a3 = _mm256_set1_ps(6.37261928875436e-04f);
    const __m256 a1 = _mm256_set1_ps(4.89352455891786e-03f);
    const __m256 b6 = _mm256_set1_ps(1.19825839466702e-06f);
    const __m256 b4 = _mm256_set1_ps(1.18534705686654e-04f);
    const __m256 b2 = _mm256_set1_ps(2.26843463243900e-03f);
    const __m256 b0 = _mm256_set1_ps(4.89352518554385e-03f);

    const auto eval8 = [&](__m256 x) -> __m256 {
        const __m256 le0 = _mm256_cmp_ps(x, v_zero, _CMP_LE_OQ);
        // Clamp second operand z so x86 vminps preserves NaNs verbatim.
        const __m256 z = _mm256_min_ps(v_clamp, _mm256_mul_ps(x, v_inv_cap));
        const __m256 z2 = _mm256_mul_ps(z, z);
        __m256 num = _mm256_fmadd_ps(a13, z2, a11);
        num = _mm256_fmadd_ps(num, z2, a9);
        num = _mm256_fmadd_ps(num, z2, a7);
        num = _mm256_fmadd_ps(num, z2, a5);
        num = _mm256_fmadd_ps(num, z2, a3);
        num = _mm256_fmadd_ps(num, z2, a1);
        num = _mm256_mul_ps(num, z);
        __m256 den = _mm256_fmadd_ps(b6, z2, b4);
        den = _mm256_fmadd_ps(den, z2, b2);
        den = _mm256_fmadd_ps(den, z2, b0);
        const __m256 v = _mm256_blendv_ps(_mm256_mul_ps(v_cap, _mm256_div_ps(num, den)), v_zero, le0);
        return _mm256_mul_ps(v, v);
    };

    for (int t = 0; t < nt; ++t) {
        float* p = ff[t];
        int r = r0;
        for (; r + 8 <= r1; r += 8) _mm256_storeu_ps(p + r, eval8(_mm256_loadu_ps(p + r)));
        if (r < r1) {
            alignas(32) float tmp[8] = {};
            const int rem = r1 - r;
            std::memcpy(tmp, p + r, (size_t) rem * sizeof(float));
            _mm256_store_ps(tmp, eval8(_mm256_load_ps(tmp)));
            std::memcpy(p + r, tmp, (size_t) rem * sizeof(float));
        }
    }
}

}  // namespace basalt::kernels::cpu
