// src/prefill/moe_iq_v2_dev.cuh - Device helpers, decoders, and v2 INT8 Tensor-Core kernel for moe_iq_v2.cu.
#pragma once

#include "basalt/prefill/moe_iq_v2.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>

namespace basalt::prefill::iq {
namespace {

constexpr int AB = 80;             // 64 int8 codes + {d0, d1, sum0, sum1}
constexpr int MAGIC = 0x4B400000;  // 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;

constexpr int T_Q2_K = GGML_TYPE_Q2_K;
constexpr int T_IQ2_XXS = GGML_TYPE_IQ2_XXS;
constexpr int T_IQ2_XS = GGML_TYPE_IQ2_XS;
constexpr int T_IQ2_S = GGML_TYPE_IQ2_S;
constexpr int T_IQ1_S = GGML_TYPE_IQ1_S;
constexpr int T_IQ3_XXS = GGML_TYPE_IQ3_XXS;
constexpr int T_IQ3_S = GGML_TYPE_IQ3_S;

static_assert(sizeof(block_q2_K) == 84 && sizeof(block_iq1_s) == 50 && sizeof(block_iq2_xxs) == 66 &&
                  sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 && sizeof(block_iq3_xxs) == 98 &&
                  sizeof(block_iq3_s) == 110,
              "IQ/Q2_K super-block sizes");

__host__ __device__ constexpr int block_bytes(int t) {
    return t == T_Q2_K ? 84
         : t == T_IQ1_S ? 50 : t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : 110;
}
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ2_XS || t == T_IQ2_S || t == T_Q2_K; }
__host__ __device__ constexpr bool needs_sum_a(int) { return false; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == T_Q2_K ? 0
         : t == T_IQ1_S ? 2048 * 4
         : t == T_IQ2_XXS ? 256 * 8
         : t == T_IQ2_XS ? 512 * 8
         : t == T_IQ2_S ? 1024 * 8
         : t == T_IQ3_XXS ? 256 * 4
         : 512 * 4;
}
__host__ __device__ constexpr float dsf(int t) {
    return t == T_Q2_K ? 1.0f : t == T_IQ1_S ? 0.125f : t == T_IQ3_XXS ? 0.25f : t == T_IQ3_S ? 1.0f : 0.125f;
}

struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
inline size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
inline Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}
inline int* item_counters(void* scratch, int64_t n_pairs, int n_expert) {
    const size_t tiles = (size_t) (n_pairs + kTileRows - 1) / kTileRows + (size_t) n_expert;
    const size_t at = (tiles_at(n_expert) + tiles * sizeof(int2) + 15) / 16 * 16;
    return (int*) ((uint8_t*) scratch + at);
}

// One warp per 64 values: stores 64 int8 codes + {d0, d1, (float) sum0, (float) sum1}.
__global__ void quant_act_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    const float v0 = x[w * 64 + lane], v1 = x[w * 64 + 32 + lane];
    float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    const int q0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0;
    const int q1 = a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
    int s0 = q0, s1 = q1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    uint8_t* out = xa + w * AB;
    out[lane] = (uint8_t) (int8_t) q0;
    out[32 + lane] = (uint8_t) (int8_t) q1;
    if (lane == 0) *(float4*) (out + 64) = make_float4(a0 / 127.0f, a1 / 127.0f, (float) s0, (float) s1);
}

// ---- GPU grouping against a device blob-pointer table (0 = expert skipped for this slice)
__global__ void count_blobs_kernel(const int32_t* __restrict__ ids, int64_t n, int E,
                                   const unsigned long long* __restrict__ blobs, int32_t* __restrict__ cnt) {
    extern __shared__ int32_t hist[];
    for (int e = threadIdx.x; e < E; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int e = ids[i];
        if ((unsigned) e < (unsigned) E && blobs[e] != 0ull) atomicAdd(&hist[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        if (hist[e]) atomicAdd(&cnt[e], hist[e]);
}

__device__ int block_excl_sum(int v, int* total, int* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = lane < nw ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        sh[lane] = s;
    }
    __syncthreads();
    const int r = x - v + (w > 0 ? sh[w - 1] : 0);
    *total = sh[nw - 1];
    __syncthreads();
    return r;
}

__global__ void scan_tiles_kernel(Tables tb, int E) {
    __shared__ int sh[32];
    const int e = threadIdx.x;
    const int c = e < E ? tb.cnt[e] : 0;
    const int nt = (c + kTileRows - 1) / kTileRows;
    int rows = 0, tiles = 0;
    const int o = block_excl_sum(c, &rows, sh);
    const int to = block_excl_sum(nt, &tiles, sh);
    if (e < E) {
        tb.off[e] = o;
        tb.fill[e] = o;
        tb.ts[e] = to;
        for (int i = 0; i < nt; ++i) tb.tiles[to + i] = make_int2(e, o + i * kTileRows);
    }
    if (e == 0) {
        tb.off[E] = rows;
        tb.ts[E] = tiles;
    }
}

__global__ void scan_bounds_kernel(const int32_t* __restrict__ bounds, Tables tb, int E) {
    __shared__ int sh[32];
    const int e = threadIdx.x;
    const int o = e < E ? bounds[e] : 0;
    const int c = e < E ? (bounds[e + 1] - o) : 0;
    const int nt = (c + kTileRows - 1) / kTileRows;
    int tiles = 0;
    const int to = block_excl_sum(nt, &tiles, sh);
    if (e < E) {
        tb.off[e] = o;
        tb.ts[e] = to;
        for (int i = 0; i < nt; ++i) tb.tiles[to + i] = make_int2(e, o + i * kTileRows);
    }
    if (e == 0) {
        tb.off[E] = bounds[E];
        tb.ts[E] = tiles;
    }
}

__global__ void place_blobs_kernel(const int32_t* __restrict__ ids, int64_t n, int k, int E,
                                   const unsigned long long* __restrict__ blobs, Tables tb, int32_t* __restrict__ slot,
                                   int32_t* __restrict__ src, const int32_t* __restrict__ base_off) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    if ((unsigned) e >= (unsigned) E || blobs[e] == 0ull) return;
    const int p = atomicAdd(&tb.fill[e], 1);
    const int base = base_off ? *base_off : 0;
    slot[i] = base + p;
    src[p] = (int32_t) (i / k);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
__device__ __forceinline__ void mma16_z(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
__device__ __forceinline__ uint32_t lds32_2a(const uint8_t* sm, uint32_t off) {
    const uint32_t* q = (const uint32_t*) (sm + (off & ~3u));
    return __byte_perm(q[0], q[1], (off & 2u) ? 0x5432u : 0x3210u);
}
__device__ __forceinline__ uint32_t lds16(const uint8_t* sm, uint32_t off) { return *(const uint16_t*) (sm + off); }
__device__ __forceinline__ uint32_t signed4(uint32_t gw, uint32_t nib) {
    const uint32_t s01 = (nib * 0x00204081u) & 0x01010101u;
    return (gw ^ (s01 * 0xFFu)) + s01;
}
__device__ __forceinline__ uint32_t ksign_nib(uint32_t s7, uint32_t hn) {
    return ((s7 >> (4 * hn)) & 15u) | (((uint32_t) __popc(s7) & hn) << 3);
}

template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_Q2_K) return nullptr;
    else if constexpr (T == T_IQ1_S) return iq1s_grid_gpu;
    else if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else return iq3s_grid;
}

template <int WT>
__device__ __forceinline__ void v2_dec(const uint8_t* sm, uint32_t ro, int ib, uint32_t t, const uint32_t* grid,
                                       float ds, uint32_t& lo, uint32_t& hi, float& dw0, float& dw1,
                                       uint32_t& sc_packed) {
    const uint32_t l = t >> 1, hn = t & 1;
    sc_packed = 0;
    if constexpr (WT == T_Q2_K) {
        const uint32_t n128 = (uint32_t) (ib >> 2), sh = 2u * (uint32_t) (ib & 3);
        const uint32_t q0 = lds32_2a(sm, ro + 16 + 32 * n128 + 4 * t);
        const uint32_t q1 = lds32_2a(sm, ro + 32 + 32 * n128 + 4 * t);
        lo = (q0 >> sh) & 0x03030303u;
        hi = (q1 >> sh) & 0x03030303u;
        const uint32_t s0 = sm[ro + 2 * ib], s1 = sm[ro + 2 * ib + 1];
        sc_packed = s0 | (s1 << 8);   // [0..3]=sc0, [4..7]=m0, [8..11]=sc1, [12..15]=m1
        dw0 = ds;
        dw1 = 0.f;
    } else if constexpr (WT == T_IQ1_S) {
        const uint32_t qh = lds16(sm, ro + 34 + 2 * ib);
        const uint32_t ia = sm[ro + 2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
        const uint32_t ib2 = sm[ro + 2 + 4 * ib + 2 + l] | (((qh >> (3 * l + 6)) & 7u) << 8);
        const uint32_t sh = 4 * hn;
        const uint32_t bias = (qh & 0x8000u) ? 0x09090909u : 0x07070707u;
        lo = __vsub4(((grid[ia] >> sh) & 0x0F0F0F0Fu) << 3, bias);
        hi = __vsub4(((grid[ib2] >> sh) & 0x0F0F0F0Fu) << 3, bias);
        dw0 = ds * (float) (((qh >> 11) & 0x0Eu) + 1u);
        dw1 = 0.f;
    } else if constexpr (WT == T_IQ3_XXS) {
        const uint32_t qa = sm[ro + 2 + 8 * ib + t], qb = sm[ro + 6 + 8 * ib + t];
        const uint32_t w2 = lds32_2a(sm, ro + 66 + 4 * ib);
        lo = signed4(grid[qa], ksign_nib((w2 >> (7 * l)) & 127u, hn));
        hi = signed4(grid[qb], ksign_nib((w2 >> (7 * l + 14)) & 127u, hn));
        dw0 = dw1 = ds * (float) (2 * (w2 >> 28) + 1);
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t qa = sm[ro + 2 + 8 * ib + t], qb = sm[ro + 6 + 8 * ib + t], qh = sm[ro + 66 + ib];
        const uint32_t sa = sm[ro + 74 + 4 * ib + l], sb = sm[ro + 76 + 4 * ib + l];
        lo = signed4(grid[qa | (((qh >> t) & 1u) << 8)], (sa >> (4 * hn)) & 15u);
        hi = signed4(grid[qb | (((qh >> (4 + t)) & 1u) << 8)], (sb >> (4 * hn)) & 15u);
        const uint32_t sc = (sm[ro + 106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
        dw0 = dw1 = ds * (float) (2 * sc + 1);
    } else if constexpr (WT == T_IQ2_XXS) {
        const uint32_t qa = sm[ro + 2 + 8 * ib + l], qb = sm[ro + 4 + 8 * ib + l];
        const uint32_t w1 = lds32_2a(sm, ro + 6 + 8 * ib);
        lo = signed4(grid[2 * qa + hn], ksign_nib((w1 >> (7 * l)) & 127u, hn));
        hi = signed4(grid[2 * qb + hn], ksign_nib((w1 >> (7 * l + 14)) & 127u, hn));
        dw0 = dw1 = ds * (float) (2 * (w1 >> 28) + 1);
    } else if constexpr (WT == T_IQ2_XS) {
        const uint32_t ca = lds16(sm, ro + 2 + 8 * ib + 2 * l), cb = lds16(sm, ro + 6 + 8 * ib + 2 * l);
        lo = signed4(grid[2 * (ca & 511u) + hn], ksign_nib(ca >> 9, hn));
        hi = signed4(grid[2 * (cb & 511u) + hn], ksign_nib(cb >> 9, hn));
        const uint32_t sc = sm[ro + 66 + ib];
        sc_packed = (2u * (sc & 15u) + 1u) | ((2u * (sc >> 4) + 1u) << 8);
        dw0 = ds;
        dw1 = 0.f;
    } else {  // T_IQ2_S
        const uint32_t qh = sm[ro + 66 + ib];
        const uint32_t qa = sm[ro + 2 + 4 * ib + l] | (((qh >> (2 * l)) & 3u) << 8);
        const uint32_t qb = sm[ro + 4 + 4 * ib + l] | (((qh >> (2 * l + 4)) & 3u) << 8);
        const uint32_t sa = sm[ro + 34 + 4 * ib + l], sb = sm[ro + 36 + 4 * ib + l];
        lo = signed4(grid[2 * qa + hn], (sa >> (4 * hn)) & 15u);
        hi = signed4(grid[2 * qb + hn], (sb >> (4 * hn)) & 15u);
        const uint32_t sc = sm[ro + 74 + ib];
        sc_packed = (2u * (sc & 15u) + 1u) | ((2u * (sc >> 4) + 1u) << 8);
        dw0 = ds;
        dw1 = 0.f;
    }
}
#endif

constexpr int V2_THREADS = 256;
constexpr int V2_WR = 256;
constexpr int V2_NR = kTileRows;  // 128
constexpr int V2_CSTR = 144;      // 128 codes + 16 pad
constexpr int V2_PF = 2;
constexpr int V2_SMEM_MAX = 99 * 1024;

template <int WT> struct V2Cfg {
    static constexpr int RB = block_bytes(WT);
    static constexpr int CPR = 2;  // 256-value super-block = 2 chunks of 128
    static constexpr bool P16 = per16(WT);
    static constexpr bool SUM_A = needs_sum_a(WT);
    // Use 16-byte cp.async for all formats except IQ3_S (RB=110); SLOT=64 for IQ1_S (RB=50), 96 for IQ2_S/IQ2_XS grids.
    static constexpr int CG = (WT == T_IQ3_S) ? 4 : 16;
    static constexpr int SLOT = (WT == T_IQ2_S || WT == T_IQ2_XS) ? 96
                              : (RB + CG - 2 <= 64 ? 64 : (RB + CG - 2 <= 80 ? 80 : 112));
    static constexpr int NP = SLOT / CG;
    static constexpr int ACT_PARTS = SUM_A ? 16 : 12;
    static constexpr int ACT_BYTES = V2_NR * V2_CSTR + (SUM_A ? 8 : 4) * V2_NR * 4;
    static constexpr int OFF_RAW = 2 * ACT_BYTES;
    static constexpr int RAWBUF = V2_WR * SLOT;
    static constexpr int OFF_SROW = OFF_RAW + 2 * RAWBUF;
    static constexpr int OFF_GRID = OFF_SROW + V2_NR * 4;
    static constexpr int GSM = OFF_GRID + grid_bytes(WT) + 16 <= V2_SMEM_MAX ? grid_bytes(WT) : 0;
    static constexpr int OFF_MISC = OFF_GRID + GSM;
    static constexpr int SMEM = OFF_MISC + 16;

    static_assert(SLOT >= RB + CG - 2 && SLOT % CG == 0 && (RAWBUF % 16 == 0) && SMEM <= V2_SMEM_MAX, "v2 smem");
    static_assert((V2_WR * NP) % V2_THREADS == 0 && (V2_NR * ACT_PARTS) % V2_THREADS == 0, "v2 copy");
    static_assert(16 * V2_NR * 4 <= ACT_BYTES, "H scale and sum exchange fits in unused act stage");
};

template <int WT, bool GU, bool BF16_OUT = false>
__global__ void __launch_bounds__(V2_THREADS, 1)
v2_iq_kernel(const Geom geo, int n_expert, const unsigned long long* __restrict__ blobs, const Tables tb,
             const uint8_t* __restrict__ act, const int32_t* __restrict__ src, uint8_t* __restrict__ out,
             void* __restrict__ dm_ptr, const int32_t* __restrict__ base_off, int* __restrict__ ctr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = V2Cfg<WT>;
    extern __shared__ __align__(16) uint8_t smem[];
    int* srow = (int*) (smem + C::OFF_SROW);
    int* misc = (int*) (smem + C::OFF_MISC);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const uint32_t t = lane & 3;

    const uint32_t* gs = (const uint32_t*) grid_src<WT>();
    const uint32_t* sgrid = gs;
    if constexpr (C::GSM > 0) {
        for (int i = tid; i < C::GSM / 4; i += V2_THREADS) ((uint32_t*) (smem + C::OFF_GRID))[i] = gs[i];
        sgrid = (const uint32_t*) (smem + C::OFF_GRID);
    }

    const int K = GU ? geo.n_embd : geo.n_ff;
    const int nc = K >> 7;
    const int nu = nc >> 1;
    const int nfb = (GU ? (2 * geo.n_ff) : geo.n_embd) / V2_WR;
    const int act_ld = (K >> 6) * AB;
    const int h_ld = (geo.n_ff >> 6) * AB;
    const int nwork = tb.ts[n_expert] * nfb;
    const int dm_base = (!GU && base_off) ? *base_off : 0;
    const int b_lane = ((lane & 7) + 8 * (lane >> 4)) * V2_CSTR + 16 * ((lane >> 3) & 1);

    auto row_ptr = [&](const uint8_t* bl, int f, int r) -> const uint8_t* {
        if constexpr (GU)
            return bl + ((r & 8) ? geo.up_off : 0) + (size_t) (128 * f + 8 * (r >> 4) + (r & 7)) * geo.gu_row;
        else
            return bl + geo.down_off + (size_t) (V2_WR * f + r) * geo.d_row;
    };
    auto prefetch_unit = [&](const uint8_t* p, int u) {
        pf_l2(p + u * C::RB);
        pf_l2(p + u * C::RB + C::RB - 1);
    };

    if (tid == 0) misc[0] = atomicAdd(ctr, 1);
    __syncthreads();
    int w = misc[0];
    while (w < nwork) {
        const int2 tl = tb.tiles[w / nfb];
        const int fb = w % nfb, e = tl.x, row0 = tl.y;
        const int nrows = min(V2_NR, tb.off[e + 1] - row0);
        const int npairs = (nrows + 15) >> 4;
        const uint8_t* blob = (const uint8_t*) blobs[e];
        int nxt = 0;
        if (tid == 0) nxt = atomicAdd(ctr, 1);
        if (tid < V2_NR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : 0;

        uint32_t lo4[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
                lo4[i][hh] = (uint32_t) (uintptr_t) row_ptr(blob, fb, 32 * warp + 16 * i + 8 * hh + g) & (C::CG - 1u);
        const uint8_t* myrow = row_ptr(blob, fb, tid);
        __syncthreads();

        auto load_raw = [&](int u) {
            const int dst = C::OFF_RAW + (u & 1) * C::RAWBUF;
#pragma unroll
            for (int k = 0; k < V2_WR * C::NP / V2_THREADS; ++k) {
                const int idx = tid + k * V2_THREADS, r = idx / C::NP, p = idx - r * C::NP;
                const uint8_t* a = row_ptr(blob, fb, r) + u * C::RB;
                const uint32_t mis = (uint32_t) (uintptr_t) a & (C::CG - 1u);
                if (p < (int) ((mis + C::RB + C::CG - 1) / C::CG)) {
                    if constexpr (C::CG == 16) cp16(smem + dst + r * C::SLOT + 16 * p, a - mis + 16 * p);
                    else cp4(smem + dst + r * C::SLOT + 4 * p, a - mis + 4 * p);
                }
            }
        };
        auto load_act = [&](int c) {
            const int so = (c & 1) * C::ACT_BYTES;
#pragma unroll
            for (int k = 0; k < V2_NR * C::ACT_PARTS / V2_THREADS; ++k) {
                const int idx = tid + k * V2_THREADS, r = idx / C::ACT_PARTS, p = idx - r * C::ACT_PARTS;
                if (r >= nrows) break;
                const uint8_t* s = act + (size_t) srow[r] * (size_t) act_ld + (size_t) (2 * c) * AB;
                if (p < 8) {
                    cp16(smem + so + r * V2_CSTR + 16 * p, s + (p >> 2) * AB + 16 * (p & 3));
                } else if (p < 12) {
                    cp4(smem + so + V2_NR * V2_CSTR + 4 * ((p - 8) * V2_NR + r),
                        s + ((p - 8) >> 1) * AB + 64 + 4 * (p & 1));
                } else if constexpr (C::SUM_A) {
                    cp4(smem + so + V2_NR * V2_CSTR + 4 * V2_NR * 4 + 4 * ((p - 12) * V2_NR + r),
                        s + ((p - 12) >> 1) * AB + 72 + 4 * (p & 1));
                }
            }
        };

        load_raw(0);
        load_act(0);
        cp_commit();
#pragma unroll
        for (int u = 1; u <= V2_PF; ++u)
            if (u < nu) prefetch_unit(myrow, u);

        float acc[2][16][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        uint32_t pr[2][2];
        float dd[2][2];
        [[maybe_unused]] float dmin_b[2][2];
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            cp_wait<0>();
            __syncthreads();
            if (c + 1 < nc) {
                load_act(c + 1);
                if (((c + 1) & 1) == 0) {
                    const int u = (c + 1) >> 1;
                    load_raw(u);
                    if (u + V2_PF < nu) prefetch_unit(myrow, u + V2_PF);
                }
            }
            cp_commit();
            if (c == 1) {
                const int wn = misc[1];
                if (wn < nwork) {
                    const int2 tn = tb.tiles[wn / nfb];
                    const uint8_t* nrow = row_ptr((const uint8_t*) blobs[tn.x], wn % nfb, tid);
#pragma unroll
                    for (int u = 0; u < V2_PF; ++u)
                        if (u < nu) prefetch_unit(nrow, u);
                }
            }
            if ((c & 1) == 0) {
                const int u = c >> 1;
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        pr[i][hh] = C::OFF_RAW + (u & 1) * C::RAWBUF + (32 * warp + 16 * i + 8 * hh + g) * C::SLOT +
                                    ((lo4[i][hh] + u * C::RB) & (C::CG - 1u));
                        if constexpr (WT == T_Q2_K) {
                            dd[i][hh] = half_at(lds16(smem, pr[i][hh] + 80));
                            dmin_b[i][hh] = half_at(lds16(smem, pr[i][hh] + 82));
                        } else {
                            dd[i][hh] = half_at(lds16(smem, pr[i][hh])) * dsf(WT);
                        }
                    }
            }
            const int so = (c & 1) * C::ACT_BYTES;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t a[2][4];
                float dw[2][2], nm[2][2];
                [[maybe_unused]] float dw2[2][2];
                [[maybe_unused]] uint32_t scp[2][2];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        uint32_t lo, hi, sp;
                        float d0, d1;
                        v2_dec<WT>(smem, pr[i][hh], 4 * (c & 1) + j, t, sgrid, dd[i][hh], lo, hi, d0, d1, sp);
                        a[i][hh] = lo;
                        a[i][2 + hh] = hi;
                        dw[i][hh] = d0;
                        nm[i][hh] = -MAGICF * d0;
                        if constexpr (C::P16) {
                            scp[i][hh] = sp;
                        } else if constexpr (C::SUM_A) {
                            dw2[i][hh] = d1;  // IQ1_S delta
                        }
                    }
                const float* sdx = (const float*) (smem + so + V2_NR * V2_CSTR) + j * V2_NR;
                [[maybe_unused]] const float* ssa =
                    C::SUM_A ? ((const float*) (smem + so + V2_NR * V2_CSTR + 4 * V2_NR * 4) + j * V2_NR) : nullptr;
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    if (np >= npairs) break;
                    uint32_t bq[4];
                    ldsm4(bq, smem + so + b_lane + np * 16 * V2_CSTR + 32 * j);
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        const float2 dx = *(const float2*) (sdx + 16 * np + 8 * nn + 2 * t);
                        [[maybe_unused]] float2 sa;
                        if constexpr (C::SUM_A) sa = *(const float2*) (ssa + 16 * np + 8 * nn + 2 * t);
                        [[maybe_unused]] int s_lo[4], s_hi[4];
                        if constexpr (WT == T_Q2_K) {
                            mma16_z(s_lo, 0x01010101u, 0x01010101u, bq[2 * nn]);
                            mma16_z(s_hi, 0x01010101u, 0x01010101u, bq[2 * nn + 1]);
                        }
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            float* ac = acc[i][2 * np + nn];
                            if constexpr (C::P16) {
                                int d[4], ev[4];
                                mma16_z(d, a[i][0], a[i][1], bq[2 * nn]);
                                mma16_z(ev, a[i][2], a[i][3], bq[2 * nn + 1]);
                                if constexpr (WT == T_Q2_K) {
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const int h = q >> 1, tk = q & 1;
                                        const uint32_t sp = scp[i][h];
                                        const int qt = d[q] * (int) (sp & 15u) + ev[q] * (int) ((sp >> 8) & 15u);
                                        const int mt = s_lo[tk] * (int) ((sp >> 4) & 15u) +
                                                       s_hi[tk] * (int) ((sp >> 12) & 15u);
                                        const float v = __fmaf_rn((float) qt, dd[i][h], -(float) mt * dmin_b[i][h]);
                                        ac[q] = __fmaf_rn(v, tk ? dx.y : dx.x, ac[q]);
                                    }
                                } else {
                                    const float dd0x = dd[i][0] * dx.x, dd0y = dd[i][0] * dx.y;
                                    const float dd1x = dd[i][1] * dx.x, dd1y = dd[i][1] * dx.y;
                                    const int s0a = (int) (scp[i][0] & 0xFFu), s0b = (int) (scp[i][0] >> 8);
                                    const int s1a = (int) (scp[i][1] & 0xFFu), s1b = (int) (scp[i][1] >> 8);
                                    ac[0] = __fmaf_rn((float) (d[0] * s0a + ev[0] * s0b), dd0x, ac[0]);
                                    ac[1] = __fmaf_rn((float) (d[1] * s0a + ev[1] * s0b), dd0y, ac[1]);
                                    ac[2] = __fmaf_rn((float) (d[2] * s1a + ev[2] * s1b), dd1x, ac[2]);
                                    ac[3] = __fmaf_rn((float) (d[3] * s1a + ev[3] * s1b), dd1y, ac[3]);
                                }
                                continue;
                            }
                            int d[4];
                            mma32(d, a[i], bq[2 * nn], bq[2 * nn + 1]);
                            if constexpr (C::SUM_A) {
                                const float v0 = __fmaf_rn(dw2[i][0], sa.x, __int_as_float(d[0]) - MAGICF);
                                const float v1 = __fmaf_rn(dw2[i][0], sa.y, __int_as_float(d[1]) - MAGICF);
                                const float v2 = __fmaf_rn(dw2[i][1], sa.x, __int_as_float(d[2]) - MAGICF);
                                const float v3 = __fmaf_rn(dw2[i][1], sa.y, __int_as_float(d[3]) - MAGICF);
                                ac[0] = __fmaf_rn(v0 * dw[i][0], dx.x, ac[0]);
                                ac[1] = __fmaf_rn(v1 * dw[i][0], dx.y, ac[1]);
                                ac[2] = __fmaf_rn(v2 * dw[i][1], dx.x, ac[2]);
                                ac[3] = __fmaf_rn(v3 * dw[i][1], dx.y, ac[3]);
                            } else {
                                ac[0] = __fmaf_rn(__fmaf_rn(__int_as_float(d[0]), dw[i][0], nm[i][0]), dx.x, ac[0]);
                                ac[1] = __fmaf_rn(__fmaf_rn(__int_as_float(d[1]), dw[i][0], nm[i][0]), dx.y, ac[1]);
                                ac[2] = __fmaf_rn(__fmaf_rn(__int_as_float(d[2]), dw[i][1], nm[i][1]), dx.x, ac[2]);
                                ac[3] = __fmaf_rn(__fmaf_rn(__int_as_float(d[3]), dw[i][1], nm[i][1]), dx.y, ac[3]);
                            }
                        }
                    }
                }
            }
            if (c == 0 && tid == 0) misc[1] = nxt;
        }

        if constexpr (GU) {
            float* sam = (float*) (smem + (nc & 1) * C::ACT_BYTES);
            const float lim = geo.clamp;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    float am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float gt = acc[i][n][cc], up = acc[i][n][2 + cc];
                        if (lim > 0.0f) {
                            gt = fminf(gt, lim);
                            up = fmaxf(fminf(up, lim), -lim);
                        }
                        const float h = (gt / (1.0f + __expf(-gt))) * up;
                        acc[i][n][cc] = h;
                        am = fmaxf(am, fabsf(h));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    acc[0][n][2 + cc] = am;
                    if (g == 0) sam[warp * V2_NR + 8 * n + 2 * t + cc] = am;
                }
            __syncthreads();
            const int blk = 4 * fb + (warp >> 1), hh = blk & 1;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int r = 8 * n + 2 * (int) t + cc;
                    if (r < nrows) {
                        const float am = fmaxf(acc[0][n][2 + cc], sam[(warp ^ 1) * V2_NR + r]);
                        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                        uint8_t* o = out + (size_t) (row0 + r) * (size_t) h_ld + (blk >> 1) * AB;
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int qv = __float2int_rn(acc[i][n][cc] * inv);
                            o[32 * hh + 16 * (warp & 1) + 8 * i + g] = (uint8_t) (int8_t) qv;
                        }
                        if ((warp & 1) == 0 && g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = 8 * n + 2 * (int) t + (q & 1);
                        if (r < nrows) {
                            const size_t idx = (size_t) (dm_base + row0 + r) * (size_t) geo.n_embd + V2_WR * fb +
                                               32 * warp + 16 * i + 8 * (q >> 1) + g;
                            if constexpr (BF16_OUT)
                                static_cast<uint16_t*>(dm_ptr)[idx] =
                                    __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][n][q]));
                            else
                                static_cast<float*>(dm_ptr)[idx] = acc[i][n][q];
                        }
                    }
        }
        __syncthreads();
        w = misc[1];
    }
#endif
}

}  // namespace
}  // namespace basalt::prefill::iq
