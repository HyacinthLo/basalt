// src/models/qwen4exp/kernels/kv_disk_prefetch.cu - elastic INT8-g16 -> BF16 Tensor Core async disk prefetch kernels.
//
// Scans QsaState's elastic COW 160-byte INT8-g16 index companion `idx_q8` directly via coalesced 128-bit loads,
// inline dequantization to BF16x2 in conflict-free shared memory, and BF16 m16n8k16 Tensor Core MMA (zero static
// per-layer index VRAM allocation, zero duplicate quantization, zero query quantization error).  Falls back inline to
// FP32 `idx_pooled` for unsynced decode tail blocks or short contexts (< 64K) where `idx_q8` is unallocated.
#include "basalt/models/qwen4exp/kernels/kv_disk_prefetch.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_q8.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kIdxDim = 128;
constexpr int kIdxQHeads = 4;
constexpr int kPfThreads = 256;
constexpr int kPfWarps = kPfThreads / 32;
constexpr int kPfKStride = 36;   // 36 uint32_t = 72 BF16 (64 dims + 4-word pad: 0-way SMEM bank conflict)
constexpr int kPfQStride = 68;   // 68 uint32_t = 136 BF16 (128 dims + 4-word pad: 0-way SMEM bank conflict)
constexpr int kPfCollectGrid = 64;
// 256 monotone positive-float bins across [2^-6, 2^+10] (16 mantissa bins per power of 2 = 6.25% width):
// bin 0 = non-positive/non-finite, bin 1 = (0, 2^-6], bin 2..254 = [2^-6, 2^+10), bin 255 = >= 2^+10.
constexpr int kBinShift = 19;
constexpr int kBinBias = (0x3C800000 >> kBinShift) - 1;

static_assert(kQsaDecQ8RowBytes == 160, "expected 160-byte INT8-g16 idx_q8 row");
static_assert(kQsaDecQ8ChunkBlocks == 64, "expected 64-block chunked interleaving in idx_q8");

void check_pf(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    basalt::log::error("basalt", "kv_disk_prefetch: %s: %s", what, cudaGetErrorString(e));
    std::exit(1);
}

__device__ __forceinline__ const uint8_t* pf_q8_row_ptr(const uint8_t* base, int64_t stride, int64_t b) {
    return base + (b >> 6) * (stride << 6) + (b & 63) * kQsaDecQ8RowBytes;
}

__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ uint2 deq_i8x4_bf2(int32_t packed, float ks) {
    const uint32_t u = static_cast<uint32_t>(packed);
    const float f0 = static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * ks;
    const float f1 = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * ks;
    const float f2 = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * ks;
    const float f3 = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)) * ks;
    return make_uint2(bf2(f0, f1), bf2(f2, f3));
}

__device__ __forceinline__ void mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint8_t pf_score_bin(float sc) {
    if (!(sc > 0.0f) || !isfinite(sc)) return 0u;
    const uint32_t bits = __float_as_uint(sc);
    const int raw = static_cast<int>(bits >> kBinShift) - kBinBias;
    return static_cast<uint8_t>(raw <= 0 ? 1 : (raw >= kKvDiskPfHistBins - 1 ? kKvDiskPfHistBins - 1 : raw));
}

// Computes each row's 256-bin cutoff and resets the global histogram; executed inline by the last arriving scan CTA.
__device__ void thresh_stage_inline(const KvDiskPrefetchDev& pf, int lim, int n_q, int pf_k) {
    __shared__ uint32_t wsum[kPfWarps];
    __shared__ int s_cut;

    if (threadIdx.x == 0) {
        pf.pf_ctl[kKvDiskPfMaxRows + 0] = 0;   // pf_count
        pf.pf_ctl[kKvDiskPfMaxRows + 1] = 0;   // collect cta_arrived
        pf.pf_ctl[kKvDiskPfMaxRows + 2] = lim;
    }
    __syncthreads();
    if (lim <= 0) return;

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bin = (kKvDiskPfHistBins - 1) - tid;
    const uint32_t target = static_cast<uint32_t>(pf_k);

    for (int t = 0; t < n_q; ++t) {
        uint32_t* g_hist = pf.pf_hist + (int64_t) t * kKvDiskPfHistBins;
        const uint32_t c = bin > 0 ? g_hist[bin] : 0u;
        g_hist[bin] = 0u;

        uint32_t x = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) wsum[warp] = x;
        __syncthreads();
        if (warp == 0) {
            uint32_t wv = lane < kPfWarps ? wsum[lane] : 0u;
#pragma unroll
            for (int o = 1; o < kPfWarps; o <<= 1) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, wv, o);
                if (lane >= o) wv += y;
            }
            if (lane < kPfWarps) wsum[lane] = wv;
        }
        if (tid == 0) s_cut = 1;
        __syncthreads();

        const uint32_t incl = x + (warp > 0 ? wsum[warp - 1] : 0u);
        const uint32_t excl = incl - c;
        if (bin > 0 && excl < target && incl >= target) {
            const uint32_t need = target - excl;
            // Avoid spilling a large tie bin when excl already covers >= 87.5% of target and needs <= 25% of bin.
            const bool bump = (bin < kKvDiskPfHistBins - 1) && (need <= (c >> 2)) && (excl * 8u >= target * 7u);
            s_cut = bump ? (bin + 1) : bin;
        }
        __syncthreads();
        if (tid == 0) pf.pf_ctl[t] = s_cut;
        __syncthreads();
    }
}

// Stage 1 (fused scan + threshold):
//   - Fast path [0, q8_chunks * 32): coalesced 128-bit loads from QsaState's elastic 160 B/block INT8-g16 `idx_q8`,
//     register dequantization to BF16x2 in conflict-free SMEM `s_k[warp][16][36]`, and BF16 m16n8k16 Tensor Core MMA
//     against exact BF16 query heads `s_q[nt*8+g][64]` (identical arithmetic across NQ = 1, 2, 4, 8).
//   - Tail / short-context path [q8_chunks * 32, lim): exact BF16 m16n8k16 MMA directly over FP32 `idx_pooled`
//     (covers <= 63 unsynced decode tail blocks and short < 64K contexts where `idx_q8 == nullptr`).
template <int NQ>
__device__ void score_hist_thresh_stage(const KvDiskPrefetchDev& pf, const float* __restrict__ idx_pooled,
                                        int64_t pooled_stride, const uint8_t* __restrict__ idx_q8, int64_t q8_stride,
                                        const int32_t* __restrict__ idx_q8_synced, const float* __restrict__ q_idx,
                                        const int32_t* __restrict__ steps, int n_q, int pf_k,
                                        uint8_t* __restrict__ pf_scores, int cta, int n_cta) {
    constexpr int NT = (NQ + 1) / 2;
    alignas(16) __shared__ uint32_t s_k[kPfWarps][16][kPfKStride];
    alignas(16) __shared__ uint32_t s_q[NT * 8][kPfQStride];
    __shared__ uint32_t s_hist[NQ][kKvDiskPfHistBins];
    __shared__ uint8_t s_buf[NQ][kPfWarps][32];
    __shared__ int s_lim, s_q8_lim, s_last;

    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        const int64_t fl = pf.flushed_blocks != nullptr ? *pf.flushed_blocks : 0;
        int64_t lim64 = fl < pf.max_blocks ? fl : pf.max_blocks;
        int lim = static_cast<int>(lim64);
        const int nb0 = steps[kStepNBid];
        if (nb0 < lim) lim = nb0;
        if (lim < 0) lim = 0;
        int q8_lim = 0;
        if (idx_q8 != nullptr && idx_q8_synced != nullptr && q8_stride >= kQsaDecQ8RowBytes) {
            const int sy = *idx_q8_synced;
            if (sy > 0) q8_lim = sy < lim ? sy : lim;
        }
        if (idx_pooled == nullptr && q8_lim < lim) lim = q8_lim;
        s_lim = lim;
        s_q8_lim = q8_lim;
    }
    __syncthreads();
    const int lim = s_lim;
    const int q8_lim = s_q8_lim;

    if (lim > 0) {
        for (int i = tid; i < NQ * kKvDiskPfHistBins; i += kPfThreads) (&s_hist[0][0])[i] = 0u;
        for (int i = tid; i < NT * 8 * kPfQStride; i += kPfThreads) (&s_q[0][0])[i] = 0u;
        __syncthreads();

        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int grp8 = lane >> 2;    // 0..7 (block index within 8-block half-tile, or MMA row g)
        const int sub4 = lane & 3;     // 0..3 (group-of-16 index within 64-dim half, or MMA col l)
        const int sub16 = lane & 15;   // 0..15 (float4 index within 64-dim half for FP32 idx_pooled)
        const int grp2 = lane >> 4;    // 0..1 (block parity for FP32 idx_pooled)
        const int warp_global = cta * kPfWarps + warp;
        const int total_warps = n_cta * kPfWarps;

        // Load all n_q * 4 query heads (FP32 -> BF16x2, zeroing non-finite inputs) into s_q[qh][0..63].
        const int total_qh = n_q * kIdxQHeads;
        for (int qh = warp; qh < total_qh; qh += kPfWarps) {
            const float4 v = reinterpret_cast<const float4*>(q_idx + (int64_t) qh * kIdxDim)[lane];
            const float x0 = isfinite(v.x) ? v.x : 0.0f;
            const float x1 = isfinite(v.y) ? v.y : 0.0f;
            const float x2 = isfinite(v.z) ? v.z : 0.0f;
            const float x3 = isfinite(v.w) ? v.w : 0.0f;
            s_q[qh][lane * 2 + 0] = bf2(x0, x1);
            s_q[qh][lane * 2 + 1] = bf2(x2, x3);
        }
        __syncthreads();

        const int q8_chunks = (idx_pooled != nullptr) ? (q8_lim >> 5) : ((q8_lim + 31) >> 5);
        const int n_chunks = (lim + 31) >> 5;

        // Unified chunk loop: ch < q8_chunks reads compact 160 B/block INT8-g16 idx_q8 (3.2x bandwidth reduction),
        // while ch >= q8_chunks reads FP32 idx_pooled directly (<= 63 tail blocks or short < 64K contexts).
        for (int ch = warp_global; ch < n_chunks; ch += total_warps) {
            const int b_chunk = ch << 5;
            const bool use_q8 = (ch < q8_chunks);
            const int ch_lim = use_q8 ? q8_lim : lim;
            const bool full_chunk = (b_chunk + 32 <= ch_lim);
            const uint8_t* chunk_base = use_q8 ? pf_q8_row_ptr(idx_q8, q8_stride, b_chunk) : nullptr;

#pragma unroll
            for (int ts = 0; ts < 2; ++ts) {
                const int b0 = b_chunk + (ts << 4);
                float acc[NT][4] = {};

#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    if (use_q8) {
                        const int g_idx = kh * 4 + sub4;
#pragma unroll
                        for (int r2 = 0; r2 < 2; ++r2) {
                            const int rr = (r2 << 3) + grp8;
                            const bool vld = full_chunk || (b0 + rr < ch_lim);
                            const uint8_t* row =
                                chunk_base + (size_t) ((ts << 4) + (vld ? rr : 0)) * kQsaDecQ8RowBytes;
                            const int4 c16 =
                                vld ? __ldg(reinterpret_cast<const int4*>(row) + g_idx) : make_int4(0, 0, 0, 0);
                            const float ks =
                                vld ? __half2float(
                                          __ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(row + 128) + g_idx)))
                                    : 0.0f;
                            const uint2 p0 = deq_i8x4_bf2(c16.x, ks);
                            const uint2 p1 = deq_i8x4_bf2(c16.y, ks);
                            const uint2 p2 = deq_i8x4_bf2(c16.z, ks);
                            const uint2 p3 = deq_i8x4_bf2(c16.w, ks);
                            uint4* dst = reinterpret_cast<uint4*>(&s_k[warp][rr][sub4 * 8]);
                            dst[0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
                            dst[1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
                        }
                    } else {
                        const int dim_off = kh * 64;
#pragma unroll
                        for (int r2 = 0; r2 < 8; ++r2) {
                            const int rr = (r2 << 1) + grp2;
                            const int b = b0 + rr;
                            const float4 v =
                                (full_chunk || b < ch_lim)
                                    ? __ldg(reinterpret_cast<const float4*>(idx_pooled + (int64_t) b * pooled_stride +
                                                                            dim_off) +
                                            sub16)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            *reinterpret_cast<uint2*>(&s_k[warp][rr][sub16 * 2]) =
                                make_uint2(bf2(v.x, v.y), bf2(v.z, v.w));
                        }
                    }
                    __syncwarp();

#pragma unroll
                    for (int kstep = 0; kstep < 4; ++kstep) {
                        const int kw = kstep * 8 + sub4;
                        const uint32_t a[4] = {s_k[warp][grp8][kw], s_k[warp][grp8 + 8][kw],
                                               s_k[warp][grp8][kw + 4], s_k[warp][grp8 + 8][kw + 4]};
                        const int qw = kh * 32 + kw;
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            const uint32_t b0_q = s_q[nt * 8 + grp8][qw];
                            const uint32_t b1_q = s_q[nt * 8 + grp8][qw + 4];
                            mma_bf16_16816(acc[nt], a, b0_q, b1_q);
                        }
                    }
                    __syncwarp();
                }

                const int r0 = b0 + grp8;
                const int r1 = b0 + grp8 + 8;
                const bool v0 = full_chunk || (r0 < ch_lim);
                const bool v1 = full_chunk || (r1 < ch_lim);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    float p0 = fmaxf(0.0f, acc[nt][0]) + fmaxf(0.0f, acc[nt][1]);
                    float p1 = fmaxf(0.0f, acc[nt][2]) + fmaxf(0.0f, acc[nt][3]);
                    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
                    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
                    if ((sub4 & 1) == 0) {
                        const int tq = nt * 2 + (sub4 >> 1);
                        if (tq < n_q) {
                            if (v0) {
                                const uint8_t bn0 = pf_score_bin(p0);
                                s_buf[tq][warp][(ts << 4) + grp8] = bn0;
                                atomicAdd(&s_hist[tq][bn0], 1u);
                            }
                            if (v1) {
                                const uint8_t bn1 = pf_score_bin(p1);
                                s_buf[tq][warp][(ts << 4) + grp8 + 8] = bn1;
                                atomicAdd(&s_hist[tq][bn1], 1u);
                            }
                        }
                    }
                }
                __syncwarp();
            }

            if (full_chunk || (b_chunk + lane < ch_lim)) {
#pragma unroll
                for (int t = 0; t < NQ; ++t) {
                    if (t >= n_q) break;
                    pf_scores[(int64_t) t * pf.max_blocks + b_chunk + lane] = s_buf[t][warp][lane];
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < NQ; ++t) {
            if (t >= n_q) break;
            uint32_t* g_hist = pf.pf_hist + (int64_t) t * kKvDiskPfHistBins;
            const uint32_t c = s_hist[t][tid];
            if (c != 0u) atomicAdd(g_hist + tid, c);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(&pf.pf_ctl[kKvDiskPfMaxRows + 3], 1) == n_cta - 1) ? 1 : 0;
    __syncthreads();
    if (!s_last) return;

    __threadfence();
    if (tid == 0) pf.pf_ctl[kKvDiskPfMaxRows + 3] = 0;
    thresh_stage_inline(pf, lim, n_q, pf_k);
}

template <int NQ>
__global__ void __launch_bounds__(kPfThreads, 2)
disk_pf_score_hist_thresh_kernel(KvDiskPrefetchDev pf, const float* __restrict__ idx_pooled, int64_t pooled_stride,
                                 const uint8_t* __restrict__ idx_q8, int64_t q8_stride,
                                 const int32_t* __restrict__ idx_q8_synced, const float* __restrict__ q_idx,
                                 const int32_t* __restrict__ steps, int n_q, int pf_k,
                                 uint8_t* __restrict__ pf_scores) {
    score_hist_thresh_stage<NQ>(pf, idx_pooled, pooled_stride, idx_q8, q8_stride, idx_q8_synced, q_idx, steps, n_q,
                                pf_k, pf_scores, (int) blockIdx.x, (int) gridDim.x);
}

// Stage 2: collects predicted missing blocks (page_table[b] == -1) above any row's bin cutoff via warp-aggregated
// atomics and rings the prefetch doorbell without stalling the GPU.
__device__ void collect_stage(const KvDiskPrefetchDev& pf, const int32_t* __restrict__ page_table,
                              const uint8_t* __restrict__ pf_scores, int n_q, int max_emit, int cta, int n_cta) {
    __shared__ int s_lim;
    __shared__ uint8_t s_cut[kKvDiskPfMaxRows];
    __shared__ int s_last;

    if (threadIdx.x == 0) s_lim = pf.pf_ctl[kKvDiskPfMaxRows + 2];
    if ((int) threadIdx.x < n_q) s_cut[threadIdx.x] = static_cast<uint8_t>(pf.pf_ctl[threadIdx.x]);
    __syncthreads();

    const int lim = s_lim;
    if (lim <= 0) return;

    const int lane = (int) (threadIdx.x & 31);
    const int stride = n_cta * kPfThreads;
    for (int b_base = cta * kPfThreads; b_base < lim; b_base += stride) {
        const int b = b_base + (int) threadIdx.x;
        bool take = false;
        if (b < lim && __ldg(page_table + b) == -1) {
            for (int t = 0; t < n_q; ++t) {
                if (__ldg(pf_scores + (int64_t) t * pf.max_blocks + b) >= s_cut[t]) {
                    take = true;
                    break;
                }
            }
        }
        const unsigned mask = __ballot_sync(0xffffffffu, take);
        if (mask != 0u) {
            const int n_take = __popc(mask);
            int base = 0;
            if (lane == 0) base = atomicAdd(&pf.pf_ctl[kKvDiskPfMaxRows + 0], n_take);
            base = __shfl_sync(0xffffffffu, base, 0);
            if (take) {
                const int idx = base + __popc(mask & ((1u << lane) - 1u));
                if (idx < max_emit) pf.pf_blocks[idx] = b;
            }
        }
    }
    __threadfence();
    __syncthreads();

    if (threadIdx.x == 0) s_last = (atomicAdd(&pf.pf_ctl[kKvDiskPfMaxRows + 1], 1) == n_cta - 1) ? 1 : 0;
    __syncthreads();
    if (!s_last || threadIdx.x != 0) return;

    __threadfence();
    pf.pf_ctl[kKvDiskPfMaxRows + 1] = 0;
    int cnt = pf.pf_ctl[kKvDiskPfMaxRows + 0];
    if (cnt > max_emit) cnt = max_emit;
    if (cnt > 0 && pf.doorbell != nullptr && pf.doorbell->failed == 0) {
        const uint64_t seq = pf.doorbell->pf_gpu_seq + 1;
        pf.doorbell->pf_gpu_seq = seq;
        pf.doorbell->pf_layer = static_cast<uint32_t>(pf.layer);
        pf.doorbell->pf_count = static_cast<uint32_t>(cnt);
        __threadfence_system();
        pf.doorbell->pf_req_seq = seq;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(kPfThreads)
disk_pf_collect_kernel(KvDiskPrefetchDev pf, const int32_t* __restrict__ page_table,
                       const uint8_t* __restrict__ pf_scores, int n_q, int max_emit) {
    collect_stage(pf, page_table, pf_scores, n_q, max_emit, (int) blockIdx.x, (int) gridDim.x);
}

}  // namespace

void kv_disk_prefetch_select(const int32_t* page_table, const float* idx_pooled, int64_t pooled_stride,
                             const uint8_t* idx_q8, int64_t q8_stride, const int32_t* idx_q8_synced,
                             const float* q_idx, const int32_t* steps, int64_t n_q, const QsaShapes& s,
                             const KvDiskPrefetchDev& pf, uint8_t* pf_scores, void* stream, int pf_k) {
    if (page_table == nullptr || q_idx == nullptr || steps == nullptr || pf_scores == nullptr ||
        pf.doorbell == nullptr || pf.pf_blocks == nullptr || pf.pf_hist == nullptr || pf.pf_ctl == nullptr ||
        pf.pf_cap <= 0 || pf.layer < 0 || n_q <= 0 || n_q > kKvDiskPfMaxRows ||
        s.idx_dim != kIdxDim || s.idx_n_head != kIdxQHeads)
        return;
    const bool have_q8 = (idx_q8 != nullptr && idx_q8_synced != nullptr && q8_stride >= kQsaDecQ8RowBytes &&
                          (q8_stride % kQsaDecQ8RowBytes) == 0);
    const bool have_pooled = (idx_pooled != nullptr && pooled_stride >= kIdxDim && (pooled_stride & 3) == 0);
    if (!have_q8 && !have_pooled) return;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int nq = static_cast<int>(n_q);
    const int topk = pf_k > 0 ? pf_k : kKvDiskPrefetchTopK;

    const float* pooled_arg = have_pooled ? idx_pooled : nullptr;
    const uint8_t* q8_arg = have_q8 ? idx_q8 : nullptr;
    const int32_t* sy_arg = have_q8 ? idx_q8_synced : nullptr;

    const unsigned scan_grid =
        static_cast<unsigned>(std::min<int64_t>(192, std::max<int64_t>(1, (pf.max_blocks + 255) / 256)));
    if (nq == 1)
        disk_pf_score_hist_thresh_kernel<1><<<scan_grid, kPfThreads, 0, cs>>>(
            pf, pooled_arg, pooled_stride, q8_arg, q8_stride, sy_arg, q_idx, steps, nq, topk, pf_scores);
    else if (nq <= 2)
        disk_pf_score_hist_thresh_kernel<2><<<scan_grid, kPfThreads, 0, cs>>>(
            pf, pooled_arg, pooled_stride, q8_arg, q8_stride, sy_arg, q_idx, steps, nq, topk, pf_scores);
    else if (nq <= 4)
        disk_pf_score_hist_thresh_kernel<4><<<scan_grid, kPfThreads, 0, cs>>>(
            pf, pooled_arg, pooled_stride, q8_arg, q8_stride, sy_arg, q_idx, steps, nq, topk, pf_scores);
    else
        disk_pf_score_hist_thresh_kernel<8><<<scan_grid, kPfThreads, 0, cs>>>(
            pf, pooled_arg, pooled_stride, q8_arg, q8_stride, sy_arg, q_idx, steps, nq, topk, pf_scores);
    check_pf("pf_score_hist_thresh");

    const int max_emit = static_cast<int>(std::min<int64_t>(pf.pf_cap, n_q * 512));
    disk_pf_collect_kernel<<<kPfCollectGrid, kPfThreads, 0, cs>>>(pf, page_table, pf_scores, nq, max_emit);
    check_pf("pf_collect");
}

}  // namespace basalt::kernels
