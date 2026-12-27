// src/models/qwen4exp/kernels/kv_disk_prefetch.cu - elastic INT8-g16 / FP32 async disk prefetch selector kernels.
//
// Scans QsaState's elastic COW 160-byte INT8-g16 index companion `idx_q8` directly via 8-lane-per-block coalesced
// DP4A (zero duplicate static VRAM allocation or redundant quantization), falling back inline to FP32 `idx_pooled`
// for unsynced tail blocks or short contexts (< 64K) where `idx_q8` is unallocated.
#include "basalt/models/qwen4exp/kernels/kv_disk_prefetch.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_q8.hpp"
#include "basalt/log.hpp"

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

__device__ __forceinline__ int32_t pack_i8x4(float a, float b, float c, float d, float inv) {
    auto q = [inv](float x) -> uint32_t {
        const int v = isfinite(x) ? max(-127, min(127, __float2int_rn(x * inv))) : 0;
        return static_cast<uint32_t>(v) & 0xFFu;
    };
    return static_cast<int32_t>(q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24));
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
//   - Fast path [0, q8_chunks * 32): 8-lane-per-block coalesced INT8-g16 DP4A directly over QsaState's elastic
//     160 B/block `idx_q8` (100% cache-sector efficiency on codes + scales; per-group-of-16 query quantization).
//   - Tail / short-context path [q8_chunks * 32, lim): exact 8-lane-per-block FP32 dot product over `idx_pooled`
//     (covers the <= 63-block unsynced decode tail and short < 64K contexts where `idx_q8 == nullptr`).
// Writes coalesced 32-byte uint8_t score bins per 32-block warp chunk and runs thresh_stage on the last CTA.
template <int NQ>
__device__ void score_hist_thresh_stage(const KvDiskPrefetchDev& pf, const float* __restrict__ idx_pooled,
                                        int64_t pooled_stride, const uint8_t* __restrict__ idx_q8, int64_t q8_stride,
                                        const int32_t* __restrict__ idx_q8_synced, const float* __restrict__ q_idx,
                                        const int32_t* __restrict__ steps, int n_q, int pf_k,
                                        uint8_t* __restrict__ pf_scores, int cta, int n_cta) {
    alignas(16) __shared__ int4 sq[NQ * kIdxQHeads][8];
    __shared__ float sqs[NQ * kIdxQHeads][8];
    __shared__ uint32_t s_hist[NQ][kKvDiskPfHistBins];
    __shared__ uint8_t s_buf[NQ][kPfWarps][32];
    __shared__ int s_lim, s_q8_lim, s_last;

    if (threadIdx.x == 0) {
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
        for (int i = (int) threadIdx.x; i < NQ * kKvDiskPfHistBins; i += kPfThreads)
            (&s_hist[0][0])[i] = 0u;
        __syncthreads();

        const int lane = (int) (threadIdx.x & 31);
        const int warp = (int) (threadIdx.x >> 5);
        const int sub = lane & 7;
        const int grp = lane >> 3;
        const int warp_global = cta * kPfWarps + warp;
        const int total_warps = n_cta * kPfWarps;

        // Quantize query heads per group of 16 only when the fast INT8-g16 path will execute.
        const int q8_chunks = (idx_pooled != nullptr) ? (q8_lim >> 5) : ((q8_lim + 31) >> 5);
        if (q8_chunks > 0) {
            const int g16 = lane >> 2;
            const int l4 = lane & 3;
            const int total_qh = n_q * kIdxQHeads;
            for (int qh = warp; qh < total_qh; qh += kPfWarps) {
                const float4 v = reinterpret_cast<const float4*>(q_idx + (int64_t) qh * kIdxDim)[lane];
                float am = 0.0f;
                if (isfinite(v.x)) am = fmaxf(am, fabsf(v.x));
                if (isfinite(v.y)) am = fmaxf(am, fabsf(v.y));
                if (isfinite(v.z)) am = fmaxf(am, fabsf(v.z));
                if (isfinite(v.w)) am = fmaxf(am, fabsf(v.w));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;
                const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
                reinterpret_cast<int32_t*>(sq[qh])[lane] = pack_i8x4(v.x, v.y, v.z, v.w, inv);
                if (l4 == 0) sqs[qh][g16] = sc;
            }
            __syncthreads();

            int4 q0_r[kIdxQHeads];
            float qs0_r[kIdxQHeads];
            if constexpr (NQ == 1) {
#pragma unroll
                for (int h = 0; h < kIdxQHeads; ++h) {
                    q0_r[h] = sq[h][sub];
                    qs0_r[h] = sqs[h][sub];
                }
            }

            // Fast INT8-g16 DP4A scan: every 32-block chunk sits inside one contiguous 64-block chunk of idx_q8.
            for (int ch = warp_global; ch < q8_chunks; ch += total_warps) {
                const int b_chunk = ch << 5;
                const bool full_chunk = (b_chunk + 32 <= q8_lim);
                const uint8_t* chunk_base = pf_q8_row_ptr(idx_q8, q8_stride, b_chunk);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int off = (u << 2) + grp;
                    const bool valid = full_chunk || (b_chunk + off < q8_lim);
                    const uint8_t* row = chunk_base + (size_t) (valid ? off : 0) * kQsaDecQ8RowBytes;
                    const int4 k16 = valid ? __ldg(reinterpret_cast<const int4*>(row) + sub) : make_int4(0, 0, 0, 0);
                    const float ks =
                        valid ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(row + 128) + sub)))
                              : 0.0f;
#pragma unroll
                    for (int t = 0; t < NQ; ++t) {
                        if (t >= n_q) break;
                        float sc = 0.0f;
#pragma unroll
                        for (int h = 0; h < kIdxQHeads; ++h) {
                            int4 q16;
                            float qsc;
                            if constexpr (NQ == 1) {
                                q16 = q0_r[h];
                                qsc = qs0_r[h];
                            } else {
                                q16 = sq[t * kIdxQHeads + h][sub];
                                qsc = sqs[t * kIdxQHeads + h][sub];
                            }
                            int32_t acc = __dp4a(k16.x, q16.x, 0);
                            acc = __dp4a(k16.y, q16.y, acc);
                            acc = __dp4a(k16.z, q16.z, acc);
                            acc = __dp4a(k16.w, q16.w, acc);
                            float d = static_cast<float>(acc) * (ks * qsc);
                            d += __shfl_xor_sync(0xffffffffu, d, 4);
                            d += __shfl_xor_sync(0xffffffffu, d, 2);
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            if (valid && sub == 0 && d > 0.0f) sc += d;
                        }
                        if (valid && sub == 0) {
                            const uint8_t bn = pf_score_bin(sc);
                            s_buf[t][warp][off] = bn;
                            atomicAdd(&s_hist[t][bn], 1u);
                        }
                    }
                }
                __syncwarp();
                if (full_chunk || (b_chunk + lane < q8_lim)) {
#pragma unroll
                    for (int t = 0; t < NQ; ++t) {
                        if (t >= n_q) break;
                        pf_scores[(int64_t) t * pf.max_blocks + b_chunk + lane] = s_buf[t][warp][lane];
                    }
                }
            }
        }

        // Exact FP32 tail / short-context scan over `idx_pooled` for [q8_chunks * 32, lim).
        const int n_chunks = (lim + 31) >> 5;
        if (idx_pooled != nullptr && q8_chunks < n_chunks) {
            for (int ch = q8_chunks + warp_global; ch < n_chunks; ch += total_warps) {
                const int b_chunk = ch << 5;
                const bool full_chunk = (b_chunk + 32 <= lim);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int off = (u << 2) + grp;
                    const int b = b_chunk + off;
                    const bool valid = full_chunk || (b < lim);
                    const float4* kp = valid ? reinterpret_cast<const float4*>(
                                                   idx_pooled + (int64_t) b * pooled_stride + sub * 16)
                                             : nullptr;
                    const float4 k0 = valid ? __ldg(kp + 0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const float4 k1 = valid ? __ldg(kp + 1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const float4 k2 = valid ? __ldg(kp + 2) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const float4 k3 = valid ? __ldg(kp + 3) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int t = 0; t < NQ; ++t) {
                        if (t >= n_q) break;
                        float sc = 0.0f;
#pragma unroll
                        for (int h = 0; h < kIdxQHeads; ++h) {
                            const float4* qp = reinterpret_cast<const float4*>(
                                q_idx + ((int64_t) t * kIdxQHeads + h) * kIdxDim + sub * 16);
                            const float4 q0 = __ldg(qp + 0);
                            const float4 q1 = __ldg(qp + 1);
                            const float4 q2 = __ldg(qp + 2);
                            const float4 q3 = __ldg(qp + 3);
                            float d = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w +
                                      k1.x * q1.x + k1.y * q1.y + k1.z * q1.z + k1.w * q1.w +
                                      k2.x * q2.x + k2.y * q2.y + k2.z * q2.z + k2.w * q2.w +
                                      k3.x * q3.x + k3.y * q3.y + k3.z * q3.z + k3.w * q3.w;
                            d += __shfl_xor_sync(0xffffffffu, d, 4);
                            d += __shfl_xor_sync(0xffffffffu, d, 2);
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            if (valid && sub == 0 && d > 0.0f && isfinite(d)) sc += d;
                        }
                        if (valid && sub == 0) {
                            const uint8_t bn = pf_score_bin(sc);
                            s_buf[t][warp][off] = bn;
                            atomicAdd(&s_hist[t][bn], 1u);
                        }
                    }
                }
                __syncwarp();
                if (full_chunk || (b_chunk + lane < lim)) {
#pragma unroll
                    for (int t = 0; t < NQ; ++t) {
                        if (t >= n_q) break;
                        pf_scores[(int64_t) t * pf.max_blocks + b_chunk + lane] = s_buf[t][warp][lane];
                    }
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < NQ; ++t) {
            if (t >= n_q) break;
            uint32_t* g_hist = pf.pf_hist + (int64_t) t * kKvDiskPfHistBins;
            const uint32_t c = s_hist[t][threadIdx.x];
            if (c != 0u) atomicAdd(g_hist + threadIdx.x, c);
        }
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = (atomicAdd(&pf.pf_ctl[kKvDiskPfMaxRows + 3], 1) == n_cta - 1) ? 1 : 0;
    __syncthreads();
    if (!s_last) return;

    __threadfence();
    if (threadIdx.x == 0) pf.pf_ctl[kKvDiskPfMaxRows + 3] = 0;
    thresh_stage_inline(pf, lim, n_q, pf_k);
}

template <int NQ>
__global__ void __launch_bounds__(kPfThreads)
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
