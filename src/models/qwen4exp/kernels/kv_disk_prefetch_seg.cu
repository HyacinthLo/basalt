// src/models/qwen4exp/kernels/kv_disk_prefetch_seg.cu - multi-slot BF16 Tensor Core async NVMe prefetch selector.
//
// Runs at R[L-1.5] (during MoE(L-2)) in multi-slot --kv-disk batch windows. Scans each active segment's elastic
// idx_pooled keys directly via BF16 m16n8k16 MMA (zero static per-slot INT8 index allocation), computes per-row
// 256-bin score thresholds, collects fair-capped (owner, block) misses where page_table[b] == -1, and rings the
// multi-owner prefetch doorbell without stalling the GPU.  Fully CUDA-graph-capturable across dynamic segment splits.
#include "basalt/models/qwen4exp/kernels/kv_disk_prefetch.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kSegDim = 128;
constexpr int kSegQHeads = 4;
constexpr int kSegThreads = 256;
constexpr int kSegWarps = kSegThreads / 32;
constexpr int kSegRowChunk = 8;
constexpr int kSegKStride = 36;   // 36 uint32_t = 72 BF16 (64 dims + 4-word pad: 0-way SMEM bank conflict)
constexpr int kSegQStride = 68;   // 68 uint32_t = 136 BF16 (128 dims + 4-word pad: 0-way SMEM bank conflict)

// Matches kv_disk_prefetch.cu's monotone positive-float histogram bins [2^-6, 2^+10].
constexpr int kSegBinShift = 19;
constexpr int kSegBinBias = (0x3C800000 >> kSegBinShift) - 1;

// Offsets inside pf_ctl[4 * kKvDiskPfMaxBatchRows + 8].
constexpr int kCtlCountOff = kKvDiskPfMaxBatchRows + 0;
constexpr int kCtlCollectArrOff = kKvDiskPfMaxBatchRows + 1;
constexpr int kCtlSegLimOff = kKvDiskPfMaxBatchRows + 2;
constexpr int kCtlSegArrOff = 2 * kKvDiskPfMaxBatchRows + 2;
constexpr int kCtlSegEmitOff = 3 * kKvDiskPfMaxBatchRows + 2;

void check_seg_pf(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    basalt::log::error("basalt", "kv_disk_prefetch_seg: %s: %s", what, cudaGetErrorString(e));
    std::exit(1);
}

__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint8_t seg_score_bin(float sc) {
    if (!(sc > 0.0f) || !isfinite(sc)) return 0u;
    const uint32_t bits = __float_as_uint(sc);
    const int raw = static_cast<int>(bits >> kSegBinShift) - kSegBinBias;
    return static_cast<uint8_t>(raw <= 0 ? 1 : (raw >= kKvDiskPfHistBins - 1 ? kKvDiskPfHistBins - 1 : raw));
}

// Computes 256-bin thresholds for rows [first, first + len) of one segment and resets pf_hist for those rows.
__device__ void seg_thresh_inline(const KvDiskPrefetchDev& pf, int first, int len, int pf_k) {
    __shared__ uint32_t wsum[kSegWarps];
    __shared__ int s_cut;

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bin = (kKvDiskPfHistBins - 1) - tid;
    const uint32_t target = static_cast<uint32_t>(pf_k);

    for (int t = 0; t < len; ++t) {
        const int row = first + t;
        uint32_t* g_hist = pf.pf_hist + (int64_t) row * kKvDiskPfHistBins;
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
            uint32_t wv = lane < kSegWarps ? wsum[lane] : 0u;
#pragma unroll
            for (int o = 1; o < kSegWarps; o <<= 1) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, wv, o);
                if (lane >= o) wv += y;
            }
            if (lane < kSegWarps) wsum[lane] = wv;
        }
        if (tid == 0) s_cut = 1;
        __syncthreads();
        const uint32_t incl = x + (warp > 0 ? wsum[warp - 1] : 0u);
        const uint32_t excl = incl - c;
        if (bin > 0 && excl < target && incl >= target) {
            const uint32_t need = target - excl;
            const bool bump = (bin < kKvDiskPfHistBins - 1) && (need <= (c >> 2)) && (excl * 8u >= target * 7u);
            s_cut = bump ? (bin + 1) : bin;
        }
        __syncthreads();
        if (tid == 0) pf.pf_ctl[row] = s_cut;
        __syncthreads();
    }
}

// Stage 1: per-segment BF16 Tensor Core MMA scan over flushed elastic idx_pooled keys + fused last-CTA threshold.
__device__ void seg_score_hist_thresh_stage(QsaSegTable seg_tab, KvDiskPrefetchDev pf, const float* __restrict__ q_idx,
                                            const int32_t* __restrict__ steps, int n_q, int pf_k,
                                            uint8_t* __restrict__ pf_scores, int cta, int n_cta, int seg_idx) {
    alignas(16) __shared__ uint32_t s_k[kSegWarps][16][kSegKStride];
    alignas(16) __shared__ uint32_t s_q[kSegRowChunk * kSegQHeads][kSegQStride];
    __shared__ uint32_t s_hist[kSegRowChunk][kKvDiskPfHistBins];
    __shared__ uint8_t s_buf[kSegRowChunk][kSegWarps][32];
    __shared__ int s_lim, s_last;

    const int tid = (int) threadIdx.x;

    // Reset global Stage 2 counters once from CTA (0, 0) before any early exit.
    if (cta == 0 && seg_idx == 0) {
        if (tid == 0) {
            pf.pf_ctl[kCtlCountOff] = 0;
            pf.pf_ctl[kCtlCollectArrOff] = 0;
        }
        for (int i = tid; i < kKvDiskPfMaxBatchRows; i += kSegThreads) pf.pf_ctl[kCtlSegEmitOff + i] = 0;
    }

    const QsaSeg sg = seg_tab.segs[seg_idx];
    if (sg.slot < 0 || sg.len <= 0 || sg.first < 0 || sg.first >= n_q) {
        if (cta == 0 && tid == 0) pf.pf_ctl[kCtlSegLimOff + seg_idx] = 0;
        return;
    }
    const int owner = sg.slot;
    const int first = sg.first;
    const int len = (first + sg.len <= n_q) ? sg.len : (n_q - first);
    const QsaSegSlot sl = seg_tab.slots[owner];

    if (tid == 0) {
        int lim = 0;
        const int prev_miss = (pf.last_disk_miss != nullptr) ? pf.last_disk_miss[pf.layer] : -1;
        const int skip_thresh = static_cast<int>(gridDim.y) * 4;
        if ((prev_miss < 0 || prev_miss >= skip_thresh) && sl.pooled != nullptr && sl.pooled_stride >= kSegDim &&
            (sl.pooled_stride & 3) == 0 && sl.page_table != nullptr && pf.flushed_blocks != nullptr &&
            pf.n_qsa_layers > 0) {
            const int64_t fl = pf.flushed_blocks[(int64_t) owner * pf.n_qsa_layers + pf.layer];
            int64_t lim64 = fl < pf.max_blocks ? fl : pf.max_blocks;
            lim = static_cast<int>(lim64);
            const int nb0 = steps[first * kStepCount + kStepNBid];
            if (nb0 < lim) lim = nb0;
            if (lim < 0) lim = 0;
        }
        s_lim = lim;
    }
    __syncthreads();
    const int lim = s_lim;

    if (lim > 0) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int sub16 = lane & 15;
        const int grp2 = lane >> 4;
        const int g = lane >> 2;
        const int l = lane & 3;
        const int n_chunks = (lim + 31) >> 5;
        const int warp_global = cta * kSegWarps + warp;
        const int total_warps = n_cta * kSegWarps;

        for (int row_off = 0; row_off < len; row_off += kSegRowChunk) {
            const int rlen = (len - row_off < kSegRowChunk) ? (len - row_off) : kSegRowChunk;
            const int nt_max = (rlen + 1) >> 1;

            for (int i = tid; i < rlen * kKvDiskPfHistBins; i += kSegThreads) (&s_hist[0][0])[i] = 0u;
            for (int i = tid; i < nt_max * 8 * kSegQStride; i += kSegThreads) (&s_q[0][0])[i] = 0u;
            __syncthreads();

            // Load rlen * 4 query heads (FP32 -> BF16x2) into s_q[qh][0..63].
            const int total_qh = rlen * kSegQHeads;
            for (int qh = warp; qh < total_qh; qh += kSegWarps) {
                const float4 v =
                    reinterpret_cast<const float4*>(q_idx + ((int64_t) (first + row_off) * kSegQHeads + qh) * kSegDim)[lane];
                s_q[qh][lane * 2 + 0] = bf2(v.x, v.y);
                s_q[qh][lane * 2 + 1] = bf2(v.z, v.w);
            }
            __syncthreads();

            for (int ch = warp_global; ch < n_chunks; ch += total_warps) {
                const int b_chunk = ch << 5;
                const bool full_chunk = (b_chunk + 32 <= lim);
#pragma unroll
                for (int ts = 0; ts < 2; ++ts) {
                    const int b0 = b_chunk + (ts << 4);
                    float acc[4][4] = {};

#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int dim_off = kh * 64;
#pragma unroll
                        for (int r2 = 0; r2 < 8; ++r2) {
                            const int rr = (r2 << 1) + grp2;
                            const int b = b0 + rr;
                            const float4 v =
                                (full_chunk || b < lim)
                                    ? __ldg(reinterpret_cast<const float4*>(sl.pooled +
                                                                            (int64_t) b * sl.pooled_stride + dim_off) +
                                            sub16)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            *reinterpret_cast<uint2*>(&s_k[warp][rr][sub16 * 2]) =
                                make_uint2(bf2(v.x, v.y), bf2(v.z, v.w));
                        }
                        __syncwarp();

#pragma unroll
                        for (int kstep = 0; kstep < 4; ++kstep) {
                            const int kw = kstep * 8 + l;
                            const uint32_t a[4] = {s_k[warp][g][kw], s_k[warp][g + 8][kw],
                                                   s_k[warp][g][kw + 4], s_k[warp][g + 8][kw + 4]};
                            const int qw = kh * 32 + kw;
#pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                if (nt >= nt_max) break;
                                const uint32_t b0_q = s_q[nt * 8 + g][qw];
                                const uint32_t b1_q = s_q[nt * 8 + g][qw + 4];
                                mma_bf16_16816(acc[nt], a, b0_q, b1_q);
                            }
                        }
                        __syncwarp();
                    }

                    const int r0 = b0 + g;
                    const int r1 = b0 + g + 8;
                    const bool v0 = full_chunk || (r0 < lim);
                    const bool v1 = full_chunk || (r1 < lim);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (nt >= nt_max) break;
                        float p0 = fmaxf(0.0f, acc[nt][0]) + fmaxf(0.0f, acc[nt][1]);
                        float p1 = fmaxf(0.0f, acc[nt][2]) + fmaxf(0.0f, acc[nt][3]);
                        p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
                        p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
                        if ((l & 1) == 0) {
                            const int tq = nt * 2 + (l >> 1);
                            if (tq < rlen) {
                                if (v0) {
                                    const uint8_t bn0 = seg_score_bin(p0);
                                    s_buf[tq][warp][(ts << 4) + g] = bn0;
                                    atomicAdd(&s_hist[tq][bn0], 1u);
                                }
                                if (v1) {
                                    const uint8_t bn1 = seg_score_bin(p1);
                                    s_buf[tq][warp][(ts << 4) + g + 8] = bn1;
                                    atomicAdd(&s_hist[tq][bn1], 1u);
                                }
                            }
                        }
                    }
                    __syncwarp();
                }
                if (full_chunk || (b_chunk + lane < lim)) {
                    for (int t = 0; t < rlen; ++t) {
                        pf_scores[(int64_t) (first + row_off + t) * pf.max_blocks + b_chunk + lane] =
                            s_buf[t][warp][lane];
                    }
                }
            }
            __syncthreads();

            for (int t = 0; t < rlen; ++t) {
                uint32_t* g_hist = pf.pf_hist + (int64_t) (first + row_off + t) * kKvDiskPfHistBins;
                const uint32_t c = s_hist[t][tid];
                if (c != 0u) atomicAdd(g_hist + tid, c);
            }
            __syncthreads();
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(&pf.pf_ctl[kCtlSegArrOff + seg_idx], 1) == n_cta - 1) ? 1 : 0;
    __syncthreads();
    if (!s_last) return;

    __threadfence();
    if (tid == 0) {
        pf.pf_ctl[kCtlSegArrOff + seg_idx] = 0;
        pf.pf_ctl[kCtlSegLimOff + seg_idx] = lim;
    }
    if (lim > 0) seg_thresh_inline(pf, first, len, pf_k);
}

__global__ void __launch_bounds__(kSegThreads, 2)
disk_pf_seg_score_kernel(QsaSegTable seg_tab, KvDiskPrefetchDev pf, const float* __restrict__ q_idx,
                         const int32_t* __restrict__ steps, int n_q, int pf_k, uint8_t* __restrict__ pf_scores) {
    seg_score_hist_thresh_stage(seg_tab, pf, q_idx, steps, n_q, pf_k, pf_scores, (int) blockIdx.x, (int) gridDim.x,
                                (int) blockIdx.y);
}

// Stage 2: collects fair-capped (owner, block) misses across all active segments and rings the multi-owner doorbell.
// Every CTA in grid (kSegCollectCtasPerSeg x n_seg) participates in the arrival barrier for graph capturability.
__device__ void seg_collect_stage(QsaSegTable seg_tab, KvDiskPrefetchDev pf, const uint8_t* __restrict__ pf_scores,
                                  int n_q, int cta, int n_cta_per_seg, int seg_idx, int n_seg) {
    __shared__ int s_lim, s_seg_cap, s_last;
    __shared__ uint8_t s_cut[kKvDiskPfMaxBatchRows];

    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        const int lim = pf.pf_ctl[kCtlSegLimOff + seg_idx];
        s_lim = lim;
        if (lim > 0) {
            int active = 0;
            for (int j = 0; j < n_seg; ++j)
                if (pf.pf_ctl[kCtlSegLimOff + j] > 0) ++active;
            int budget = static_cast<int>(pf.pf_cap);
            const int prev_miss = (pf.last_disk_miss != nullptr) ? pf.last_disk_miss[pf.layer] : -1;
            if (prev_miss >= 0) {
                const int dyn = prev_miss * 2 + active * 32;
                if (dyn < budget) budget = dyn;
            }
            int cap = active > 0 ? (budget / active) : budget;
            if (cap < 1) cap = 1;
            if (cap > static_cast<int>(pf.pf_cap)) cap = static_cast<int>(pf.pf_cap);
            s_seg_cap = cap;
        }
    }
    __syncthreads();

    const int lim = s_lim;
    if (lim > 0) {
        const QsaSeg sg = seg_tab.segs[seg_idx];
        const int owner = sg.slot;
        const int first = sg.first;
        const int len = (first + sg.len <= n_q) ? sg.len : (n_q - first);
        const int32_t* pt = seg_tab.slots[owner].page_table;
        if (tid < len) s_cut[tid] = static_cast<uint8_t>(pf.pf_ctl[first + tid]);
        __syncthreads();

        const int seg_cap = s_seg_cap;
        const int max_emit = static_cast<int>(pf.pf_cap);
        const int lane = tid & 31;
        const int stride = n_cta_per_seg * kSegThreads;
        // Two-pass consensus priority: Pass 0 sweeps high-confidence blocks across [0, lim) (>=2 agreeing draft rows,
        // single-row segment, or >=3 bin margin above cutoff); Pass 1 fills any remaining budget with single-row hits.
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1 && len <= 1) break;
            for (int b_base = cta * kSegThreads; b_base < lim; b_base += stride) {
                int seg_now = 0;
                if (lane == 0) seg_now = __ldcg(&pf.pf_ctl[kCtlSegEmitOff + seg_idx]);
                seg_now = __shfl_sync(0xffffffffu, seg_now, 0);
                if (seg_now >= seg_cap) break;
                const int b = b_base + tid;
                bool take = false;
                if (b < lim && __ldg(pt + b) == -1) {
                    int hits = 0;
                    int best_margin = -1;
                    for (int t = 0; t < len; ++t) {
                        const uint8_t sc = __ldg(pf_scores + (int64_t) (first + t) * pf.max_blocks + b);
                        const uint8_t cut = s_cut[t];
                        if (sc >= cut) {
                            ++hits;
                            const int margin = static_cast<int>(sc) - static_cast<int>(cut);
                            if (margin > best_margin) best_margin = margin;
                        }
                    }
                    const bool high_conf = (hits >= 2) || (len == 1 && hits >= 1) || (hits >= 1 && best_margin >= 3);
                    take = (pass == 0) ? high_conf : (hits == 1 && !high_conf);
                }
                const unsigned mask = __ballot_sync(0xffffffffu, take);
                if (mask != 0u) {
                    const int n_take = __popc(mask);
                    int seg_base = 0;
                    if (lane == 0) seg_base = atomicAdd(&pf.pf_ctl[kCtlSegEmitOff + seg_idx], n_take);
                    seg_base = __shfl_sync(0xffffffffu, seg_base, 0);
                    const int rank = __popc(mask & ((1u << lane) - 1u));
                    const bool emit = take && (seg_base + rank < seg_cap);
                    const unsigned emask = __ballot_sync(0xffffffffu, emit);
                    if (emask != 0u) {
                        const int n_emit = __popc(emask);
                        int gbase = 0;
                        if (lane == 0) gbase = atomicAdd(&pf.pf_ctl[kCtlCountOff], n_emit);
                        gbase = __shfl_sync(0xffffffffu, gbase, 0);
                        if (emit) {
                            const int idx = gbase + __popc(emask & ((1u << lane) - 1u));
                            if (idx < max_emit) {
                                pf.pf_owners[idx] = owner;
                                pf.pf_blocks[idx] = b;
                            }
                        }
                    }
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    const int total_ctas = n_cta_per_seg * n_seg;
    if (tid == 0) s_last = (atomicAdd(&pf.pf_ctl[kCtlCollectArrOff], 1) == total_ctas - 1) ? 1 : 0;
    __syncthreads();
    if (!s_last || tid != 0) return;

    __threadfence();
    pf.pf_ctl[kCtlCollectArrOff] = 0;
    int cnt = pf.pf_ctl[kCtlCountOff];
    const int max_emit = static_cast<int>(pf.pf_cap);
    if (cnt > max_emit) cnt = max_emit;
    if (cnt > 0 && pf.doorbell != nullptr && pf.doorbell->failed == 0) {
        const uint64_t seq = pf.doorbell->pf_gpu_seq + 1;
        pf.doorbell->pf_gpu_seq = seq;
        pf.doorbell->pf_layer = static_cast<uint32_t>(pf.layer);
        pf.doorbell->pf_count = static_cast<uint32_t>(cnt);
        pf.doorbell->pf_multi_owner = 1u;
        __threadfence_system();
        pf.doorbell->pf_req_seq = seq;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(kSegThreads)
disk_pf_seg_collect_kernel(QsaSegTable seg_tab, KvDiskPrefetchDev pf, const uint8_t* __restrict__ pf_scores, int n_q) {
    seg_collect_stage(seg_tab, pf, pf_scores, n_q, (int) blockIdx.x, (int) gridDim.x, (int) blockIdx.y,
                      (int) gridDim.y);
}

}  // namespace

void kv_disk_prefetch_select_seg(const QsaSegTable& seg_tab, const float* q_idx, const int32_t* steps, int64_t n_q,
                                 const QsaShapes& s, const KvDiskPrefetchDev& pf, uint8_t* pf_scores, void* stream,
                                 int pf_k) {
    if (seg_tab.slots == nullptr || seg_tab.segs == nullptr || seg_tab.n_seg <= 0 || q_idx == nullptr ||
        steps == nullptr || pf_scores == nullptr || pf.doorbell == nullptr || pf.pf_owners == nullptr ||
        pf.pf_blocks == nullptr || pf.pf_hist == nullptr || pf.pf_ctl == nullptr || pf.flushed_blocks == nullptr ||
        pf.pf_cap <= 0 || pf.layer < 0 || pf.n_qsa_layers <= 0 || pf.max_rows < kKvDiskPfMaxBatchRows ||
        n_q <= 0 || n_q > kKvDiskPfMaxBatchRows || seg_tab.n_seg > kKvDiskPfMaxBatchRows || s.idx_dim != kSegDim ||
        s.idx_n_head != kSegQHeads)
        return;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int nq = static_cast<int>(n_q);
    const int n_seg = seg_tab.n_seg;
    const int topk = pf_k > 0 ? pf_k : kKvDiskPrefetchTopK;

    const int64_t max_score_per_seg = std::clamp<int64_t>(192 / n_seg, 4, 32);
    const unsigned ctas_per_seg =
        static_cast<unsigned>(std::min<int64_t>(max_score_per_seg, std::max<int64_t>(1, (pf.max_blocks + 511) / 512)));
    disk_pf_seg_score_kernel<<<dim3(ctas_per_seg, static_cast<unsigned>(n_seg)), kSegThreads, 0, cs>>>(
        seg_tab, pf, q_idx, steps, nq, topk, pf_scores);
    check_seg_pf("pf_seg_score");

    const unsigned collect_ctas_per_seg = static_cast<unsigned>(std::clamp<int>(128 / n_seg, 2, 16));
    disk_pf_seg_collect_kernel<<<dim3(collect_ctas_per_seg, static_cast<unsigned>(n_seg)), kSegThreads, 0, cs>>>(
        seg_tab, pf, pf_scores, nq);
    check_seg_pf("pf_seg_collect");
}

}  // namespace basalt::kernels
