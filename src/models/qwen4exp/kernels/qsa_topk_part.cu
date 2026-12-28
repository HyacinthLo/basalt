// src/models/qwen4exp/kernels/qsa_topk_part.cu - see include/basalt/models/qwen4exp/kernels/qsa_select.hpp
// (qsa_block_topk_part).
//
// Single-CTA register-cached exact top-k block selector for the prompt path (adapted from NInfer's 1-pass exponent
// histogram, Apache-2.0, see THIRD_PARTY_LICENSES, and register-cached warp-ballot emission). Each CTA handles one
// query, caching up to T * 32 block score order-bits in 32-bit registers (16,384 blocks / 64K context at 512 threads;
// 32,768 blocks / 128K context at 1024 threads) and streaming cleanly past that with zero global scratch, zero
// candidate buffers, and no merge launch. Ties break to the lower block index and the tail block n_bid (scored +1e9)
// is always kept, so the emitted cells match qsa_block_topk_ref bit for bit in ascending order.
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include "qsa_stream.cuh"

namespace basalt::kernels {
namespace {

constexpr int RB = 4;             // cells per block
constexpr int kHistBins = 2048;   // adaptive 8-octave histogram (256 bins per octave)
constexpr int kHistShift = 15;
constexpr uint32_t kHistSpan = (uint32_t) (kHistBins - 1) << kHistShift;
constexpr int kBoundaryLimit = 256;
constexpr int kRegItems = 32;     // 32-bit score order keys cached per thread

__device__ __forceinline__ uint32_t order_bits(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

struct Query {
    int n_kv, n_bid, width, K, tail_cells, last_cells;
};

__device__ __forceinline__ Query query_of(const int32_t* steps, int64_t qi) {
    const int32_t* st = steps + qi * kStepCount;
    Query q;
    q.n_kv = st[kStepNKv];
    q.n_bid = st[kStepNBid];
    q.width = st[kStepWidth];
    q.tail_cells = q.n_kv - q.n_bid * RB;
    // width - tail cells from the complete blocks: 512 whole ones and the rest from the next
    const int from_complete = q.width - q.tail_cells;
    q.K = (from_complete + RB - 1) / RB;
    q.last_cells = from_complete - (q.K - 1) * RB;
    return q;
}

template <int T>
__device__ __forceinline__ int block_excl_scan(int v, int* warp_sums, int& total) {
    constexpr int W = T / 32;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[wid] = x;
    __syncthreads();
    if (wid == 0) {
        const int w = lane < W ? warp_sums[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < W; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < W) warp_sums[lane] = z - w;
        if (lane == W - 1) warp_sums[W] = z;
    }
    __syncthreads();
    const int r = warp_sums[wid] + x - v;
    total = warp_sums[W];
    __syncthreads();
    return r;
}

template <int T>
__device__ __forceinline__ uint32_t block_max(uint32_t v, uint32_t* warp_vals) {
    constexpr int W = T / 32;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = __reduce_max_sync(0xffffffffu, v);
    if (lane == 0) warp_vals[wid] = v;
    __syncthreads();
    if (wid == 0) {
        const uint32_t m = __reduce_max_sync(0xffffffffu, lane < W ? warp_vals[lane] : 0u);
        if (lane == 0) warp_vals[0] = m;
    }
    __syncthreads();
    const uint32_t res = warp_vals[0];
    __syncthreads();
    return res;
}

template <int T>
struct SingleStorage {
    union {
        int hist[kHistBins];
        int hist4[4][256];
        unsigned eq_mask[T];
        struct {
            uint32_t ord[kBoundaryLimit];
            int id[kBoundaryLimit];
        } bnd;
    } u;
    unsigned mask[T];
    union {
        int sums[T / 32 + 1];
        uint32_t maxv[T / 32];
    } warp;
    uint32_t threshold;
    int cutoff, boundary, keep, found, last_b;
};

// Emit the cells selected by `m` (32 blocks starting at `start + t * 32`) in ascending block order.
// Returns the updated running block count for multi-chunk streaming.
template <int T>
__device__ __forceinline__ int emit_mask_chunk(unsigned m, int start, int base_run, int last_b, int last_cells,
                                               int* warp_sums, int32_t* out) {
    const int t = threadIdx.x;
    int chunk_total = 0;
    int run = base_run + block_excl_scan<T>(__popc(m), warp_sums, chunk_total);
    while (m) {
        const int bit = __ffs(m) - 1;
        m &= m - 1;
        const int b = start + t * 32 + bit;
        const int at = run * RB - (b > last_b ? (RB - last_cells) : 0);
        const int nc = (b == last_b) ? last_cells : RB;
#pragma unroll
        for (int k = 0; k < RB; ++k) {
            if (k < nc) out[at + k] = b * RB + k;
        }
        ++run;
    }
    return base_run + chunk_total;
}

template <int T, int R, int MinBlocks>
__global__ void __launch_bounds__(T, MinBlocks)
select_single_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                     int64_t cap, int32_t* __restrict__ ids) {
    static_assert(kHistBins % T == 0 && T <= 1024 && (T % 32) == 0);
    constexpr int CACHE = T * R;
    constexpr int WARPS = T / 32;
    constexpr int BPT = kHistBins / T;
    __shared__ SingleStorage<T> s;
    const int64_t qi = blockIdx.x;
    const Query q = query_of(steps, qi);
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, wid = t >> 5;
    if (q.n_kv <= q.width) {
        for (int j = t; j < q.n_kv; j += T) out[j] = j;
        return;
    }
    const int n = q.n_bid;
    const float* sc = scores + qi * max_blocks;

    // Pass 1: load up to CACHE block order-bits into registers and find the row maximum.
    uint32_t ord[R];
    uint32_t local_max = 0u;
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int b = j * T + t;
        if (b < n) {
            const uint32_t o = order_bits(__ldg(sc + b));
            ord[j] = o;
            if (o > local_max) local_max = o;
        } else {
            ord[j] = 0u;
        }
    }
    for (int b = CACHE + t; b < n; b += T) {
        const uint32_t o = order_bits(__ldg(sc + b));
        if (o > local_max) local_max = o;
    }
    const uint32_t max_ord = block_max<T>(local_max, s.warp.maxv);
    const uint32_t base = max_ord > kHistSpan ? max_ord - kHistSpan : 0u;
    auto bin_for = [&](uint32_t o) -> uint32_t { return o <= base ? 0u : ((o - base) >> kHistShift); };

    // Pass 2: 2048-bin adaptive exponent histogram over the top 8 octaves (skipping bin 0 to avoid zero-mass contention).
#pragma unroll
    for (int i = 0; i < BPT; ++i) s.u.hist[i * T + t] = 0;
    if (t == 0) {
        s.cutoff = 0;
        s.boundary = 0;
        s.keep = 0;
        s.found = 0;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < R; ++j) {
        if (j * T + t < n) {
            const uint32_t bin = bin_for(ord[j]);
            if (bin > 0u) atomicAdd(&s.u.hist[bin], 1);
        }
    }
    for (int b = CACHE + t; b < n; b += T) {
        const uint32_t bin = bin_for(order_bits(__ldg(sc + b)));
        if (bin > 0u) atomicAdd(&s.u.hist[bin], 1);
    }
    __syncthreads();

    const int first_bin = kHistBins - 1 - t * BPT;
    int loc = 0;
#pragma unroll
    for (int i = 0; i < BPT; ++i) loc += s.u.hist[first_bin - i];
    int total_gt0 = 0;
    int pre = block_excl_scan<T>(loc, s.warp.sums, total_gt0);
    if (pre < q.K && pre + loc >= q.K) {
#pragma unroll
        for (int i = 0; i < BPT; ++i) {
            const int bin = first_bin - i;
            const int c = s.u.hist[bin];
            if (pre + c >= q.K) {
                s.cutoff = bin;
                s.boundary = c;
                s.keep = q.K - pre;
                break;
            }
            pre += c;
        }
    }
    __syncthreads();

    const uint32_t cutoff = (uint32_t) s.cutoff;
    const int boundary = s.boundary, keep = s.keep;
    __syncthreads();

    if (cutoff > 0u && boundary <= kBoundaryLimit) {
        if (n <= CACHE) {
            // Fast path (in-register, single pass): build selection bitmap for bins > cutoff while gathering boundary.
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const int b = j * T + t;
                const bool valid = b < n;
                const uint32_t bin = valid ? bin_for(ord[j]) : 0u;
                const unsigned hi = __ballot_sync(0xffffffffu, valid && bin > cutoff);
                if (lane == 0) s.mask[j * WARPS + wid] = hi;
                if (valid && bin == cutoff) {
                    const int slot = atomicAdd(&s.found, 1);
                    s.u.bnd.ord[slot] = ord[j];
                    s.u.bnd.id[slot] = b;
                }
            }
            __syncthreads();
            if (t < boundary) {
                const uint32_t v = s.u.bnd.ord[t];
                const int id = s.u.bnd.id[t];
                int rank = 0;
                for (int i = 0; i < boundary; ++i) {
                    const uint32_t ov = s.u.bnd.ord[i];
                    rank += (ov > v) || (ov == v && s.u.bnd.id[i] < id);
                }
                if (rank < keep) atomicOr(&s.mask[id >> 5], 1u << (id & 31));
                if (rank + 1 == keep) s.last_b = id;
            }
            __syncthreads();
            emit_mask_chunk<T>(s.mask[t], 0, 0, s.last_b, q.last_cells, s.warp.sums, out);
        } else {
            // Fast path (streaming past CACHE): gather boundary, find exact (threshold, last_b), then chunked emit.
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const int b = j * T + t;
                if (b < n && bin_for(ord[j]) == cutoff) {
                    const int slot = atomicAdd(&s.found, 1);
                    s.u.bnd.ord[slot] = ord[j];
                    s.u.bnd.id[slot] = b;
                }
            }
            for (int b = CACHE + t; b < n; b += T) {
                const uint32_t o = order_bits(__ldg(sc + b));
                if (bin_for(o) == cutoff) {
                    const int slot = atomicAdd(&s.found, 1);
                    s.u.bnd.ord[slot] = o;
                    s.u.bnd.id[slot] = b;
                }
            }
            __syncthreads();
            if (t < boundary) {
                const uint32_t v = s.u.bnd.ord[t];
                const int id = s.u.bnd.id[t];
                int rank = 0;
                for (int i = 0; i < boundary; ++i) {
                    const uint32_t ov = s.u.bnd.ord[i];
                    rank += (ov > v) || (ov == v && s.u.bnd.id[i] < id);
                }
                if (rank + 1 == keep) {
                    s.threshold = v;
                    s.last_b = id;
                }
            }
            __syncthreads();
            const uint32_t thr = s.threshold;
            const int last_b = s.last_b;
            int base_run = 0;
            for (int start = 0; start < n; start += CACHE) {
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    const int b = start + j * T + t;
                    const bool valid = b < n;
                    const uint32_t o = valid ? (start == 0 ? ord[j] : order_bits(__ldg(sc + b))) : 0u;
                    const unsigned sel = __ballot_sync(0xffffffffu, valid && (o > thr || (o == thr && b <= last_b)));
                    if (lane == 0) s.mask[j * WARPS + wid] = sel;
                }
                __syncthreads();
                base_run = emit_mask_chunk<T>(s.mask[t], start, base_run, last_b, q.last_cells, s.warp.sums, out);
                if (start + CACHE < n) __syncthreads();
            }
        }
    } else {
        // Exact fallback: 4-pass 8-bit radix over uint32_t order_bits (cached in ord[] for [0, CACHE), streamed past it).
        uint32_t prefix = 0u;
        int remaining = q.K;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int sh = 24 - pass * 8;
            const uint32_t pmask = pass ? (0xffffffffu << (32 - 8 * pass)) : 0u;
            for (int i = t; i < 4 * 256; i += T) s.u.hist4[i >> 8][i & 255] = 0;
            __syncthreads();
            const int copy = wid & 3;
#pragma unroll
            for (int j = 0; j < R; ++j) {
                if (j * T + t < n && (ord[j] & pmask) == prefix)
                    atomicAdd(&s.u.hist4[copy][(ord[j] >> sh) & 255u], 1);
            }
            for (int b = CACHE + t; b < n; b += T) {
                const uint32_t o = order_bits(__ldg(sc + b));
                if ((o & pmask) == prefix) atomicAdd(&s.u.hist4[copy][(o >> sh) & 255u], 1);
            }
            __syncthreads();
            int c = 0;
            if (t < 256) {
                const int d = 255 - t;
#pragma unroll
                for (int k = 0; k < 4; ++k) c += s.u.hist4[k][d];
            }
            int dummy = 0;
            const int prior = block_excl_scan<T>(c, s.warp.sums, dummy);
            if (t < 256 && prior < remaining && prior + c >= remaining) {
                s.cutoff = 255 - t;
                s.keep = remaining - prior;
            }
            __syncthreads();
            prefix |= (uint32_t) s.cutoff << sh;
            remaining = s.keep;
            __syncthreads();
        }
        const uint32_t thr = prefix;
        const int budget = remaining;
        if (t == 0) s.last_b = 0x7fffffff;
        __syncthreads();
        int skip = 0, base_run = 0;
        for (int start = 0; start < n; start += CACHE) {
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const int b = start + j * T + t;
                const bool valid = b < n;
                const uint32_t o = valid ? (start == 0 ? ord[j] : order_bits(__ldg(sc + b))) : 0u;
                const unsigned gt_w = __ballot_sync(0xffffffffu, valid && o > thr);
                const unsigned eq_w = __ballot_sync(0xffffffffu, valid && o == thr);
                if (lane == 0) {
                    s.mask[j * WARPS + wid] = gt_w;
                    s.u.eq_mask[j * WARPS + wid] = eq_w;
                }
            }
            __syncthreads();
            unsigned ties = s.u.eq_mask[t];
            const int nt = __popc(ties);
            int chunk_ties = 0;
            const int ties_before = skip + block_excl_scan<T>(nt, s.warp.sums, chunk_ties);
            skip += chunk_ties;
            unsigned m = s.mask[t];
            const int take = min(nt, max(0, budget - ties_before));
            for (int i = 0; i < take; ++i) {
                const unsigned lsb = ties & -ties;
                m |= lsb;
                if (i + 1 == take && ties_before + take == budget) s.last_b = start + t * 32 + __ffs(lsb) - 1;
                ties ^= lsb;
            }
            __syncthreads();
            const int last_b = s.last_b;
            base_run = emit_mask_chunk<T>(m, start, base_run, last_b, q.last_cells, s.warp.sums, out);
            if (start + CACHE < n) __syncthreads();
        }
    }

    const int head = q.width - q.tail_cells;
    if (t < q.tail_cells) out[head + t] = q.n_bid * RB + t;
}

}  // namespace

bool qsa_prompt_stream(const float* pooled, int64_t stride, const float* query, const int32_t* steps, const int32_t* host,
                       int64_t rows, int64_t pitch, int64_t cap, const QsaShapes& s, float* scores, int32_t* ids,
                       void* scratch, uint64_t bytes, void* stream) {
    namespace qs = qsa_stream;
    static_assert(kStepCount == 4 && kStepNKv == 1 && kStepNBid == 2 && kStepWidth == 3);
    if (!scratch || bytes < sizeof(qs::Buffer) || !host || !pooled || !query || !steps || !scores || !ids ||
        (uintptr_t) scratch % alignof(qs::Buffer) || (uintptr_t) pooled % 16 || (uintptr_t) query % 8 ||
        stride != qs::LD || cap != qs::W || s.idx_n_head != 4 || s.idx_dim != 128 || s.idx_block != 4 || s.idx_top_k != 2048 ||
        rows < 128 || rows > qs::MaxQ || pitch > qs::MaxB + 2 || pitch <= 16384) return false;
    for (int i = 0; i < rows; ++i) {
        const auto* row = host + i * kStepCount;
        const int n = row[kStepNKv];
        if (n <= qs::W || n > 4 * qs::MaxB || n != host[kStepNKv] + i || row[kStepPos] != n - 1 ||
            row[kStepNBid] != n / 4 || n / 4 >= pitch || row[kStepWidth] != qs::W) return false;
    }
    auto& buf = *static_cast<qs::Buffer*>(scratch);
    const int n = (int) rows, tiles = (n + 31) / 32;
    const auto st = (cudaStream_t) stream;
    qs::Data d{pooled, query, steps, scores, buf.pilot, buf.pairs, buf.states, n, (int) pitch};
    qs::score<qs::Pilot><<<dim3(8, tiles), 256, 0, st>>>(d);
    qs::gate_rows<<<n, 256, 0, st>>>(d);
    qs::score<qs::Stream><<<dim3(qs::Stripes, tiles), 256, 0, st>>>(d);
    qs::merge_rows<<<n, 512, 0, st>>>(d, ids);
    qs::score<qs::Replay><<<dim3(qs::Stripes, tiles), 256, 0, st>>>(d);
    qs::recovery<1024, 32><<<n, 1024, 0, st>>>(scores, steps, (int) pitch, ids, nullptr, buf.states);
    if (const auto e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_prompt_stream: %s", cudaGetErrorString(e));
        core::end_engine(1);
    }
    return true;
}

uint64_t qsa_block_topk_part_scratch_bytes(int64_t /*nq*/, int64_t /*max_blocks*/) { return 0; }

bool qsa_block_topk_part(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* /*scratch*/, uint64_t /*scratch_bytes*/, void* stream,
                         int64_t active_blocks) {
    if (nq <= 0) return true;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    if (s.idx_block != RB || s.idx_top_k != 2048 || cap < qsa_selection_width(kTopkMaxCells, s) || reach > 0x7fffffff ||
        nq > 0x7fffffff)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (reach <= 512 * kRegItems)
        select_single_kernel<512, kRegItems, 2><<<(unsigned) nq, 512, 0, st>>>(scores, steps, max_blocks, cap, ids);
    else
        select_single_kernel<1024, kRegItems, 1><<<(unsigned) nq, 1024, 0, st>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_block_topk_part: %s", cudaGetErrorString(e));
        core::end_engine(1);
    }
    return true;
}

}  // namespace basalt::kernels
