// src/models/mistral5/kernels/kv_stream.cu - GPU CLOCK slot cache kernels for Mistral 5 host-resident SDSA KV.
#include "basalt/models/mistral5/kv_stream.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kResolveThreads = 1024;
constexpr int kCopyBlocks = 128;
constexpr int kCopyThreads = 64;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 kv_stream %s: %s", what, cudaGetErrorString(e));
}

// Block-wide exclusive prefix sum of one int per thread (kResolveThreads = 1024); `total` is the block sum.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = (int) (threadIdx.x & 31u);
    const int w = (int) (threadIdx.x >> 5);
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

// Run CLOCK eviction sweep on a single CTA of kResolveThreads threads to place `need` misses from m.miss_pos[0..need).
// Caller guarantees `need <= m.n_slots`, all same-call hits are already stamped with `epoch`, and all prior writes are
// visible via __ldcg. Returns the updated CLOCK hand and number of placed slots (`placed`).
__device__ void clock_evict_and_place(const SdsaKvStreamMap& m, int32_t epoch, int need, int* warp_sums, int& s_cut,
                                      int& hand, int& placed) {
    const int n = m.n_slots;
    int got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += kResolveThreads) {
        const int j = (int) (((int64_t) hand + (int64_t) threadIdx.x) % n);
        const bool mine = __ldcg(&m.slot_stamp[j]) == epoch;
        const bool cand = !mine && (m.slot_pos[j] < 0 || __ldcg(&m.slot_ref[j]) == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = kResolveThreads;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = (int) threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if ((int) threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((int64_t) hand + (int64_t) cut) % n);
        __syncthreads();
    }
    placed = got < need ? got : need;
    for (int k = (int) threadIdx.x; k < need; k += kResolveThreads) {
        const int32_t p = __ldcg(&m.miss_pos[k]);
        if (k >= placed) {
            m.page_table[p] = -1;
            continue;
        }
        const int32_t sl = m.miss_slot[k];
        const int32_t old = m.slot_pos[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_pos[sl] = p;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[p] = sl;
    }
}

__global__ void sdsa_kv_reset_kernel(SdsaKvStreamMap m) {
    bk::pdl_wait();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t st = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = i0; i < m.n_pos; i += st) m.page_table[i] = -1;
    for (int64_t i = i0; i < m.n_slots; i += st) {
        m.slot_pos[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kSdsaStreamCtlInts) m.ctl[i0] = 0;
}

__global__ void sdsa_kv_invalidate_from_kernel(SdsaKvStreamMap m, int64_t from_pos) {
    bk::pdl_wait();
    const int i0 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int st = (int) (gridDim.x * blockDim.x);
    for (int sl = i0; sl < m.n_slots; sl += st) {
        const int32_t p = m.slot_pos[sl];
        if (p >= from_pos) {
            if (p < (int32_t) m.n_pos) m.page_table[p] = -1;
            m.slot_pos[sl] = -1;
            m.slot_stamp[sl] = -1;
            m.slot_ref[sl] = 0;
        }
    }
}

__global__ void sdsa_kv_invalidate_pos_kernel(SdsaKvStreamMap m, const int32_t* __restrict__ pos, int rows) {
    bk::pdl_wait();
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= rows) return;
    const int32_t p = pos[r];
    if (p < 0 || p >= (int32_t) m.n_pos) return;
    const int32_t sl = atomicExch(&m.page_table[p], -1);
    if (sl >= 0 && sl < m.n_slots) {
        m.slot_pos[sl] = -1;
        m.slot_stamp[sl] = -1;
        m.slot_ref[sl] = 0;
    }
}

__global__ void sdsa_kv_warm_seed_kernel(SdsaKvStreamMap m, const uint8_t* __restrict__ host_kv, int64_t host_cs,
                                         int64_t start_pos, int count) {
    bk::pdl_wait();
    const int nvec = m.row_bytes >> 4;
    for (int k = (int) blockIdx.x; k < count; k += (int) gridDim.x) {
        const int64_t p = start_pos + k;
        const uint4* src = reinterpret_cast<const uint4*>(host_kv + p * host_cs);
        uint4* dst = reinterpret_cast<uint4*>(m.slots + (int64_t) k * m.row_bytes);
        for (int i = (int) threadIdx.x; i < nvec; i += (int) blockDim.x) dst[i] = src[i];
        if (threadIdx.x == 0) {
            m.slot_pos[k] = (int32_t) p;
            m.slot_stamp[k] = 1;
            m.slot_ref[k] = 1;
            m.page_table[p] = k;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        m.ctl[0] = 1;
        m.ctl[1] = count % m.n_slots;
        m.ctl[2] = 0;
        m.ctl[10] = 0;
        m.ctl[12] = 0;
    }
}

// Single-block (1024-thread) slot allocator for decode/MTP dual-write store (`rows <= 64`).
__global__ void __launch_bounds__(kResolveThreads) sdsa_kv_alloc_slots_kernel(
    SdsaKvStreamMap m, const int32_t* __restrict__ pos, int rows, int32_t* __restrict__ out_slots) {
    bk::pdl_wait();
    __shared__ int s_need, s_cut;
    __shared__ int warp_sums[32];
    const int tid = (int) threadIdx.x;
    const int32_t epoch = m.ctl[0] + 1;
    if (tid == 0) s_need = 0;
    __syncthreads();

    if (tid < rows) {
        const int32_t p = pos[tid];
        if (p >= 0 && p < (int32_t) m.n_pos) {
            const int32_t sl = atomicCAS(&m.page_table[p], -1, -2);
            if (sl >= 0) {
                atomicExch(&m.slot_stamp[sl], epoch);
                atomicExch(&m.slot_ref[sl], 1);
            } else if (sl == -1) {
                const int idx = atomicAdd(&s_need, 1);
                if (idx < m.n_slots) m.miss_pos[idx] = p;
                else atomicExch(&m.page_table[p], -1);
            }
        }
    }
    __threadfence();
    __syncthreads();

    const int raw_need = s_need;
    const int need = raw_need < m.n_slots ? raw_need : m.n_slots;
    int hand = m.ctl[1];
    int placed = 0;
    if (need > 0) clock_evict_and_place(m, epoch, need, warp_sums, s_cut, hand, placed);
    __syncthreads();

    if (tid < rows) {
        const int32_t p = pos[tid];
        out_slots[tid] = (p >= 0 && p < (int32_t) m.n_pos) ? m.page_table[p] : -1;
    }
    if (tid == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        if (placed < raw_need) m.ctl[3] = 1;
    }
}

// Grid (chunks, rows): block (c, r) checks chunk c of row r's keys (either sel[r][..] when pos[r] + 1 > top_k, or
// 0..pos[r] otherwise). The last block to arrive runs the CLOCK sweep and updates page_table / slot metadata.
__global__ void __launch_bounds__(kResolveThreads) sdsa_kv_resolve_kernel(
    SdsaKvStreamMap m, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel, int top_k) {
    bk::pdl_wait();
    __shared__ int s_lookups, s_cut, s_last;
    __shared__ int warp_sums[32];
    const int tid = (int) threadIdx.x;
    const int r = (int) blockIdx.y;
    const int chunk = (int) blockIdx.x;
    const int n_chunks = (int) gridDim.x;
    const int n_blocks = (int) (gridDim.x * gridDim.y);
    const int32_t epoch = m.ctl[0] + 1;
    if (tid == 0) s_lookups = 0;
    __syncthreads();

    const int32_t len = pos[r] + 1;
    const bool use_sel = len > top_k;
    const int32_t nk = use_sel ? top_k : len;
    const int32_t* qi = sel + (size_t) r * top_k;
    int lookups = 0;
    for (int i = chunk * kResolveThreads + tid; i < nk; i += n_chunks * kResolveThreads) {
        const int32_t p = use_sel ? qi[i] : i;
        if (p < 0 || p >= (int32_t) m.n_pos) continue;
        if (use_sel && i > 0 && qi[i - 1] == p) continue;
        ++lookups;
        const int32_t sl = atomicCAS(&m.page_table[p], -1, -2);
        if (sl >= 0) {
            atomicExch(&m.slot_stamp[sl], epoch);
            atomicExch(&m.slot_ref[sl], 1);
        } else if (sl == -1) {
            const int32_t idx = atomicAdd(&m.ctl[10], 1);
            if (idx < m.n_slots) m.miss_pos[idx] = p;
            else atomicExch(&m.page_table[p], -1);
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        if (s_lookups > 0) atomicAdd(reinterpret_cast<unsigned long long*>(m.ctl + 4) + 1, (unsigned long long) s_lookups);
        s_last = atomicAdd(&m.ctl[12], 1) == n_blocks - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const int raw_need = __ldcg(&m.ctl[10]);
    const int need = raw_need < m.n_slots ? raw_need : m.n_slots;
    int hand = m.ctl[1];
    int placed = 0;
    if (need > 0) clock_evict_and_place(m, epoch, need, warp_sums, s_cut, hand, placed);
    __syncthreads();

    if (tid == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < raw_need) m.ctl[3] = 1;
        auto* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[2] += 1ull;
        m.ctl[10] = 0;
        atomicExch(&m.ctl[12], 0);
    }
}

// Copies missed K/V rows (16 B uint4 bursts) from mapped host RAM into GPU slots, and remaps `sel` (or 0..pos[r]) to
// GPU slot indices in `sel_mapped` (safe when sel_mapped == sel).
__global__ void __launch_bounds__(kCopyThreads) sdsa_kv_copy_map_kernel(
    SdsaKvStreamMap m, const uint8_t* __restrict__ host_kv, int64_t host_cs, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ sel, int32_t* __restrict__ sel_mapped, int rows, int top_k) {
    bk::pdl_wait();
    const int need = m.ctl[2];
    const int nvec = m.row_bytes >> 4;
    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x) {
        const int64_t p = m.miss_pos[k];
        const int64_t sl = m.miss_slot[k];
        const uint4* src = reinterpret_cast<const uint4*>(host_kv + p * host_cs);
        uint4* dst = reinterpret_cast<uint4*>(m.slots + sl * (int64_t) m.row_bytes);
        for (int i = (int) threadIdx.x; i < nvec; i += (int) blockDim.x) dst[i] = src[i];
    }
    const int tid = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int stride = (int) gridDim.x * (int) blockDim.x;
    const int total = rows * top_k;
    for (int idx = tid; idx < total; idx += stride) {
        const int r = idx / top_k;
        const int k = idx - r * top_k;
        const int32_t len = pos[r] + 1;
        const int32_t nk = len > top_k ? top_k : len;
        if (k < nk) {
            const int32_t p = len > top_k ? sel[idx] : k;
            sel_mapped[idx] = (p >= 0 && p < (int32_t) m.n_pos) ? m.page_table[p] : 0;
        }
    }
}

}  // namespace

void sdsa_kv_stream_reset(const SdsaKvStreamMap& m, void* stream) {
    if (!m.ctl || m.n_slots < kSdsaStreamMinSlots) return;
    bk::launch_pdl(sdsa_kv_reset_kernel, dim3(128), dim3(256), 0, (cudaStream_t) stream, m);
    check("reset");
}

void sdsa_kv_stream_invalidate_from(const SdsaKvStreamMap& m, int64_t from_pos, void* stream) {
    if (!m.ctl || m.n_slots < kSdsaStreamMinSlots) return;
    if (from_pos <= 0) {
        sdsa_kv_stream_reset(m, stream);
        return;
    }
    const unsigned blocks = (unsigned) std::min<int>(128, (m.n_slots + 255) / 256);
    bk::launch_pdl(sdsa_kv_invalidate_from_kernel, dim3(blocks), dim3(256), 0, (cudaStream_t) stream, m, from_pos);
    check("invalidate_from");
}

void sdsa_kv_stream_invalidate_pos(const SdsaKvStreamMap& m, const int32_t* pos, int rows, void* stream) {
    if (!m.ctl || rows <= 0 || m.n_slots < kSdsaStreamMinSlots) return;
    const unsigned blocks = (unsigned) ((rows + 255) / 256);
    bk::launch_pdl(sdsa_kv_invalidate_pos_kernel, dim3(blocks), dim3(256), 0, (cudaStream_t) stream, m, pos, rows);
    check("invalidate_pos");
}

void sdsa_kv_stream_warm_seed(const SdsaKvStreamMap& m, const uint8_t* host_kv, int64_t host_cs, int64_t n_pos,
                              int64_t max_seed, void* stream) {
    if (!m.ctl || m.n_slots < kSdsaStreamMinSlots) return;
    sdsa_kv_stream_reset(m, stream);
    const int64_t avail = std::min<int64_t>(n_pos, m.n_pos);
    const int count = (int) std::min<int64_t>({avail, max_seed, (int64_t) m.n_slots});
    if (count <= 0 || !host_kv) return;
    if ((m.row_bytes & 15) != 0 || (host_cs & 15) != 0)
        basalt::throw_runtime("mistral5 kv_stream warm_seed: 16-byte row alignment required");
    const int64_t start_pos = avail - count;
    const unsigned blocks = (unsigned) std::min(kCopyBlocks, count);
    bk::launch_pdl(sdsa_kv_warm_seed_kernel, dim3(blocks), dim3(kCopyThreads), 0, (cudaStream_t) stream, m, host_kv,
                   host_cs, start_pos, count);
    check("warm_seed");
}

void sdsa_kv_stream_alloc_slots(const SdsaKvStreamMap& m, const int32_t* pos, int rows, int32_t* out_slots, void* stream) {
    if (!m.ctl || rows <= 0) return;
    if (m.n_slots < kSdsaStreamMinSlots || rows > kResolveThreads)
        basalt::throw_runtime("mistral5 kv_stream alloc_slots: invalid slots=%d rows=%d", m.n_slots, rows);
    bk::launch_pdl(sdsa_kv_alloc_slots_kernel, dim3(1), dim3(kResolveThreads), 0, (cudaStream_t) stream, m, pos, rows,
                   out_slots);
    check("alloc_slots");
}

void sdsa_kv_stream_resolve(const SdsaKvStreamMap& m, const uint8_t* host_kv, int64_t host_cs, const int32_t* pos,
                            const int32_t* sel, int32_t* sel_mapped, int rows, int top_k, void* stream) {
    if (!m.ctl || rows <= 0 || top_k <= 0) return;
    if (m.n_slots < kSdsaStreamMinSlots)
        basalt::throw_runtime("mistral5 kv_stream resolve: n_slots %d < %d", m.n_slots, kSdsaStreamMinSlots);
    if ((m.row_bytes & 15) != 0 || (host_cs & 15) != 0)
        basalt::throw_runtime("mistral5 kv_stream resolve: 16-byte row alignment required");
    const unsigned chunks = (unsigned) ((top_k + kResolveThreads - 1) / kResolveThreads);
    bk::launch_pdl(sdsa_kv_resolve_kernel, dim3(chunks, (unsigned) rows), dim3(kResolveThreads), 0,
                   (cudaStream_t) stream, m, pos, sel, top_k);
    check("resolve");
    bk::launch_pdl(sdsa_kv_copy_map_kernel, dim3(kCopyBlocks), dim3(kCopyThreads), 0, (cudaStream_t) stream, m, host_kv,
                   host_cs, pos, sel, sel_mapped, rows, top_k);
    check("copy_map");
}

}  // namespace basalt::models::mistral5
