// src/models/mistral5/kernels/kv_stream.cu - shared GPU CLOCK slot cache kernels for Mistral 5 host-resident SDSA KV.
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

// Run CLOCK eviction sweep on a single CTA of kResolveThreads threads to place `need` misses from
// (m.miss_owner[0..need), m.miss_pos[0..need)). Uses 1-based page_table entries (0 = uncached, -1 = claiming, sl + 1 = sl).
// Caller guarantees `need <= m.n_slots`, all same-epoch hits are already stamped with `epoch`, and prior writes are
// visible via __ldcg. Returns the updated CLOCK hand and number of placed slots (`placed`).
__device__ void clock_evict_and_place(const SdsaKvStreamMap& m, int32_t epoch, int need, int* warp_sums, int& s_cut,
                                      int& hand, int& placed) {
    const int n = m.n_slots;
    int got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += kResolveThreads) {
        const int j = (int) (((int64_t) hand + (int64_t) threadIdx.x) % n);
        const bool mine = __ldcg(&m.slot_stamp[j]) == epoch;
        const bool cand = !mine && (m.slot_owner[j] < 0 || __ldcg(&m.slot_ref[j]) == 0);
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
        const int32_t mo = __ldcg(&m.miss_owner[k]);
        const int32_t mp = __ldcg(&m.miss_pos[k]);
        int32_t* dst_pt = (mo >= 0 && mo < m.n_owners) ? m.owner_pt[mo] : nullptr;
        if (k >= placed) {
            if (dst_pt && mp >= 0 && mp < (int32_t) m.n_pos) dst_pt[(int64_t) mp * m.pt_stride] = 0;
            continue;
        }
        const int32_t sl = m.miss_slot[k];
        const int32_t old_o = m.slot_owner[sl];
        const int32_t old_p = m.slot_pos[sl];
        if (old_o >= 0 && old_o < m.n_owners && old_p >= 0 && old_p < (int32_t) m.n_pos) {
            int32_t* old_pt = m.owner_pt[old_o];
            if (old_pt) old_pt[(int64_t) old_p * m.pt_stride] = 0;
        }
        m.slot_owner[sl] = mo;
        m.slot_pos[sl] = mp;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        if (dst_pt && mp >= 0 && mp < (int32_t) m.n_pos) dst_pt[(int64_t) mp * m.pt_stride] = sl + 1;
    }
}

__global__ void sdsa_kv_init_pool_kernel(SdsaKvStreamMap m) {
    bk::pdl_wait();
    const int i0 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int st = (int) (gridDim.x * blockDim.x);
    for (int i = i0; i < m.n_owners; i += st) {
        m.owner_pt[i] = nullptr;
        m.owner_kv[i] = nullptr;
    }
    for (int i = i0; i < m.n_slots; i += st) {
        m.slot_owner[i] = -1;
        m.slot_pos[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kSdsaStreamCtlInts) m.ctl[i0] = 0;
}

__global__ void sdsa_kv_bind_owner_kernel(SdsaKvStreamMap m, int32_t owner, int32_t* pt, const uint8_t* host_kv) {
    bk::pdl_wait();
    if (blockIdx.x == 0 && threadIdx.x == 0 && owner >= 0 && owner < m.n_owners) {
        m.owner_pt[owner] = pt;
        m.owner_kv[owner] = host_kv;
    }
}

__global__ void sdsa_kv_evict_owner_kernel(SdsaKvStreamMap m, int32_t owner) {
    bk::pdl_wait();
    const int i0 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int st = (int) (gridDim.x * blockDim.x);
    int32_t* pt = (owner >= 0 && owner < m.n_owners) ? m.owner_pt[owner] : nullptr;
    for (int sl = i0; sl < m.n_slots; sl += st) {
        if (m.slot_owner[sl] == owner) {
            const int32_t p = m.slot_pos[sl];
            if (pt && p >= 0 && p < (int32_t) m.n_pos) pt[(int64_t) p * m.pt_stride] = 0;
            m.slot_owner[sl] = -1;
            m.slot_pos[sl] = -1;
            m.slot_stamp[sl] = -1;
            m.slot_ref[sl] = 0;
        }
    }
}

__global__ void sdsa_kv_invalidate_from_kernel(SdsaKvStreamMap m, int32_t owner, int64_t from_pos) {
    bk::pdl_wait();
    const int i0 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int st = (int) (gridDim.x * blockDim.x);
    int32_t* pt = (owner >= 0 && owner < m.n_owners) ? m.owner_pt[owner] : nullptr;
    for (int sl = i0; sl < m.n_slots; sl += st) {
        if (m.slot_owner[sl] == owner) {
            const int32_t p = m.slot_pos[sl];
            if (p >= from_pos) {
                if (pt && p < (int32_t) m.n_pos) pt[(int64_t) p * m.pt_stride] = 0;
                m.slot_owner[sl] = -1;
                m.slot_pos[sl] = -1;
                m.slot_stamp[sl] = -1;
                m.slot_ref[sl] = 0;
            }
        }
    }
}

__global__ void sdsa_kv_invalidate_pos_kernel(SdsaKvStreamMap m, int32_t owner, const int32_t* __restrict__ pos,
                                              int rows) {
    bk::pdl_wait();
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= rows || owner < 0 || owner >= m.n_owners) return;
    int32_t* pt = m.owner_pt[owner];
    if (!pt) return;
    const int32_t p = pos[r];
    if (p < 0 || p >= (int32_t) m.n_pos) return;
    const int32_t cur = atomicExch(&pt[(int64_t) p * m.pt_stride], 0);
    if (cur > 0) {
        const int32_t sl = cur - 1;
        if (sl < m.n_slots && m.slot_owner[sl] == owner && m.slot_pos[sl] == p) {
            m.slot_owner[sl] = -1;
            m.slot_pos[sl] = -1;
            m.slot_stamp[sl] = -1;
            m.slot_ref[sl] = 0;
        }
    }
}

// Single-CTA CLOCK allocator for warm-seeding `[start_pos, start_pos + count)` of `owner` into the shared pool.
__global__ void __launch_bounds__(kResolveThreads) sdsa_kv_warm_seed_alloc_kernel(
    SdsaKvStreamMap m, int32_t owner, int64_t start_pos, int count) {
    bk::pdl_wait();
    __shared__ int s_need, s_cut;
    __shared__ int warp_sums[32];
    const int tid = (int) threadIdx.x;
    const int32_t epoch = m.ctl[0] + 1;
    if (tid == 0) s_need = 0;
    __syncthreads();

    int32_t* pt = (owner >= 0 && owner < m.n_owners) ? m.owner_pt[owner] : nullptr;
    if (pt) {
        for (int k = tid; k < count; k += kResolveThreads) {
            const int32_t p = (int32_t) (start_pos + k);
            if (p < 0 || p >= (int32_t) m.n_pos) continue;
            const int32_t cur = atomicCAS(&pt[(int64_t) p * m.pt_stride], 0, -1);
            if (cur > 0) {
                const int32_t sl = cur - 1;
                atomicExch(&m.slot_stamp[sl], epoch);
                atomicExch(&m.slot_ref[sl], 1);
            } else if (cur == 0) {
                const int idx = atomicAdd(&s_need, 1);
                if (idx < m.n_slots) {
                    m.miss_owner[idx] = owner;
                    m.miss_pos[idx] = p;
                } else {
                    atomicExch(&pt[(int64_t) p * m.pt_stride], 0);
                }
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

    if (tid == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < raw_need) m.ctl[3] = 1;
    }
}

__global__ void __launch_bounds__(kCopyThreads) sdsa_kv_warm_seed_copy_kernel(SdsaKvStreamMap m) {
    bk::pdl_wait();
    const int need = m.ctl[2];
    const int nvec = m.row_bytes >> 4;
    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x) {
        const int32_t mo = m.miss_owner[k];
        const int64_t mp = m.miss_pos[k];
        const int64_t sl = m.miss_slot[k];
        const uint8_t* hkv = (mo >= 0 && mo < m.n_owners) ? m.owner_kv[mo] : nullptr;
        if (!hkv) continue;
        const uint4* src = reinterpret_cast<const uint4*>(hkv + mp * m.host_cs);
        uint4* dst = reinterpret_cast<uint4*>(m.slots + sl * (int64_t) m.row_bytes);
        for (int i = (int) threadIdx.x; i < nvec; i += (int) blockDim.x) dst[i] = src[i];
    }
}

// Single-block (1024-thread) slot allocator for decode/MTP dual-write store (`rows <= kResolveThreads`).
__global__ void __launch_bounds__(kResolveThreads) sdsa_kv_alloc_slots_kernel(
    SdsaKvStreamMap m, int32_t solo_owner, const int32_t* __restrict__ pos, const int32_t* __restrict__ row_owner,
    int rows, int32_t* __restrict__ out_slots) {
    bk::pdl_wait();
    __shared__ int s_need, s_cut;
    __shared__ int warp_sums[32];
    const int tid = (int) threadIdx.x;
    const int32_t epoch = m.ctl[0] + 1;
    if (tid == 0) s_need = 0;
    __syncthreads();

    if (tid < rows) {
        const int32_t owner = row_owner ? row_owner[tid] : solo_owner;
        const int32_t p = pos[tid];
        int32_t* pt = (owner >= 0 && owner < m.n_owners) ? m.owner_pt[owner] : nullptr;
        if (pt && p >= 0 && p < (int32_t) m.n_pos) {
            const int32_t cur = atomicCAS(&pt[(int64_t) p * m.pt_stride], 0, -1);
            if (cur > 0) {
                const int32_t sl = cur - 1;
                atomicExch(&m.slot_stamp[sl], epoch);
                atomicExch(&m.slot_ref[sl], 1);
            } else if (cur == 0) {
                const int idx = atomicAdd(&s_need, 1);
                if (idx < m.n_slots) {
                    m.miss_owner[idx] = owner;
                    m.miss_pos[idx] = p;
                } else {
                    atomicExch(&pt[(int64_t) p * m.pt_stride], 0);
                }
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
        const int32_t owner = row_owner ? row_owner[tid] : solo_owner;
        const int32_t p = pos[tid];
        int32_t* pt = (owner >= 0 && owner < m.n_owners) ? m.owner_pt[owner] : nullptr;
        const int32_t entry = (pt && p >= 0 && p < (int32_t) m.n_pos) ? pt[(int64_t) p * m.pt_stride] : 0;
        out_slots[tid] = entry > 0 ? (entry - 1) : -1;
    }
    if (tid == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        if (placed < raw_need) m.ctl[3] = 1;
    }
}

// Grid (chunks, rows): block (c, r) checks chunk c of row r's keys for owner (row_owner ? row_owner[r] : solo_owner).
// The last block to arrive runs one CLOCK sweep for all rows and owners in this epoch.
__global__ void __launch_bounds__(kResolveThreads) sdsa_kv_resolve_kernel(
    SdsaKvStreamMap m, int32_t solo_owner, const int32_t* __restrict__ pos, const int32_t* __restrict__ row_owner,
    const int32_t* __restrict__ sel, int top_k) {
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

    const int32_t owner = row_owner ? row_owner[r] : solo_owner;
    int32_t* pt = (owner >= 0 && owner < m.n_owners) ? m.owner_pt[owner] : nullptr;
    const int32_t len = pos[r] + 1;
    const bool use_sel = len > top_k;
    const int32_t nk = use_sel ? top_k : len;
    const int32_t* qi = sel + (size_t) r * top_k;
    int lookups = 0;
    if (pt) {
        for (int i = chunk * kResolveThreads + tid; i < nk; i += n_chunks * kResolveThreads) {
            const int32_t p = use_sel ? qi[i] : i;
            if (p < 0 || p >= (int32_t) m.n_pos) continue;
            if (use_sel && i > 0 && qi[i - 1] == p) continue;
            ++lookups;
            const int32_t cur = atomicCAS(&pt[(int64_t) p * m.pt_stride], 0, -1);
            if (cur > 0) {
                const int32_t sl = cur - 1;
                atomicExch(&m.slot_stamp[sl], epoch);
                atomicExch(&m.slot_ref[sl], 1);
            } else if (cur == 0) {
                const int32_t idx = atomicAdd(&m.ctl[10], 1);
                if (idx < m.n_slots) {
                    m.miss_owner[idx] = owner;
                    m.miss_pos[idx] = p;
                } else {
                    atomicExch(&pt[(int64_t) p * m.pt_stride], 0);
                }
            }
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

// Copies missed K/V rows (16 B uint4 bursts) from each miss's owner host RAM into shared GPU slots, and remaps `sel`
// (or 0..pos[r]) to GPU slot indices in `sel_mapped` (safe when sel_mapped == sel).
__global__ void __launch_bounds__(kCopyThreads) sdsa_kv_copy_map_kernel(
    SdsaKvStreamMap m, int32_t solo_owner, const int32_t* __restrict__ pos, const int32_t* __restrict__ row_owner,
    const int32_t* __restrict__ sel, int32_t* __restrict__ sel_mapped, int rows, int top_k) {
    bk::pdl_wait();
    const int need = m.ctl[2];
    const int nvec = m.row_bytes >> 4;
    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x) {
        const int32_t mo = m.miss_owner[k];
        const int64_t mp = m.miss_pos[k];
        const int64_t sl = m.miss_slot[k];
        const uint8_t* hkv = (mo >= 0 && mo < m.n_owners) ? m.owner_kv[mo] : nullptr;
        if (!hkv) continue;
        const uint4* src = reinterpret_cast<const uint4*>(hkv + mp * m.host_cs);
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
            const int32_t owner = row_owner ? row_owner[r] : solo_owner;
            const int32_t p = len > top_k ? sel[idx] : k;
            const int32_t* pt = (owner >= 0 && owner < m.n_owners) ? m.owner_pt[owner] : nullptr;
            const int32_t entry = (pt && p >= 0 && p < (int32_t) m.n_pos) ? pt[(int64_t) p * m.pt_stride] : 0;
            sel_mapped[idx] = entry > 0 ? (entry - 1) : 0;
        }
    }
}

}  // namespace

void sdsa_kv_stream_init_pool(const SdsaKvStreamMap& m, void* stream) {
    if (!m.ctl || m.n_slots < kSdsaStreamMinSlots || m.n_owners < 1) return;
    const unsigned blocks = (unsigned) std::min<int>(128, (std::max(m.n_slots, m.n_owners) + 255) / 256);
    bk::launch_pdl(sdsa_kv_init_pool_kernel, dim3(blocks), dim3(256), 0, (cudaStream_t) stream, m);
    check("init_pool");
}

void sdsa_kv_stream_bind_owner(const SdsaKvStreamMap& m, int32_t owner, int32_t* pt, const uint8_t* host_kv,
                               void* stream) {
    if (!m.ctl || owner < 0 || owner >= m.n_owners) return;
    bk::launch_pdl(sdsa_kv_bind_owner_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream, m, owner, pt, host_kv);
    check("bind_owner");
}

void sdsa_kv_stream_evict_owner(const SdsaKvStreamMap& m, int32_t owner, void* stream) {
    if (!m.ctl || m.n_slots < kSdsaStreamMinSlots || owner < 0 || owner >= m.n_owners) return;
    const unsigned blocks = (unsigned) std::min<int>(128, (m.n_slots + 255) / 256);
    bk::launch_pdl(sdsa_kv_evict_owner_kernel, dim3(blocks), dim3(256), 0, (cudaStream_t) stream, m, owner);
    check("evict_owner");
}

void sdsa_kv_stream_invalidate_from(const SdsaKvStreamMap& m, int32_t owner, int64_t from_pos, void* stream) {
    if (!m.ctl || m.n_slots < kSdsaStreamMinSlots || owner < 0 || owner >= m.n_owners) return;
    if (from_pos <= 0) {
        sdsa_kv_stream_evict_owner(m, owner, stream);
        return;
    }
    const unsigned blocks = (unsigned) std::min<int>(128, (m.n_slots + 255) / 256);
    bk::launch_pdl(sdsa_kv_invalidate_from_kernel, dim3(blocks), dim3(256), 0, (cudaStream_t) stream, m, owner,
                   from_pos);
    check("invalidate_from");
}

void sdsa_kv_stream_invalidate_pos(const SdsaKvStreamMap& m, int32_t owner, const int32_t* pos, int rows,
                                   void* stream) {
    if (!m.ctl || rows <= 0 || m.n_slots < kSdsaStreamMinSlots || owner < 0 || owner >= m.n_owners) return;
    const unsigned blocks = (unsigned) ((rows + 255) / 256);
    bk::launch_pdl(sdsa_kv_invalidate_pos_kernel, dim3(blocks), dim3(256), 0, (cudaStream_t) stream, m, owner, pos,
                   rows);
    check("invalidate_pos");
}

void sdsa_kv_stream_warm_seed(const SdsaKvStreamMap& m, int32_t owner, int64_t n_pos, int64_t max_seed, void* stream) {
    if (!m.ctl || m.n_slots < kSdsaStreamMinSlots || owner < 0 || owner >= m.n_owners) return;
    sdsa_kv_stream_evict_owner(m, owner, stream);
    const int64_t avail = std::min<int64_t>(n_pos, m.n_pos);
    const int64_t share_cap = std::max<int64_t>(1, (int64_t) m.n_slots / std::max(1, m.n_owners));
    const int count = (int) std::min<int64_t>({avail, max_seed, share_cap});
    if (count <= 0) return;
    if ((m.row_bytes & 15) != 0 || (m.host_cs & 15) != 0)
        basalt::throw_runtime("mistral5 kv_stream warm_seed: 16-byte row alignment required");
    const int64_t start_pos = avail - count;
    bk::launch_pdl(sdsa_kv_warm_seed_alloc_kernel, dim3(1), dim3(kResolveThreads), 0, (cudaStream_t) stream, m, owner,
                   start_pos, count);
    check("warm_seed_alloc");
    const unsigned blocks = (unsigned) std::min(kCopyBlocks, count);
    bk::launch_pdl(sdsa_kv_warm_seed_copy_kernel, dim3(blocks), dim3(kCopyThreads), 0, (cudaStream_t) stream, m);
    check("warm_seed_copy");
}

void sdsa_kv_stream_alloc_slots(const SdsaKvStreamMap& m, int32_t owner, const int32_t* pos, const int32_t* row_owner,
                                int rows, int32_t* out_slots, void* stream) {
    if (!m.ctl || rows <= 0) return;
    if (m.n_slots < kSdsaStreamMinSlots || rows > kResolveThreads)
        basalt::throw_runtime("mistral5 kv_stream alloc_slots: invalid slots=%d rows=%d", m.n_slots, rows);
    bk::launch_pdl(sdsa_kv_alloc_slots_kernel, dim3(1), dim3(kResolveThreads), 0, (cudaStream_t) stream, m, owner, pos,
                   row_owner, rows, out_slots);
    check("alloc_slots");
}

void sdsa_kv_stream_resolve(const SdsaKvStreamMap& m, int32_t owner, const int32_t* pos, const int32_t* row_owner,
                            const int32_t* sel, int32_t* sel_mapped, int rows, int top_k, void* stream) {
    if (!m.ctl || rows <= 0 || top_k <= 0) return;
    if (m.n_slots < kSdsaStreamMinSlots)
        basalt::throw_runtime("mistral5 kv_stream resolve: n_slots %d < %d", m.n_slots, kSdsaStreamMinSlots);
    if ((m.row_bytes & 15) != 0 || (m.host_cs & 15) != 0)
        basalt::throw_runtime("mistral5 kv_stream resolve: 16-byte row alignment required");
    const unsigned chunks = (unsigned) ((top_k + kResolveThreads - 1) / kResolveThreads);
    bk::launch_pdl(sdsa_kv_resolve_kernel, dim3(chunks, (unsigned) rows), dim3(kResolveThreads), 0,
                   (cudaStream_t) stream, m, owner, pos, row_owner, sel, top_k);
    check("resolve");
    bk::launch_pdl(sdsa_kv_copy_map_kernel, dim3(kCopyBlocks), dim3(kCopyThreads), 0, (cudaStream_t) stream, m, owner,
                   pos, row_owner, sel, sel_mapped, rows, top_k);
    check("copy_map");
}

}  // namespace basalt::models::mistral5
