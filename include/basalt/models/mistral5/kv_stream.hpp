// include/basalt/models/mistral5/kv_stream.hpp - shared GPU CLOCK slot cache for Mistral 5 host-resident SDSA KV.
// Keeps full-context K/V rows in elastic host RAM (host NUMA VMM or elastic mapped pinned memory) while caching hot
// positions across all active sessions in one shared fixed-size GPU VRAM slot pool (~113 MiB solo, ~217 MiB for 4
// concurrent slots across 12 SDSA + 1 MTP layers at 1M context). Per-session 1-based page_tables (0 = uncached,
// -1 = claiming, sl + 1 = slot sl) live in elastic VRAM pages backed lazily alongside indexer keys (0 B when idle).
// Graph-capture and PDL safe.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace basalt::models::mistral5 {

/// Minimum slots per layer: matches the 1024-thread resolve block so one CLOCK sweep step never visits a slot twice.
inline constexpr int kSdsaStreamMinSlots = 1024;
/// Solo-slot GPU pool per SDSA layer (16,384 x 528 B = 8.25 MiB/layer; 8 rows of top_k=2048 fit disjointly).
inline constexpr int kSdsaStreamDefaultSlots = 16384;
/// Shared multi-slot GPU pool per SDSA layer (32,768 x 528 B = 16.5 MiB/layer; 16 rows of top_k=2048 in one epoch).
inline constexpr int kSdsaStreamSharedBatchSlots = 32768;
/// Default GPU slot pool for the MTP BF16 layer (8,192 x 1024 B = 8.0 MiB; covers 4 concurrent draft rows in one epoch).
inline constexpr int kSdsaStreamMtpSlots = 8192;
/// Cap on shared multi-slot MTP BF16 pool (16,384 x 1024 B = 16.0 MiB; covers up to 8 concurrent draft rows per epoch).
inline constexpr int kSdsaStreamMtpMaxSlots = 16384;
/// Recent positions seeded into the GPU slot cache on prefill-to-decode transition (~28 MiB across 13 layers, ~0.5 ms).
inline constexpr int64_t kSdsaStreamWarmSeed = 4096;
/// Number of int32 control words in SdsaKvStreamMap::ctl.
inline constexpr int kSdsaStreamCtlInts = 16;

struct SdsaKvStreamPlan {
    int n_slots = 0;           ///< cached GPU slots for this shared layer pool
    int max_resolve_rows = 1;  ///< maximum rows per single resolve call (overflow-proof: max_resolve_rows * top_k <= n_slots)
    uint64_t slot_bytes = 0;   ///< aligned GPU VRAM for the slot payload array
    uint64_t meta_bytes = 0;   ///< aligned GPU VRAM for owner pointer tables + slot arrays + miss lists + ctl
    uint64_t total_bytes() const { return slot_bytes + meta_bytes; }
};

inline uint64_t sdsa_stream_align256(uint64_t bytes) {
    return (std::max<uint64_t>(bytes, 16) + 255ull) & ~255ull;
}

/// Size one layer's shared GPU slot cache for `context` positions per session, `top_k` attention picks, `row_bytes`
/// per K/V row, and `n_owners` sessions sharing the pool.
inline SdsaKvStreamPlan plan_sdsa_kv_stream(int64_t context, int top_k, size_t row_bytes, bool is_mtp,
                                            int n_owners = 1) {
    SdsaKvStreamPlan p;
    if (context <= 0 || row_bytes == 0) return p;
    const int owners = std::max(1, n_owners);
    const int64_t min_for_row =
        std::max<int64_t>(kSdsaStreamMinSlots, ((int64_t) std::max(top_k, 1) + 1023) / 1024 * 1024);
    int64_t target = is_mtp ? kSdsaStreamMtpSlots : (owners > 1 ? kSdsaStreamSharedBatchSlots : kSdsaStreamDefaultSlots);
    if (is_mtp && owners > 1) {
        const int64_t mtp_batch = ((int64_t) owners * (int64_t) std::max(top_k, 1) + 1023) / 1024 * 1024;
        target = std::min<int64_t>(kSdsaStreamMtpMaxSlots, std::max<int64_t>(kSdsaStreamMtpSlots, mtp_batch));
    }
    target = std::max(target, min_for_row);
    const int64_t cap_pos = context > std::numeric_limits<int64_t>::max() / owners ? context : context * (int64_t) owners;
    const int64_t ctx_round = std::max<int64_t>(kSdsaStreamMinSlots, (cap_pos + 1023) / 1024 * 1024);
    p.n_slots = (int) std::min(target, std::max(min_for_row, ctx_round));
    p.max_resolve_rows = std::max(1, p.n_slots / std::max(1, top_k));
    p.slot_bytes = sdsa_stream_align256((uint64_t) p.n_slots * (uint64_t) row_bytes);
    const uint64_t owner_ptr_b = sdsa_stream_align256((uint64_t) owners * sizeof(void*));
    const uint64_t per_slot_b = sdsa_stream_align256((uint64_t) p.n_slots * sizeof(int32_t));
    const uint64_t ctl_b = sdsa_stream_align256((uint64_t) kSdsaStreamCtlInts * sizeof(int32_t));
    p.meta_bytes = 2ull * owner_ptr_b + 7ull * per_slot_b + ctl_b;
    return p;
}

/// Total GPU VRAM required by the model's shared SdsaKvStream pool across all SDSA layers (+ optional MTP) and scratch.
/// Per-session 1-based page_tables are backed elastically in PooledKv alongside indexer keys (counted in kv_per_token).
inline uint64_t sdsa_kv_stream_vram_bytes(int n_sdsa, bool has_mtp, KvFmt kv_fmt, int64_t context, int top_k,
                                          int max_sel_rows, int n_owners = 1) {
    if (n_sdsa <= 0 || context <= 0) return 0;
    const SdsaKvStreamPlan sdsa_p = plan_sdsa_kv_stream(context, top_k, kv_row_bytes(kv_fmt), false, n_owners);
    uint64_t total = (uint64_t) n_sdsa * sdsa_p.total_bytes();
    if (has_mtp) total += plan_sdsa_kv_stream(context, top_k, kv_row_bytes(KvFmt::Bf16), true, n_owners).total_bytes();
    total += sdsa_stream_align256((uint64_t) std::max(1, max_sel_rows) * (uint64_t) std::max(1, top_k) * sizeof(int32_t));
    total += sdsa_stream_align256(64ull * sizeof(int32_t));
    return total;
}

/// Device pointers for one layer's shared GPU slot cache (POD, passed by value into CUDA kernels).
/// Per-owner page_tables use 1-based encoding: 0 = uncached (zero-filled VMM page), -1 = claiming, sl + 1 = slot `sl`.
struct SdsaKvStreamMap {
    int32_t** owner_pt = nullptr;      ///< device [n_owners]: each owner's elastic 1-based page_table base (+ layer)
    const uint8_t** owner_kv = nullptr;///< device [n_owners]: each owner's elastic host-RAM K/V base for this layer
    int32_t* slot_owner = nullptr;     ///< device [n_slots]: owner id [0..n_owners) currently in slot, or -1
    int32_t* slot_pos = nullptr;       ///< device [n_slots]: position currently held by slot, or -1
    int32_t* slot_stamp = nullptr;     ///< device [n_slots]: epoch of last touch (prevents same-epoch eviction)
    int32_t* slot_ref = nullptr;       ///< device [n_slots]: CLOCK reference bit (0 or 1)
    int32_t* miss_owner = nullptr;     ///< device [n_slots]: owner id of each miss in active resolve/warm_seed
    int32_t* miss_pos = nullptr;       ///< device [n_slots]: position of each miss in active resolve/warm_seed
    int32_t* miss_slot = nullptr;      ///< device [n_slots]: victim slot assigned to each miss
    int32_t* ctl = nullptr;            ///< device [kSdsaStreamCtlInts]: epoch, hand, last_misses, overflow, stats, counters
    uint8_t* slots = nullptr;          ///< device [n_slots][row_bytes] shared GPU VRAM K/V row pool (16-byte aligned)
    int64_t n_pos = 0;                 ///< context length (max valid position + 1)
    int64_t host_cs = 0;               ///< host-RAM K/V row stride in bytes (16-byte aligned, common across owners)
    int32_t n_owners = 0;              ///< number of sessions sharing this pool (>= 1)
    int32_t pt_stride = 1;             ///< int32 stride between positions in owner_pt[owner]
    int32_t n_slots = 0;               ///< cached GPU slots in this shared pool
    int32_t row_bytes = 0;             ///< bytes per K/V row in `slots` (16-byte aligned)
};

/// Initialize shared slot metadata, owner pointer tables, and control counters once at pool creation.
void sdsa_kv_stream_init_pool(const SdsaKvStreamMap& m, void* stream);

/// Register an owner's fixed elastic page_table pointer (`pt`) and host K/V pointer (`host_kv`) in the shared pool.
void sdsa_kv_stream_bind_owner(const SdsaKvStreamMap& m, int32_t owner, int32_t* pt, const uint8_t* host_kv,
                               void* stream);

/// Evict all cached slots belonging to `owner` and clear their 1-based page_table entries to 0 (O(n_slots)).
/// Must run before synchronizing and trimming `owner`'s elastic page_table pages.
void sdsa_kv_stream_evict_owner(const SdsaKvStreamMap& m, int32_t owner, void* stream);

/// Invalidate all cached slots belonging to `owner` with position >= `from_pos` (O(n_slots)).
/// Must run before synchronizing and trimming `owner`'s elastic page_table pages past `from_pos`.
void sdsa_kv_stream_invalidate_from(const SdsaKvStreamMap& m, int32_t owner, int64_t from_pos, void* stream);

/// Invalidate any cached slots belonging to `owner` at positions `pos[0..rows)` (called on prefill host-RAM writes).
void sdsa_kv_stream_invalidate_pos(const SdsaKvStreamMap& m, int32_t owner, const int32_t* pos, int rows, void* stream);

/// Evict `owner`'s stale entries and CLOCK-seed up to `min(n_pos, max_seed, m.n_slots / max(1, m.n_owners))` recent
/// positions from `owner_kv[owner]` into `m.slots`, preserving other owners' hot entries safely.
void sdsa_kv_stream_warm_seed(const SdsaKvStreamMap& m, int32_t owner, int64_t n_pos, int64_t max_seed, void* stream);

/// Claim existing slots or CLOCK-allocate victim slots for `rows` (<= 1024) newly written decode positions `pos[0..rows)`,
/// writing their GPU slot indices to `out_slots[0..rows)` for a following `kv_store_dual()` or `sdsa_store_batch()`.
/// When `row_owner` is non-null, row `r` uses owner `row_owner[r]`; otherwise all rows use `owner`. Graph-capture safe.
void sdsa_kv_stream_alloc_slots(const SdsaKvStreamMap& m, int32_t owner, const int32_t* pos, const int32_t* row_owner,
                                int rows, int32_t* out_slots, void* stream);

/// Resolve selected keys for `rows` queries (`rows * top_k <= m.n_slots`) in ONE CLOCK epoch: marks hits, CLOCK-evicts
/// misses across all participating owners, copies only missed K/V rows from `owner_kv` into `m.slots` via 16-byte
/// `uint4` transfers, and writes GPU slot indices into `sel_mapped[0..rows * top_k)` (may alias `sel`).
/// When `row_owner` is non-null, row `r` uses owner `row_owner[r]`; otherwise all rows use `owner`. Graph-capture & PDL safe.
void sdsa_kv_stream_resolve(const SdsaKvStreamMap& m, int32_t owner, const int32_t* pos, const int32_t* row_owner,
                            const int32_t* sel, int32_t* sel_mapped, int rows, int top_k, void* stream);

}  // namespace basalt::models::mistral5
