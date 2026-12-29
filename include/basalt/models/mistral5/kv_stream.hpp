// include/basalt/models/mistral5/kv_stream.hpp - pure-RAM GPU CLOCK slot cache for Mistral 5 host-resident SDSA KV.
// Keeps the full-context K/V rows in host RAM (host NUMA VMM or mapped pinned memory) while caching hot positions in a
// fixed-size GPU VRAM slot pool (~169 MiB total across 12 SDSA + 1 MTP layers at 1M context), saving ~7 GiB of VRAM
// without uncached PCIe gather stalls during decode or un-staged prefill. Graph-capture and PDL safe.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

/// Minimum slots per layer: matches the 1024-thread resolve block so one CLOCK sweep step never visits a slot twice.
inline constexpr int kSdsaStreamMinSlots = 1024;
/// Default GPU slot pool per SDSA layer (16,384 x 528 B = 8.25 MiB/layer; 8 rows of top_k=2048 fit disjointly).
inline constexpr int kSdsaStreamDefaultSlots = 16384;
/// Default GPU slot pool for the MTP BF16 layer (8,192 x 1024 B = 8.0 MiB; MTP runs 1 row/step).
inline constexpr int kSdsaStreamMtpSlots = 8192;
/// Recent positions seeded into the GPU slot cache on prefill-to-decode transition (~28 MiB across 13 layers, ~0.5 ms).
inline constexpr int64_t kSdsaStreamWarmSeed = 4096;
/// Number of int32 control words in SdsaKvStreamMap::ctl.
inline constexpr int kSdsaStreamCtlInts = 16;

struct SdsaKvStreamPlan {
    int n_slots = 0;           ///< cached GPU slots for this layer
    int max_resolve_rows = 1;  ///< maximum rows per single resolve call (overflow-proof: max_resolve_rows * top_k <= n_slots)
    uint64_t slot_bytes = 0;   ///< aligned GPU VRAM for the slot payload array
    uint64_t meta_bytes = 0;   ///< aligned GPU VRAM for page_table + slot arrays + miss lists + ctl
    uint64_t total_bytes() const { return slot_bytes + meta_bytes; }
};

inline uint64_t sdsa_stream_align256(uint64_t bytes) {
    return (std::max<uint64_t>(bytes, 16) + 255ull) & ~255ull;
}

/// Size one layer's GPU slot cache for `context` positions, `top_k` attention picks, and `row_bytes` per K/V row.
inline SdsaKvStreamPlan plan_sdsa_kv_stream(int64_t context, int top_k, size_t row_bytes, bool is_mtp) {
    SdsaKvStreamPlan p;
    if (context <= 0 || row_bytes == 0) return p;
    const int64_t min_for_row = std::max<int64_t>(kSdsaStreamMinSlots, ((int64_t) std::max(top_k, 1) + 1023) / 1024 * 1024);
    const int64_t target = std::max<int64_t>(is_mtp ? kSdsaStreamMtpSlots : kSdsaStreamDefaultSlots, min_for_row);
    const int64_t ctx_round = std::max<int64_t>(kSdsaStreamMinSlots, (context + 1023) / 1024 * 1024);
    p.n_slots = (int) std::min(target, std::max(min_for_row, ctx_round));
    p.max_resolve_rows = std::max(1, p.n_slots / std::max(1, top_k));
    p.slot_bytes = sdsa_stream_align256((uint64_t) p.n_slots * (uint64_t) row_bytes);
    const uint64_t table_b = sdsa_stream_align256((uint64_t) context * sizeof(int32_t));
    const uint64_t per_slot_b = sdsa_stream_align256((uint64_t) p.n_slots * sizeof(int32_t));
    const uint64_t ctl_b = sdsa_stream_align256((uint64_t) kSdsaStreamCtlInts * sizeof(int32_t));
    p.meta_bytes = table_b + 5ull * per_slot_b + ctl_b;
    return p;
}

/// Total GPU VRAM required by one session's SdsaKvStream across all SDSA layers (+ optional MTP) and shared scratch.
inline uint64_t sdsa_kv_stream_vram_bytes(int n_sdsa, bool has_mtp, KvFmt kv_fmt, int64_t context, int top_k,
                                          int max_sel_rows) {
    if (n_sdsa <= 0 || context <= 0) return 0;
    const SdsaKvStreamPlan sdsa_p = plan_sdsa_kv_stream(context, top_k, kv_row_bytes(kv_fmt), false);
    uint64_t total = (uint64_t) n_sdsa * sdsa_p.total_bytes();
    if (has_mtp) total += plan_sdsa_kv_stream(context, top_k, kv_row_bytes(KvFmt::Bf16), true).total_bytes();
    total += sdsa_stream_align256((uint64_t) std::max(1, max_sel_rows) * (uint64_t) std::max(1, top_k) * sizeof(int32_t));
    total += sdsa_stream_align256(64ull * sizeof(int32_t));
    return total;
}

/// Device pointers for one layer's GPU slot cache (POD, passed by value into CUDA kernels).
struct SdsaKvStreamMap {
    int32_t* page_table = nullptr;   ///< [n_pos]: cached GPU slot index [0..n_slots) or -1
    int32_t* slot_pos = nullptr;     ///< [n_slots]: position currently held by slot, or -1
    int32_t* slot_stamp = nullptr;   ///< [n_slots]: epoch of last touch (prevents same-call eviction)
    int32_t* slot_ref = nullptr;     ///< [n_slots]: CLOCK reference bit (0 or 1)
    int32_t* miss_pos = nullptr;     ///< [n_slots]: positions missed by the active resolve call
    int32_t* miss_slot = nullptr;    ///< [n_slots]: victim slots assigned to miss_pos
    int32_t* ctl = nullptr;          ///< [kSdsaStreamCtlInts]: epoch, hand, last_misses, overflow, stats, counters
    uint8_t* slots = nullptr;        ///< [n_slots][row_bytes] GPU VRAM K/V row pool (16-byte aligned)
    int64_t n_pos = 0;
    int32_t n_slots = 0;
    int32_t row_bytes = 0;
};

/// Reset all cache tables and counters (every position uncached, every slot empty).
void sdsa_kv_stream_reset(const SdsaKvStreamMap& m, void* stream);

/// Invalidate all cached slots holding positions >= `from_pos` (scans only `n_slots` entries; O(n_slots)).
void sdsa_kv_stream_invalidate_from(const SdsaKvStreamMap& m, int64_t from_pos, void* stream);

/// Invalidate any cached slots holding positions `pos[0..rows)` (called on prefill host-RAM writes).
void sdsa_kv_stream_invalidate_pos(const SdsaKvStreamMap& m, const int32_t* pos, int rows, void* stream);

/// Reset and seed the most recent `min(n_pos, max_seed, m.n_slots)` positions from `host_kv` into `m.slots`.
void sdsa_kv_stream_warm_seed(const SdsaKvStreamMap& m, const uint8_t* host_kv, int64_t host_cs, int64_t n_pos,
                              int64_t max_seed, void* stream);

/// Claim existing slots or CLOCK-allocate victim slots for `rows` (<= 64) newly written decode positions `pos[0..rows)`,
/// writing their GPU slot indices to `out_slots[0..rows)` for a following `kv_store_dual()`. Graph-capture safe.
void sdsa_kv_stream_alloc_slots(const SdsaKvStreamMap& m, const int32_t* pos, int rows, int32_t* out_slots, void* stream);

/// Resolve selected keys for `rows` queries (`rows * top_k <= m.n_slots`): marks hits, CLOCK-evicts misses, copies only
/// missed K/V rows from `host_kv` into `m.slots` via 16-byte `uint4` transfers, and writes GPU slot indices into
/// `sel_mapped[0..rows * top_k)` (may alias `sel`). Graph-capture and PDL safe.
void sdsa_kv_stream_resolve(const SdsaKvStreamMap& m, const uint8_t* host_kv, int64_t host_cs, const int32_t* pos,
                            const int32_t* sel, int32_t* sel_mapped, int rows, int top_k, void* stream);

}  // namespace basalt::models::mistral5
