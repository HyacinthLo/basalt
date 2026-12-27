// include/basalt/models/qwen4exp/kernels/kv_stream_shared.hpp - cross-slot shared VRAM KV page pool for QSA layers.
//
// When a server runs multiple concurrent slots with --kv-resident (RAM-streamed or --kv-disk), all slots on a device
// share ONE VRAM page pool per QSA layer instead of duplicating a fixed private pool per slot. Each conversation slot
// keeps its own page_table[block] -> phys_slot (or -1) and its own authoritative host/disk backing, while one shared
// KvSharedMap owns the CLOCK eviction state across all slots (slot_owner[phys_slot], slot_block[phys_slot]).
//
// Attention and KV-append kernels are unchanged: they read/write through each slot's page_table and the shared pool
// pointers. Only the resolver and per-slot eviction know about cross-slot ownership.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cstdint>
#include <string>

namespace basalt::kernels {

/// Shared CLOCK residency map over one VRAM page pool of `n_slots` physical pages serving up to `n_owners`
/// conversation slots on one device. All pointers live in device memory at fixed addresses (graph-capturable).
struct KvSharedMap {
    int32_t** page_tables = nullptr;   ///< device [n_owners]: each conversation slot's page_table[n_blocks]
    int32_t* slot_owner = nullptr;     ///< device [n_slots]: owning conversation slot, or -1 if free
    int32_t* slot_block = nullptr;     ///< device [n_slots]: logical block id in owner's sequence, or -1
    int32_t* slot_stamp = nullptr;     ///< device [n_slots]: last resolve epoch that touched this physical slot
    int32_t* slot_ref = nullptr;       ///< device [n_slots]: CLOCK second-chance reference bit
    int32_t* ctl = nullptr;            ///< device [kKvCtlInts]: epoch, hand, misses, overflow, u64 counters, arrival
    int32_t* miss_owner = nullptr;     ///< device [n_slots]: owning slot of miss k
    int32_t* miss_block = nullptr;     ///< device [n_slots]: logical block of miss k
    int32_t* miss_slot = nullptr;      ///< device [n_slots]: assigned physical slot of miss k
    int64_t n_blocks = 0;
    int64_t n_slots = 0;
    int32_t n_owners = 0;
};

/// Device bytes required for a KvSharedMap's arrays (7 per-slot int32 arrays + ctl + owner pointer table + padding).
inline uint64_t kv_shared_map_bytes(int64_t n_slots, int32_t n_owners) {
    const uint64_t owners = (uint64_t) (n_owners > 0 ? n_owners : 1);
    return (uint64_t) n_slots * 4ull * 7ull + (uint64_t) kKvCtlInts * 4ull + owners * sizeof(int32_t*) + 256ull;
}

/// Registers conversation slot `owner`'s device `page_table` pointer in `m.page_tables[owner]`.
bool kv_shared_bind_owner(const KvSharedMap& m, int32_t owner, int32_t* page_table, void* stream = nullptr,
                          std::string* err = nullptr);

/// Resets the entire shared map (every physical slot freed, counters zeroed, and every bound owner's page_table set
/// to -1). Used at initial setup.
bool kv_shared_reset_all(const KvSharedMap& m, void* stream, std::string* err = nullptr);

/// Evicts ONLY conversation slot `owner` from the shared pool: sets `page_tables[owner][0..n_blocks)` to -1 (when
/// `clear_page_table` is true) and frees every physical slot with `slot_owner[j] == owner`. Peer slots' resident pages
/// stay hot and intact.
bool kv_shared_evict_slot(const KvSharedMap& m, int32_t owner, void* stream, std::string* err = nullptr,
                          bool clear_page_table = true);

/// Solo window resolve for `owner` inside a shared RAM-streamed pool (capturable). May evict cold pages belonging to
/// peer slots and clears the evicted owner's page_table entry.
void kv_stream_resolve_shared_solo(const KvSharedMap& m, int32_t owner, const QsaAttnPools& slots,
                                   const KvHostPools& host, int fmt, const int32_t* ids, const int32_t* steps,
                                   int64_t n_q, int64_t cap, const QsaShapes& s, void* stream);

/// Batch window resolve across all active segments of `t` into one shared RAM-streamed pool (capturable).
/// Performs a single global CLOCK sweep so every active row's selected blocks are resident simultaneously before
/// `qsa_dec_attn_seg` runs.
void kv_stream_resolve_shared_seg(const KvSharedMap& m, const QsaSegTable& t, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, void* stream);

/// Solo window resolve for `owner` inside a shared disk-backed pool (capturable). `stream_id` is the flat
/// `(owner * n_qsa_layers + qsa_layer)` index into `KvDiskBacking`.
void kv_stream_resolve_shared_disk_solo(const KvSharedMap& m, int32_t owner, const QsaAttnPools& slots,
                                        const KvHostPools& host, const KvDiskDev& disk, int stream_id,
                                        const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                                        const QsaShapes& s, void* stream);

/// Batch window resolve across all active segments of `t` into one shared disk-backed pool (capturable).
/// `disk` must come from `KvDiskBacking::dev_for_batch(qsa_layer)`.
void kv_stream_resolve_shared_disk_seg(const KvSharedMap& m, const QsaSegTable& t, const KvDiskDev& disk,
                                       int qsa_layer, const int32_t* ids, const int32_t* steps, int64_t cap,
                                       const QsaShapes& s, void* stream);

/// Prefill-to-decode warm-seeding for conversation `owner` inside a shared cross-slot VRAM pool.
/// Claims up to a fair-share hot budget (`max(513, ceil(n_slots / n_owners))`, `ref = 1`) from `owner`'s trailing
/// prompt selections without wiping peer slots' hot pages, and backfills only currently empty physical slots with
/// unreferenced (`ref = 0`) filler when `stage_full` is true. Copies directly D2D from prefill's `stage` pool.
bool kv_stream_warm_seed_shared(const KvSharedMap& m, int32_t owner, const QsaAttnPools& slots,
                                const KvHostPools& stage, int fmt, const int32_t* ids, const int32_t* steps,
                                int64_t n_rows, int64_t cap, int64_t b_append_lo, int64_t total_blocks,
                                int64_t skip_block, bool stage_full, const QsaShapes& s, uint32_t* scratch,
                                uint64_t scratch_bytes, void* stream);

/// Synchronous read of the shared map's hit/miss/overflow counters.
KvStreamCounters kv_shared_counters(const KvSharedMap& m);

}  // namespace basalt::kernels
