// include/basalt/models/qwen4exp/kernels/kv_disk_prefetch.hpp - lossless async NVMe prefetch kernels for --kv-disk.
//
// Maintains a compact per-block INT8 index key cache (128 B codes + 2 B FP16 scale per block) inside KvDiskBacking
// and runs an INT8 Tensor Core approximate prefetch selector at R[L-1.5] (during MoE(L-2)) so NVMe DirectFile reads
// overlap across GDN(L-1), MoE(L-1), and layer L's prelude.  Layer L still runs exact block selection and exact CLOCK
// resolution, so model outputs and VRAM residency remain bit-for-bit unchanged.
#pragma once

#include <cstdint>

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

namespace basalt::kernels {

struct KvDiskDoorbell;

/// Maximum verify-window query rows handled by the solo disk prefetch histogram.
inline constexpr int kKvDiskPfMaxRows = 8;
/// Maximum batch verify-window query rows handled by the multi-slot disk prefetch histogram (matches kVerifyMaxT).
inline constexpr int kKvDiskPfMaxBatchRows = 256;
/// Monotone positive-float histogram bins (256 bins across [2^-6, 2^+10], 6.25% step per bin).
inline constexpr int kKvDiskPfHistBins = 256;
/// Upper bound on solo host prefetch staging capacity in blocks (8 MiB INT8 / 16 MiB FP16 pageable aligned).
inline constexpr int64_t kKvDiskMaxPrefetchBlocks = 2048;
/// Upper bound on multi-slot host prefetch staging capacity in blocks (up to 128 MiB INT8 / 256 MiB FP16 at C >= 32).
inline constexpr int64_t kKvDiskMaxBatchPrefetchBlocks = 32768;
/// Default predicted top-K per query row for R[L-1.5] prefetch.
inline constexpr int kKvDiskPrefetchTopK = 512;

/// Device-side descriptor for one QSA layer's async disk prefetch.
struct KvDiskPrefetchDev {
    KvDiskDoorbell* doorbell = nullptr;
    int32_t* pf_owners = nullptr;          ///< mapped host [pf_cap] (multi-slot batch mode only)
    int32_t* pf_blocks = nullptr;          ///< mapped host [pf_cap]
    int8_t* idx_q8p_codes = nullptr;       ///< device [max_blocks * idx_dim], contiguous for this layer (solo only)
    uint16_t* idx_q8p_scales = nullptr;    ///< device [max_blocks], FP16 per-block absmax/127 scale (solo only)
    int32_t* idx_q8p_synced = nullptr;     ///< device [1], blocks quantized so far for this layer (solo only)
    uint32_t* pf_hist = nullptr;           ///< device [max_rows * kKvDiskPfHistBins]
    int32_t* pf_ctl = nullptr;             ///< device [(solo: max_rows + 8) or (batch: 4 * max_rows + 8)]
    const volatile int64_t* flushed_blocks = nullptr;   ///< mapped host [1] (solo) or [n_slots * n_qsa_layers] (batch)
    const volatile int32_t* last_disk_miss = nullptr;   ///< mapped host [n_qsa_layers] (batch): -1 cold, >=0 last miss
    int64_t max_blocks = 0;
    int64_t pf_cap = 0;
    int idx_dim = 0;
    int layer = -1;
    int n_qsa_layers = 0;                  ///< QSA layers per conversation slot (stride in flushed_blocks for batch)
    int max_rows = kKvDiskPfMaxRows;       ///< row capacity of pf_hist / pf_ctl
};

/// Quantizes pooled FP32 indexer keys `[b0, b1)` of one QSA layer into the compact per-block INT8 prefetch cache
/// and advances `*pf.idx_q8p_synced` to `max(*synced, b1)`.
void kv_disk_idx_q8p_quantize_range(const float* idx_pooled, int64_t pooled_stride, const KvDiskPrefetchDev& pf,
                                    int64_t b0, int64_t b1, void* stream);

/// Resets `*pf.idx_q8p_synced` on device to `min(*synced, limit)` (or `0` when `limit <= 0`).
void kv_disk_idx_q8p_rewind(const KvDiskPrefetchDev& pf, int32_t limit, void* stream);

/// Runs the lossless async disk prefetch selector for one QSA layer in two launches: (1) INT8 Tensor Core scan over
/// synced flushed blocks with fused last-CTA threshold selection, and (2) warp-aggregated miss collection + doorbell
/// ring.  `pf_scores` is device scratch of at least `n_q * pf.max_blocks` bytes (reusing the verifier's `scores_`).
void kv_disk_prefetch_select(const int32_t* page_table, const float* q_idx, const int32_t* steps, int64_t n_q,
                             const QsaShapes& s, const KvDiskPrefetchDev& pf, uint8_t* pf_scores, void* stream,
                             int pf_k = kKvDiskPrefetchTopK);

/// Multi-slot lossless async disk prefetch selector (CUDA-graph capturable, zero extra static index VRAM):
/// scans each active segment's elastic `idx_pooled` keys via BF16 Tensor Core MMA over flushed blocks, computes per-row
/// histogram thresholds, collects fair-capped `(owner, block)` misses with `page_table[b] == -1`, and rings the
/// multi-owner prefetch doorbell.
void kv_disk_prefetch_select_seg(const QsaSegTable& seg_tab, const float* q_idx, const int32_t* steps, int64_t n_q,
                                 const QsaShapes& s, const KvDiskPrefetchDev& pf, uint8_t* pf_scores, void* stream,
                                 int pf_k = kKvDiskPrefetchTopK);

}  // namespace basalt::kernels
