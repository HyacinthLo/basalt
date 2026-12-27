// include/basalt/models/qwen4exp/kernels/kv_disk_prefetch.hpp - lossless async NVMe prefetch kernels for --kv-disk.
//
// Runs an approximate prefetch selector at R[L-1.5] (during MoE(L-2)) directly over QsaState's elastic COW INT8-g16
// index companion `idx_q8` (160 B/block, zero duplicate static VRAM allocation or redundant quantization), falling back
// inline to FP32 `idx_pooled` for unsynced tail blocks or short contexts (< 64K) where `idx_q8` is unallocated.
// NVMe DirectFile reads overlap across GDN(L-1), MoE(L-1), and layer L's prelude; layer L still runs exact block
// selection and exact CLOCK resolution, so model outputs and VRAM residency remain bit-for-bit unchanged.
#pragma once

#include <cstdint>

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

namespace basalt::kernels {

struct KvDiskDoorbell;

/// Maximum verify-window query rows handled by the disk prefetch histogram.
inline constexpr int kKvDiskPfMaxRows = 8;
/// Monotone positive-float histogram bins (256 bins across [2^-6, 2^+10], 6.25% step per bin).
inline constexpr int kKvDiskPfHistBins = 256;
/// Upper bound on host prefetch staging capacity in blocks (8 MiB INT8 / 16 MiB FP16 pageable aligned).
inline constexpr int64_t kKvDiskMaxPrefetchBlocks = 2048;
/// Default predicted top-K per query row for R[L-1.5] prefetch.
inline constexpr int kKvDiskPrefetchTopK = 512;

/// Device-side descriptor for one QSA layer's async disk prefetch.
struct KvDiskPrefetchDev {
    KvDiskDoorbell* doorbell = nullptr;
    int32_t* pf_blocks = nullptr;          ///< mapped host [pf_cap]
    uint32_t* pf_hist = nullptr;           ///< device [kKvDiskPfMaxRows * kKvDiskPfHistBins]
    int32_t* pf_ctl = nullptr;             ///< device [kKvDiskPfMaxRows + 8]
    const volatile int64_t* flushed_blocks = nullptr;   ///< mapped host [1], blocks flushed to disk for this layer
    int64_t max_blocks = 0;
    int64_t pf_cap = 0;
    int idx_dim = 0;
    int layer = -1;
};

/// Runs the lossless async disk prefetch selector for one QSA layer in two launches: (1) BF16 Tensor Core MMA scan
/// over dequantized `idx_q8` (160 B/block INT8-g16, plus inline FP32 `idx_pooled` scan for unsynced tail blocks or
/// short < 64K contexts where `idx_q8` is null) with fused last-CTA threshold selection, and (2) warp-aggregated miss
/// collection + doorbell ring.  `pf_scores` is device scratch of at least `n_q * pf.max_blocks` bytes (reusing `scores_`).
void kv_disk_prefetch_select(const int32_t* page_table, const float* idx_pooled, int64_t pooled_stride,
                             const uint8_t* idx_q8, int64_t q8_stride, const int32_t* idx_q8_synced,
                             const float* q_idx, const int32_t* steps, int64_t n_q, const QsaShapes& s,
                             const KvDiskPrefetchDev& pf, uint8_t* pf_scores, void* stream,
                             int pf_k = kKvDiskPrefetchTopK);

}  // namespace basalt::kernels
