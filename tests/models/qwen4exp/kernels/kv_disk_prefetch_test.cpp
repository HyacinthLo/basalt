// tests/models/qwen4exp/kernels/kv_disk_prefetch_test.cpp - parity, invariance, end-to-end async prefetch & microbench.
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk_prefetch.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream_shared.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "kv_disk_test_util.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

using kvtest::ck;
using kvtest::dalloc;

constexpr int kIdxDim = 128;
constexpr int kIdxQHeads = 4;
constexpr int kBinShift = 19;
constexpr int kBinBias = (0x3C800000 >> kBinShift) - 1;

int cpu_pf_score_bin(float sc) {
    if (!(sc > 0.0f) || !std::isfinite(sc)) return 0;
    uint32_t bits = 0;
    std::memcpy(&bits, &sc, 4);
    const int raw = static_cast<int>(bits >> kBinShift) - kBinBias;
    return raw <= 0 ? 1 : (raw >= k::kKvDiskPfHistBins - 1 ? k::kKvDiskPfHistBins - 1 : raw);
}

int test_quantize_and_selector_parity(cudaStream_t st, const std::string& dir) {
    int bad = 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 8192;
    const int64_t flushed = 6000;
    const int64_t pooled_stride = (int64_t) kIdxDim * 10;   // realistic 10-layer interleaved stride

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, n_blocks, s, err, 256, 2048, k::kKvInt8)) {
        std::fprintf(stderr, "prefetch parity init failed: %s\n", err.c_str());
        return 1;
    }
    kvtest::Pools ring;
    ring.alloc(256, s, true, 256, k::kKvInt8);
    if (!ring.register_layer(disk, 0, err)) {
        std::fprintf(stderr, "register_layer failed: %s\n", err.c_str());
        ring.free_all();
        return 1;
    }

    const k::KvDiskBytes plan = k::kv_disk_bytes(s, 1, n_blocks, 2048, k::kKvInt8);
    const k::KvDiskBytes actual = disk.actual_bytes();
    if (actual.pinned != plan.pinned || actual.pageable != plan.pageable || actual.vram != plan.vram) {
        std::fprintf(stderr, "kv_disk_bytes mismatch: plan=(%llu,%llu,%llu) actual=(%llu,%llu,%llu)\n",
                     (unsigned long long) plan.pinned, (unsigned long long) plan.pageable,
                     (unsigned long long) plan.vram, (unsigned long long) actual.pinned,
                     (unsigned long long) actual.pageable, (unsigned long long) actual.vram);
        ring.free_all();
        return 1;
    }

    // Flush `flushed` dummy blocks so flushed_blocks == 6000 on device and host.
    kvtest::Pools stage;
    stage.alloc(1024, s, false, 0, k::kKvInt8);
    for (int64_t b = 0; b < flushed; b += 1024) {
        const int64_t take = std::min<int64_t>(1024, flushed - b);
        if (!disk.flush_from_stage(0, stage.attn(nullptr), b, take, st, err)) {
            std::fprintf(stderr, "flush_from_stage failed: %s\n", err.c_str());
            return 1;
        }
    }

    std::mt19937 rng(20261227);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_pooled((size_t) n_blocks * pooled_stride, 0.0f);
    for (int64_t b = 0; b < n_blocks; ++b)
        for (int j = 0; j < kIdxDim; ++j) h_pooled[(size_t) b * pooled_stride + j] = nd(rng);

    float* d_pooled = dalloc<float>((size_t) n_blocks * pooled_stride);
    ck(cudaMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * 4, cudaMemcpyHostToDevice), "up pooled");

    const k::KvDiskPrefetchDev pf = disk.prefetch_dev(0);
    // Quantize first 4096 blocks explicitly (prefill path), leave [4096, 6000) for decode sync path.
    k::kv_disk_idx_q8p_quantize_range(d_pooled, pooled_stride, pf, 0, 4096, st);
    ck(cudaStreamSynchronize(st), "quant sync");

    // Verify quantized codes & scales against double-precision CPU reference on [0, 4096).
    std::vector<int8_t> h_codes((size_t) n_blocks * kIdxDim);
    std::vector<uint16_t> h_scales((size_t) n_blocks);
    ck(cudaMemcpy(h_codes.data(), pf.idx_q8p_codes, (size_t) 4096 * kIdxDim, cudaMemcpyDeviceToHost), "dl codes");
    ck(cudaMemcpy(h_scales.data(), pf.idx_q8p_scales, (size_t) 4096 * 2, cudaMemcpyDeviceToHost), "dl scales");
    double max_abs = 0.0, max_rel = 0.0;
    int code_diffs = 0;
    for (int64_t b = 0; b < 4096; ++b) {
        double am = 0.0;
        for (int j = 0; j < kIdxDim; ++j) am = std::max(am, std::fabs((double) h_pooled[(size_t) b * pooled_stride + j]));
        const __half sh = __float2half_rn((float) (am / 127.0));
        const double sf = (double) __half2float(sh);
        const double inv = sf > 0.0 ? 1.0 / sf : 0.0;
        if (h_scales[(size_t) b] != __half_as_ushort(sh)) ++code_diffs;
        for (int j = 0; j < kIdxDim; ++j) {
            const double orig = (double) h_pooled[(size_t) b * pooled_stride + j];
            const int q = std::max(-127, std::min(127, (int) std::lrint(orig * inv)));
            if ((int) h_codes[(size_t) b * kIdxDim + j] != q) ++code_diffs;
            const double deq = (double) q * sf;
            const double ae = std::fabs(deq - orig);
            max_abs = std::max(max_abs, ae);
            if (am > 0.0) max_rel = std::max(max_rel, ae / am);
        }
    }
    std::printf("  idx_q8p quantize parity vs CPU double: diffs=%d max_abs=%.5f max_rel=%.5f %s\n",
                code_diffs, max_abs, max_rel, code_diffs == 0 ? "ok" : "FAIL");
    if (code_diffs != 0) ++bad;

    // Build realistic page_table (~25% resident, ~75% missing) and 8 query rows.
    std::vector<int32_t> h_pt((size_t) n_blocks, -1);
    for (int64_t b = 0; b < n_blocks; ++b)
        if ((b % 4) == 0) h_pt[(size_t) b] = (int32_t) (b / 4);
    int32_t* d_pt = dalloc<int32_t>((size_t) n_blocks);
    ck(cudaMemcpy(d_pt, h_pt.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "up pt");

    std::vector<float> h_q((size_t) 8 * kIdxQHeads * kIdxDim);
    for (float& x : h_q) x = nd(rng);
    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up q");

    std::vector<int32_t> h_steps((size_t) 8 * k::kStepCount, 0);
    for (int t = 0; t < 8; ++t) k::qsa_step_fill(h_steps.data() + t * k::kStepCount, flushed * s.idx_block + 16 + t, s);
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up steps");

    uint8_t* d_scores = dalloc<uint8_t>((size_t) 8 * n_blocks);
    // Incrementally quantize remaining flushed blocks [4096, 6000) (mirrors decode commit flush path).
    k::kv_disk_idx_q8p_quantize_range(d_pooled, pooled_stride, pf, 4096, flushed, st);
    k::kv_disk_prefetch_select(d_pt, d_q, d_steps, 8, s, pf, d_scores, st, 512);
    ck(cudaStreamSynchronize(st), "pf8 sync");

    // Verify all 6000 flushed blocks quantized and verify MMA score bins vs double-precision CPU reference.
    std::vector<uint8_t> h_bins8((size_t) 8 * n_blocks);
    ck(cudaMemcpy(h_bins8.data(), d_scores, h_bins8.size(), cudaMemcpyDeviceToHost), "dl bins8");
    ck(cudaMemcpy(h_codes.data(), pf.idx_q8p_codes, (size_t) flushed * kIdxDim, cudaMemcpyDeviceToHost), "dl codes6k");
    ck(cudaMemcpy(h_scales.data(), pf.idx_q8p_scales, (size_t) flushed * 2, cudaMemcpyDeviceToHost), "dl scales6k");

    int bin_diffs = 0;
    for (int t = 0; t < 8; ++t) {
        std::vector<int8_t> qq((size_t) kIdxQHeads * kIdxDim);
        double qsc[kIdxQHeads]{};
        for (int h = 0; h < kIdxQHeads; ++h) {
            double am = 0.0;
            for (int j = 0; j < kIdxDim; ++j)
                am = std::max(am, std::fabs((double) h_q[((size_t) t * kIdxQHeads + h) * kIdxDim + j]));
            qsc[h] = am / 127.0;
            const double inv = qsc[h] > 0.0 ? 1.0 / qsc[h] : 0.0;
            for (int j = 0; j < kIdxDim; ++j)
                qq[(size_t) h * kIdxDim + j] =
                    (int8_t) std::max(-127, std::min(127, (int) std::lrint(h_q[((size_t) t * kIdxQHeads + h) * kIdxDim + j] * inv)));
        }
        for (int64_t b = 0; b < flushed; ++b) {
            const double ks = (double) __half2float(__ushort_as_half(h_scales[(size_t) b]));
            double sc = 0.0;
            for (int h = 0; h < kIdxQHeads; ++h) {
                int32_t acc = 0;
                for (int j = 0; j < kIdxDim; ++j)
                    acc += (int32_t) h_codes[(size_t) b * kIdxDim + j] * (int32_t) qq[(size_t) h * kIdxDim + j];
                const double d = (double) acc * qsc[h] * ks;
                if (d > 0.0) sc += d;
            }
            const int want = cpu_pf_score_bin((float) sc);
            if ((int) h_bins8[(size_t) t * n_blocks + b] != want) ++bin_diffs;
        }
    }
    std::printf("  MMA score-bin parity vs CPU double (8x6000): diffs=%d %s\n", bin_diffs, bin_diffs == 0 ? "ok" : "FAIL");
    if (bin_diffs != 0) ++bad;

    // Width & row-position invariance: row 5 of nq=8 must match row 0 of nq=1 and row 2 of nq=4 bit-for-bit!
    for (auto [wnq, wpos] : std::vector<std::pair<int, int>>{{1, 0}, {4, 2}}) {
        std::vector<float> qw((size_t) wnq * kIdxQHeads * kIdxDim, 0.0f);
        std::memcpy(qw.data() + (size_t) wpos * kIdxQHeads * kIdxDim,
                    h_q.data() + (size_t) 5 * kIdxQHeads * kIdxDim, (size_t) kIdxQHeads * kIdxDim * 4);
        ck(cudaMemcpy(d_q, qw.data(), qw.size() * 4, cudaMemcpyHostToDevice), "up qw");
        k::kv_disk_prefetch_select(d_pt, d_q, d_steps, wnq, s, pf, d_scores, st, 512);
        ck(cudaStreamSynchronize(st), "inv sync");
        std::vector<uint8_t> got((size_t) n_blocks);
        ck(cudaMemcpy(got.data(), d_scores + (size_t) wpos * n_blocks, (size_t) n_blocks, cudaMemcpyDeviceToHost), "dl inv");
        int d = 0;
        for (int64_t b = 0; b < flushed; ++b)
            if (got[(size_t) b] != h_bins8[(size_t) 5 * n_blocks + b]) ++d;
        std::printf("  width/pos invariance (nq=%d row=%d vs nq=8 row=5): diffs=%d %s\n", wnq, wpos, d, d == 0 ? "ok" : "FAIL");
        if (d != 0) ++bad;
    }

    // Adversarial: all-zero & NaN/Inf must not crash or latch errors.
    std::vector<float> h_adv((size_t) 8 * kIdxQHeads * kIdxDim, 0.0f);
    h_adv[0] = std::numeric_limits<float>::quiet_NaN();
    h_adv[1] = std::numeric_limits<float>::infinity();
    ck(cudaMemcpy(d_q, h_adv.data(), h_adv.size() * 4, cudaMemcpyHostToDevice), "up adv");
    k::kv_disk_prefetch_select(d_pt, d_q, d_steps, 4, s, pf, d_scores, st, 640);
    ck(cudaStreamSynchronize(st), "adv sync");
    disk.drain_prefetch();
    if (disk.has_error()) {
        std::fprintf(stderr, "adversarial prefetch latched unexpected error: %s\n", disk.last_error().c_str());
        ++bad;
    }

    ck(cudaFree(d_pooled), "free"); ck(cudaFree(d_pt), "free"); ck(cudaFree(d_q), "free");
    ck(cudaFree(d_steps), "free"); ck(cudaFree(d_scores), "free");
    disk.release();
    ring.free_all();
    stage.free_all();
    return bad;
}

// End-to-end test: async prefetch overlaps with exact resolve_disk_kernel; verifies bitwise-identical VRAM slots AND
// CLOCK metadata compared against a clean non-prefetched run (both INT8 and FP16).
int test_e2e_prefetch_resolve_parity(cudaStream_t st, const std::string& dir, int fmt) {
    k::wait_abort_clear();
    int bad = 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 4096;
    const int64_t n_slots = 1536;
    const int64_t ring_blocks = 256;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    kvtest::Pools stage, slots_ref, slots_pf, ring_ref, ring_pf;
    stage.alloc(n_blocks, s, false, 0, fmt);
    slots_ref.alloc(n_slots, s, false, 0, fmt);
    slots_pf.alloc(n_slots, s, false, 0, fmt);
    ring_ref.alloc(ring_blocks, s, true, ring_blocks, fmt);
    ring_pf.alloc(ring_blocks, s, true, ring_blocks, fmt);

    std::mt19937 rng(fmt == k::kKvInt8 ? 1001 : 2002);
    const size_t k_bytes = (size_t) n_blocks * stage.block_plane_bytes(s);
    std::vector<uint8_t> h_k(k_bytes), h_v(k_bytes), h_ks, h_vs;
    for (size_t i = 0; i < k_bytes; ++i) { h_k[i] = (uint8_t) (rng() & 0xFF); h_v[i] = (uint8_t) (rng() & 0xFF); }
    ck(cudaMemcpy(stage.k_bytes(), h_k.data(), k_bytes, cudaMemcpyHostToDevice), "up k");
    ck(cudaMemcpy(stage.v_bytes(), h_v.data(), k_bytes, cudaMemcpyHostToDevice), "up v");
    const size_t blk_scale_bytes =
        fmt == k::kKvInt8 ? (size_t) (s.n_head_kv * s.page_size * (s.head_dim / k::KV_Q8_GROUP) * 2) : 0;
    if (fmt == k::kKvInt8) {
        const size_t sc_bytes = (size_t) n_blocks * blk_scale_bytes;
        h_ks.resize(sc_bytes);
        h_vs.resize(sc_bytes);
        for (size_t i = 0; i < sc_bytes; ++i) { h_ks[i] = (uint8_t) ((rng() % 200) + 1); h_vs[i] = (uint8_t) ((rng() % 200) + 1); }
        ck(cudaMemcpy(stage.dev.k_scale, h_ks.data(), sc_bytes, cudaMemcpyHostToDevice), "up ks");
        ck(cudaMemcpy(stage.dev.v_scale, h_vs.data(), sc_bytes, cudaMemcpyHostToDevice), "up vs");
    }

    k::KvDiskBacking d_ref, d_pf;
    std::string err;
    if (!d_ref.init(dir, 1, n_blocks, s, err, ring_blocks, 2048, fmt) || !ring_ref.register_layer(d_ref, 0, err) ||
        !d_pf.init(dir, 1, n_blocks, s, err, ring_blocks, 2048, fmt) || !ring_pf.register_layer(d_pf, 0, err)) {
        std::fprintf(stderr, "e2e init failed: %s\n", err.c_str());
        return 1;
    }
    if (!d_ref.flush_from_stage(0, stage.attn(nullptr), 0, n_blocks, st, err) ||
        !d_pf.flush_from_stage(0, stage.attn(nullptr), 0, n_blocks, st, err)) {
        std::fprintf(stderr, "e2e flush failed: %s\n", err.c_str());
        return 1;
    }

    // Prepare pooled keys so prefetch predicts ~80% of exact blocks + ~20% false positives, leaving ~20% residual misses.
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_pooled((size_t) n_blocks * kIdxDim, 0.0f);
    for (float& x : h_pooled) x = nd(rng);
    float* d_pooled = dalloc<float>(h_pooled.size());
    ck(cudaMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * 4, cudaMemcpyHostToDevice), "up pooled");
    k::kv_disk_idx_q8p_quantize_range(d_pooled, kIdxDim, d_pf.prefetch_dev(0), 0, n_blocks, st);

    std::vector<float> h_q((size_t) 4 * kIdxQHeads * kIdxDim);
    for (float& x : h_q) x = nd(rng);
    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up q");

    // Pick exact block selections: 200 blocks from prefetch top scores + 60 random unpredicted blocks.
    k::KvStreamMap m_ref{}, m_pf{};
    auto init_map = [&](k::KvStreamMap& m) {
        m.page_table = dalloc<int32_t>((size_t) n_blocks);
        m.slot_block = dalloc<int32_t>((size_t) n_slots);
        m.slot_stamp = dalloc<int32_t>((size_t) n_slots);
        m.slot_ref = dalloc<int32_t>((size_t) n_slots);
        m.miss_block = dalloc<int32_t>((size_t) n_slots);
        m.miss_slot = dalloc<int32_t>((size_t) n_slots);
        m.ctl = dalloc<int32_t>(16);
        m.n_slots = n_slots;
        m.n_blocks = n_blocks;
        k::kv_stream_reset(m, st);
    };
    init_map(m_ref);
    init_map(m_pf);

    uint8_t* d_scores = dalloc<uint8_t>((size_t) 4 * n_blocks);
    std::vector<int32_t> h_steps((size_t) 4 * k::kStepCount, 0);
    for (int t = 0; t < 4; ++t) k::qsa_step_fill(h_steps.data() + t * k::kStepCount, n_blocks * s.idx_block - 4 + t, s);
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up steps");

    // Run 6 consecutive resolve rounds (forcing CLOCK evictions & overlapping prefetches across rounds!).
    // Rounds 0..2 sync after prefetch_select so async NVMe prefetch is guaranteed active before resolve;
    // rounds 3..5 fire back-to-back without syncing to stress concurrent race & stale-prefetch handling.
    std::vector<int32_t> h_ids((size_t) 4 * cap, 0);
    int32_t* d_ids = dalloc<int32_t>(h_ids.size());
    d_ref.reset_counters();
    d_pf.reset_counters();
    for (int round = 0; round < 6; ++round) {
        for (float& x : h_q) x = nd(rng);
        ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up q round");
        // Fire async prefetch first on d_pf (without blocking CPU!), then run exact resolve on both!
        k::kv_disk_prefetch_select(m_pf.page_table, d_q, d_steps, 4, s, d_pf.prefetch_dev(0), d_scores, st, 512);
        if (round < 3) ck(cudaStreamSynchronize(st), "pf launch sync");
        // Build exact ids: <= 800 distinct blocks per round (< n_slots = 1536), rotating across [0, n_blocks)
        // so every round forces CLOCK evictions and mixes prefetched hits with residual unpredicted misses.
        for (int t = 0; t < 4; ++t) {
            std::set<int32_t> blks;
            const int base = (round * 613 + t * 53) % (int) n_blocks;
            for (int j = 0; j < 256; ++j) blks.insert((base + j * 3) % (int) n_blocks);
            int pos = 0;
            for (int32_t b : blks)
                for (int c = 0; c < s.idx_block && pos < (int) cap; ++c) h_ids[(size_t) t * cap + pos++] = b * (int) s.idx_block + c;
            h_steps[(size_t) t * k::kStepCount + k::kStepWidth] = pos;
        }
        ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up steps r");
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "up ids r");

        k::kv_stream_resolve_disk(m_ref, slots_ref.attn(m_ref.page_table), ring_ref.dev, d_ref.dev_for_layer(0), 0,
                                  d_ids, d_steps, 4, cap, s, st);
        k::kv_stream_resolve_disk(m_pf, slots_pf.attn(m_pf.page_table), ring_pf.dev, d_pf.dev_for_layer(0), 0,
                                  d_ids, d_steps, 4, cap, s, st);
        ck(cudaStreamSynchronize(st), "round sync");
    }
    d_pf.drain_prefetch();

    // Verify 100% byte-for-byte equality of every resident block in VRAM against ground-truth stage[b], plus CLOCK
    // bijection invariants (slot indices themselves depend on multi-CTA atomic claim order).
    const size_t blk_bytes = slots_pf.block_plane_bytes(s);
    const size_t slot_bytes = (size_t) n_slots * blk_bytes;
    std::vector<uint8_t> pk(slot_bytes), pv(slot_bytes), pks, pvs;
    ck(cudaMemcpy(pk.data(), slots_pf.k_bytes(), slot_bytes, cudaMemcpyDeviceToHost), "dl pk");
    ck(cudaMemcpy(pv.data(), slots_pf.v_bytes(), slot_bytes, cudaMemcpyDeviceToHost), "dl pv");
    if (blk_scale_bytes > 0) {
        pks.resize((size_t) n_slots * blk_scale_bytes);
        pvs.resize((size_t) n_slots * blk_scale_bytes);
        ck(cudaMemcpy(pks.data(), slots_pf.dev.k_scale, pks.size(), cudaMemcpyDeviceToHost), "dl pks");
        ck(cudaMemcpy(pvs.data(), slots_pf.dev.v_scale, pvs.size(), cudaMemcpyDeviceToHost), "dl pvs");
    }
    std::vector<int32_t> pt_p((size_t) n_blocks), sb_p((size_t) n_slots);
    ck(cudaMemcpy(pt_p.data(), m_pf.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "dl ptp");
    ck(cudaMemcpy(sb_p.data(), m_pf.slot_block, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "dl sbp");

    const k::KvStreamCounters sc_ref = k::kv_stream_counters(m_ref), sc_pf = k::kv_stream_counters(m_pf);
    bool kv_eq = true;
    bool map_eq = !sc_ref.overflow && !sc_pf.overflow;
    int resident_checked = 0;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int32_t sl = pt_p[(size_t) b];
        if (sl < -1 || sl >= n_slots) { map_eq = false; break; }
        if (sl < 0) continue;
        if (sb_p[(size_t) sl] != (int32_t) b) { map_eq = false; break; }
        ++resident_checked;
        if (std::memcmp(pk.data() + (size_t) sl * blk_bytes, h_k.data() + (size_t) b * blk_bytes, blk_bytes) != 0 ||
            std::memcmp(pv.data() + (size_t) sl * blk_bytes, h_v.data() + (size_t) b * blk_bytes, blk_bytes) != 0) {
            kv_eq = false;
            break;
        }
        if (blk_scale_bytes > 0 &&
            (std::memcmp(pks.data() + (size_t) sl * blk_scale_bytes, h_ks.data() + (size_t) b * blk_scale_bytes,
                         blk_scale_bytes) != 0 ||
             std::memcmp(pvs.data() + (size_t) sl * blk_scale_bytes, h_vs.data() + (size_t) b * blk_scale_bytes,
                         blk_scale_bytes) != 0)) {
            kv_eq = false;
            break;
        }
    }
    for (int64_t sl = 0; map_eq && sl < n_slots; ++sl) {
        if (sb_p[(size_t) sl] >= 0 && pt_p[(size_t) sb_p[(size_t) sl]] != (int32_t) sl) map_eq = false;
    }
    // Verify every block selected in the final round is currently resident.
    for (int t = 0; map_eq && t < 4; ++t) {
        const int w = h_steps[(size_t) t * k::kStepCount + k::kStepWidth];
        for (int i = 0; i < w; ++i) {
            const int32_t b = h_ids[(size_t) t * cap + i] / (int) s.idx_block;
            if (b < 0 || b >= n_blocks || pt_p[(size_t) b] < 0) { map_eq = false; break; }
        }
    }
    if (resident_checked == 0) kv_eq = false;
    const k::KvDiskCounters cr = d_ref.counters(), cp = d_pf.counters();
    const bool cnt_eq = (cr.disk_reads > 0) && (cr.disk_reads == cp.disk_reads) && (cp.prefetch_batches >= 3) &&
                        (cp.prefetch_hits > 0) && (k::wait_abort_code() == 0);
    std::printf("  e2e async prefetch + resolve (%s): kv_eq=%d map_eq=%d checked=%d reads=%llu/%llu pf_batches=%llu pf_hits=%llu %s\n",
                fmt == k::kKvInt8 ? "int8" : "fp16", (int) kv_eq, (int) map_eq, resident_checked,
                (unsigned long long) cp.disk_reads, (unsigned long long) cr.disk_reads,
                (unsigned long long) cp.prefetch_batches, (unsigned long long) cp.prefetch_hits,
                (kv_eq && map_eq && cnt_eq && !d_pf.has_error()) ? "ok" : "FAIL");
    if (!kv_eq || !map_eq || !cnt_eq || d_pf.has_error()) ++bad;

    auto free_map = [](k::KvStreamMap& m) {
        ck(cudaFree(m.page_table), "f"); ck(cudaFree(m.slot_block), "f"); ck(cudaFree(m.slot_stamp), "f");
        ck(cudaFree(m.slot_ref), "f"); ck(cudaFree(m.miss_block), "f"); ck(cudaFree(m.miss_slot), "f");
        ck(cudaFree(m.ctl), "f");
    };
    free_map(m_ref); free_map(m_pf);
    ck(cudaFree(d_pooled), "f"); ck(cudaFree(d_q), "f"); ck(cudaFree(d_scores), "f");
    ck(cudaFree(d_steps), "f"); ck(cudaFree(d_ids), "f");
    d_ref.release(); d_pf.release();
    stage.free_all(); slots_ref.free_all(); slots_pf.free_all(); ring_ref.free_all(); ring_pf.free_all();
    return bad;
}

void run_bench(cudaStream_t st, const std::string& dir, int iters) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_ctx = 524288;
    const int64_t max_blocks = max_ctx / s.idx_block;
    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, max_blocks, s, err, 256, 2048, k::kKvInt8)) {
        std::fprintf(stderr, "bench init failed: %s\n", err.c_str());
        std::exit(1);
    }
    kvtest::Pools ring;
    ring.alloc(256, s, true, 256, k::kKvInt8);
    if (!ring.register_layer(disk, 0, err)) std::exit(1);

    // Populate idx_q8p directly without writing 512 MB to disk, and expose a dummy flushed pointer for kernel timing.
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_pooled((size_t) max_blocks * kIdxDim);
    for (float& x : h_pooled) x = nd(rng);
    float* d_pooled = dalloc<float>(h_pooled.size());
    ck(cudaMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * 4, cudaMemcpyHostToDevice), "up pooled");
    k::KvDiskPrefetchDev pf = disk.prefetch_dev(0);
    k::kv_disk_idx_q8p_quantize_range(d_pooled, kIdxDim, pf, 0, max_blocks, st);

    int64_t* h_fl = nullptr;
    int64_t* d_fl = nullptr;
    kvtest::halloc_pair<int64_t>(1, &h_fl, &d_fl);
    pf.flushed_blocks = d_fl;
    k::KvDiskDoorbell *h_db = nullptr, *d_db = nullptr;
    kvtest::halloc_pair<k::KvDiskDoorbell>(1, &h_db, &d_db);
    h_db->failed = 1;   // skips host I/O submission while running 100% of GPU work (score_hist + thresh + collect)
    pf.doorbell = d_db;

    std::vector<int32_t> h_pt((size_t) max_blocks, -1);
    for (int64_t b = 0; b < 5120; ++b) h_pt[(size_t) b] = (int32_t) b;
    int32_t* d_pt = dalloc<int32_t>((size_t) max_blocks);
    ck(cudaMemcpy(d_pt, h_pt.data(), (size_t) max_blocks * 4, cudaMemcpyHostToDevice), "up pt");
    std::vector<float> h_q((size_t) 8 * kIdxQHeads * kIdxDim);
    for (float& x : h_q) x = nd(rng);
    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up q");
    int32_t* d_steps = dalloc<int32_t>((size_t) 8 * k::kStepCount);
    uint8_t* d_scores = dalloc<uint8_t>((size_t) 8 * max_blocks);
    const size_t flush_n = 256u << 20;
    char* flush = dalloc<char>(flush_n);

    std::printf("\n--- Cold-L2 kv_disk_prefetch_select microbench (%d iters) ---\n", iters);
    for (int64_t ctx : {65536, 131072, 262144, 524288}) {
        const int64_t nb = ctx / s.idx_block;
        *h_fl = nb;
        for (int nq : {1, 8}) {
            std::vector<int32_t> hs((size_t) nq * k::kStepCount, 0);
            for (int t = 0; t < nq; ++t) k::qsa_step_fill(hs.data() + t * k::kStepCount, ctx + t, s);
            ck(cudaMemcpy(d_steps, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice), "steps");
            // Warmup
            k::kv_disk_prefetch_select(d_pt, d_q, d_steps, nq, s, pf, d_scores, st, 512);
            ck(cudaStreamSynchronize(st), "warm");
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
            double sum_ms = 0.0;
            for (int it = 0; it < iters; ++it) {
                ck(cudaMemsetAsync(flush, it & 0xFF, flush_n, st), "flush");
                ck(cudaEventRecord(e0, st), "r0");
                k::kv_disk_prefetch_select(d_pt, d_q, d_steps, nq, s, pf, d_scores, st, 512);
                ck(cudaEventRecord(e1, st), "r1");
                ck(cudaEventSynchronize(e1), "es");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "et");
                sum_ms += ms;
            }
            ck(cudaEventDestroy(e0), "d0"); ck(cudaEventDestroy(e1), "d1");
            const double us = (sum_ms / iters) * 1000.0;
            const double bytes = (double) nb * (128.0 + 2.0 + 4.0 + (double) nq * 2.0);
            std::printf("  ctx=%6lld nq=%d | %6.1f us/call | %.1f GB/s (%.2f MB)\n",
                        (long long) ctx, nq, us, bytes / (us * 1e3), bytes / 1e6);
        }
    }
    cudaFreeHost(h_fl); cudaFreeHost(h_db);
    ck(cudaFree(d_pooled), "f"); ck(cudaFree(d_pt), "f"); ck(cudaFree(d_q), "f");
    ck(cudaFree(d_steps), "f"); ck(cudaFree(d_scores), "f"); ck(cudaFree(flush), "f");
    disk.release();
    ring.free_all();

    // Cold-L2 multi-slot BF16 Tensor Core selector microbench (4 slots x 8 rows = 32 rows).
    constexpr int n_own = 4, rps = 8, nr = n_own * rps;
    const int64_t ms_max_blocks = 131072 / s.idx_block;
    k::KvDiskBacking mdisk;
    if (!mdisk.init(dir, 1, ms_max_blocks, s, err, 256, 4096, k::kKvInt8, n_own)) std::exit(1);
    float* mp[n_own] = {};
    int32_t* mpt[n_own] = {};
    std::vector<k::QsaSegSlot> msl(n_own);
    std::vector<k::QsaSeg> mseg(nr, k::QsaSeg{-1, 0, 0, 0});
    std::vector<float> hp((size_t) ms_max_blocks * kIdxDim);
    for (float& x : hp) x = nd(rng);
    std::vector<int32_t> hpt((size_t) ms_max_blocks, -1);
    for (int64_t b = 0; b < 4096; ++b) hpt[(size_t) b] = (int32_t) b;
    for (int o = 0; o < n_own; ++o) {
        mp[o] = dalloc<float>(hp.size());
        ck(cudaMemcpy(mp[o], hp.data(), hp.size() * 4, cudaMemcpyHostToDevice), "up mp");
        mpt[o] = dalloc<int32_t>(hpt.size());
        ck(cudaMemcpy(mpt[o], hpt.data(), hpt.size() * 4, cudaMemcpyHostToDevice), "up mpt");
        msl[o] = k::QsaSegSlot{}; msl[o].page_table = mpt[o]; msl[o].pooled = mp[o]; msl[o].pooled_stride = kIdxDim;
        mseg[o] = k::QsaSeg{o, o * rps, rps, 0};
    }
    k::QsaSegSlot* d_msl = dalloc<k::QsaSegSlot>(n_own);
    k::QsaSeg* d_mseg = dalloc<k::QsaSeg>(nr);
    ck(cudaMemcpy(d_msl, msl.data(), msl.size() * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "up msl");
    ck(cudaMemcpy(d_mseg, mseg.data(), mseg.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "up mseg");
    std::vector<float> mq((size_t) nr * kIdxQHeads * kIdxDim);
    for (float& x : mq) x = nd(rng);
    float* d_mq = dalloc<float>(mq.size());
    ck(cudaMemcpy(d_mq, mq.data(), mq.size() * 4, cudaMemcpyHostToDevice), "up mq");
    int32_t* d_msteps = dalloc<int32_t>((size_t) nr * k::kStepCount);
    uint8_t* d_mscores = dalloc<uint8_t>((size_t) nr * ms_max_blocks);
    char* mflush = dalloc<char>(flush_n);
    int64_t *hmfl = nullptr, *dmfl = nullptr;
    kvtest::halloc_pair<int64_t>(n_own, &hmfl, &dmfl);
    k::KvDiskDoorbell *hmdb = nullptr, *dmdb = nullptr;
    kvtest::halloc_pair<k::KvDiskDoorbell>(1, &hmdb, &dmdb);
    hmdb->failed = 1;
    k::KvDiskPrefetchDev mpf = mdisk.prefetch_dev_batch(0);
    mpf.flushed_blocks = dmfl;
    mpf.doorbell = dmdb;
    k::QsaSegTable mtab{d_msl, d_mseg, d_mseg, nr, nr};
    std::printf("\n--- Cold-L2 kv_disk_prefetch_select_seg microbench (%d iters, 4x8=32 rows) ---\n", iters);
    for (int64_t ctx : {32768, 65536, 131072}) {
        const int64_t nb = ctx / s.idx_block;
        for (int o = 0; o < n_own; ++o) hmfl[o] = nb;
        std::vector<int32_t> hs((size_t) nr * k::kStepCount, 0);
        for (int r = 0; r < nr; ++r) k::qsa_step_fill(hs.data() + r * k::kStepCount, ctx + (r % rps), s);
        ck(cudaMemcpy(d_msteps, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice), "msteps");
        k::kv_disk_prefetch_select_seg(mtab, d_mq, d_msteps, nr, s, mpf, d_mscores, st, 512);
        ck(cudaStreamSynchronize(st), "mwarm");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
        double sum_ms = 0.0;
        for (int it = 0; it < iters; ++it) {
            ck(cudaMemsetAsync(mflush, it & 0xFF, flush_n, st), "mflush");
            ck(cudaEventRecord(e0, st), "mr0");
            k::kv_disk_prefetch_select_seg(mtab, d_mq, d_msteps, nr, s, mpf, d_mscores, st, 512);
            ck(cudaEventRecord(e1, st), "mr1");
            ck(cudaEventSynchronize(e1), "mes");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "met");
            sum_ms += ms;
        }
        ck(cudaEventDestroy(e0), "md0"); ck(cudaEventDestroy(e1), "md1");
        const double us = (sum_ms / iters) * 1000.0;
        const double bytes = (double) n_own * (double) nb * (512.0 + 4.0 + (double) rps * 2.0);
        std::printf("  ctx/slot=%6lld (4x8) | %6.1f us/call | %.1f GB/s (%.2f MB)\n",
                    (long long) ctx, us, bytes / (us * 1e3), bytes / 1e6);
    }
    cudaFreeHost(hmfl); cudaFreeHost(hmdb);
    for (int o = 0; o < n_own; ++o) { ck(cudaFree(mp[o]), "f"); ck(cudaFree(mpt[o]), "f"); }
    ck(cudaFree(d_msl), "f"); ck(cudaFree(d_mseg), "f"); ck(cudaFree(d_mq), "f");
    ck(cudaFree(d_msteps), "f"); ck(cudaFree(d_mscores), "f"); ck(cudaFree(mflush), "f");
    mdisk.release();
}

// Multi-slot BF16 Tensor Core selector parity against CPU FP64 reference, segment/width invariance, and padded segs.
int test_seg_bf16_selector_parity(cudaStream_t st, const std::string& dir) {
    int bad = 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int n_owners = 4;
    constexpr int rows_per_seg = 8;
    constexpr int n_rows = n_owners * rows_per_seg;
    const int64_t n_blocks = 4096;
    const int64_t flushed[n_owners] = {3100, 2400, 3800, 1900};

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, n_blocks, s, err, 256, 4096, k::kKvInt8, n_owners)) {
        std::fprintf(stderr, "seg parity init failed: %s\n", err.c_str());
        return 1;
    }
    kvtest::Pools rings[n_owners], stage;
    stage.alloc(n_blocks, s, false, 0, k::kKvInt8);
    for (int o = 0; o < n_owners; ++o) {
        rings[o].alloc(256, s, true, 256, k::kKvInt8);
        if (!rings[o].register_layer(disk, o, err) ||
            !disk.flush_from_stage(o, stage.attn(nullptr), 0, flushed[o], st, err)) {
            std::fprintf(stderr, "seg parity reg/flush failed: %s\n", err.c_str());
            return 1;
        }
    }
    const k::KvDiskBytes planned = k::kv_disk_bytes(s, 1, n_blocks, 4096, k::kKvInt8, n_owners);
    const k::KvDiskBytes actual = disk.actual_bytes();
    if (planned.pinned != actual.pinned || planned.pageable != actual.pageable || planned.vram != actual.vram) {
        std::fprintf(stderr, "kv_disk_bytes multi-slot mismatch: plan=(%llu,%llu,%llu) actual=(%llu,%llu,%llu)\n",
                     (unsigned long long) planned.pinned, (unsigned long long) planned.pageable,
                     (unsigned long long) planned.vram, (unsigned long long) actual.pinned,
                     (unsigned long long) actual.pageable, (unsigned long long) actual.vram);
        ++bad;
    }

    // Small integer operands (-7..+7) are exact in BF16 so CPU FP64 matches MMA score bins bit-for-bit.
    std::mt19937 rng(7331u);
    std::vector<float> h_pooled[n_owners];
    float* d_pooled[n_owners] = {};
    int32_t* d_pt[n_owners] = {};
    std::vector<k::QsaSegSlot> h_slots(n_owners);
    for (int o = 0; o < n_owners; ++o) {
        h_pooled[o].resize((size_t) n_blocks * kIdxDim);
        for (float& x : h_pooled[o]) x = (float) ((int) (rng() % 15) - 7);
        d_pooled[o] = dalloc<float>(h_pooled[o].size());
        ck(cudaMemcpy(d_pooled[o], h_pooled[o].data(), h_pooled[o].size() * 4, cudaMemcpyHostToDevice), "up pool");
        std::vector<int32_t> h_pt((size_t) n_blocks, -1);
        for (int64_t b = 0; b < 256; ++b) h_pt[(size_t) b] = (int32_t) b;
        d_pt[o] = dalloc<int32_t>((size_t) n_blocks);
        ck(cudaMemcpy(d_pt[o], h_pt.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "up pt");
        h_slots[o] = k::QsaSegSlot{};
        h_slots[o].page_table = d_pt[o];
        h_slots[o].pooled = d_pooled[o];
        h_slots[o].pooled_stride = kIdxDim;
    }

    std::vector<float> h_q((size_t) n_rows * kIdxQHeads * kIdxDim);
    for (float& x : h_q) x = (float) ((int) (rng() % 15) - 7);
    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up q");

    std::vector<int32_t> h_steps((size_t) n_rows * k::kStepCount, 0);
    std::vector<k::QsaSeg> h_segs(n_rows, k::QsaSeg{-1, 0, 0, 0});
    for (int o = 0; o < n_owners; ++o) {
        h_segs[o] = k::QsaSeg{o, o * rows_per_seg, rows_per_seg, 0};
        for (int r = 0; r < rows_per_seg; ++r) {
            const int row = o * rows_per_seg + r;
            k::qsa_step_fill(h_steps.data() + row * k::kStepCount, (flushed[o] + 10) * s.idx_block + r, s);
        }
    }
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up steps");
    k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(n_owners);
    k::QsaSeg* d_segs = dalloc<k::QsaSeg>(n_rows);
    ck(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "up slots");
    ck(cudaMemcpy(d_segs, h_segs.data(), h_segs.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "up segs");

    uint8_t* d_scores = dalloc<uint8_t>((size_t) n_rows * n_blocks);
    ck(cudaMemset(d_scores, 0, (size_t) n_rows * n_blocks), "z scores");
    k::QsaSegTable seg_tab{d_slots, d_segs, d_segs, n_rows, n_rows};
    k::kv_disk_prefetch_select_seg(seg_tab, d_q, d_steps, n_rows, s, disk.prefetch_dev_batch(0), d_scores, st, 512);
    ck(cudaStreamSynchronize(st), "seg pf sync");
    disk.drain_prefetch();

    std::vector<uint8_t> h_bins((size_t) n_rows * n_blocks);
    ck(cudaMemcpy(h_bins.data(), d_scores, h_bins.size(), cudaMemcpyDeviceToHost), "dl bins");
    int bin_diffs = 0;
    for (int o = 0; o < n_owners; ++o) {
        for (int r = 0; r < rows_per_seg; ++r) {
            const int row = o * rows_per_seg + r;
            for (int64_t b = 0; b < flushed[o]; ++b) {
                double sc = 0.0;
                for (int h = 0; h < kIdxQHeads; ++h) {
                    double dot = 0.0;
                    for (int i = 0; i < kIdxDim; ++i)
                        dot += (double) h_pooled[o][(size_t) b * kIdxDim + i] *
                               (double) h_q[((size_t) row * kIdxQHeads + h) * kIdxDim + i];
                    if (dot > 0.0) sc += dot;
                }
                if ((int) h_bins[(size_t) row * n_blocks + b] != cpu_pf_score_bin((float) sc)) ++bin_diffs;
            }
        }
    }
    std::printf("  seg BF16 MMA score-bin parity vs CPU double (4x8x4096): diffs=%d %s\n", bin_diffs,
                bin_diffs == 0 ? "ok" : "FAIL");
    if (bin_diffs != 0) ++bad;

    // Segment/width invariance with Gaussian FP32 inputs: owner 2 row 5 in 32-row batch == solo 1-row segment!
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int o = 0; o < n_owners; ++o) {
        for (float& x : h_pooled[o]) x = nd(rng);
        ck(cudaMemcpy(d_pooled[o], h_pooled[o].data(), h_pooled[o].size() * 4, cudaMemcpyHostToDevice), "up gpool");
    }
    for (float& x : h_q) x = nd(rng);
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up gq");
    k::kv_disk_prefetch_select_seg(seg_tab, d_q, d_steps, n_rows, s, disk.prefetch_dev_batch(0), d_scores, st, 512);
    ck(cudaStreamSynchronize(st), "seg gsync");
    ck(cudaMemcpy(h_bins.data(), d_scores, h_bins.size(), cudaMemcpyDeviceToHost), "dl gbins");

    const int target_owner = 2, target_row = target_owner * rows_per_seg + 5;
    k::QsaSeg solo_seg{target_owner, 0, 1, 0};
    ck(cudaMemcpy(d_segs, &solo_seg, sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "up sseg");
    ck(cudaMemcpy(d_q, h_q.data() + (size_t) target_row * kIdxQHeads * kIdxDim, kIdxQHeads * kIdxDim * 4,
                  cudaMemcpyHostToDevice), "up sq");
    ck(cudaMemcpy(d_steps, h_steps.data() + (size_t) target_row * k::kStepCount, k::kStepCount * 4,
                  cudaMemcpyHostToDevice), "up sstep");
    k::QsaSegTable solo_tab{d_slots, d_segs, d_segs, 1, 1};
    k::kv_disk_prefetch_select_seg(solo_tab, d_q, d_steps, 1, s, disk.prefetch_dev_batch(0), d_scores, st, 512);
    ck(cudaStreamSynchronize(st), "solo gsync");
    disk.drain_prefetch();
    std::vector<uint8_t> got_solo((size_t) n_blocks);
    ck(cudaMemcpy(got_solo.data(), d_scores, (size_t) n_blocks, cudaMemcpyDeviceToHost), "dl solo");
    int inv_diffs = 0;
    for (int64_t b = 0; b < flushed[target_owner]; ++b)
        if (got_solo[(size_t) b] != h_bins[(size_t) target_row * n_blocks + b]) ++inv_diffs;
    std::printf("  seg width/pos invariance (1x1 vs 4x8 row=%d): diffs=%d %s\n", target_row, inv_diffs,
                inv_diffs == 0 ? "ok" : "FAIL");
    if (inv_diffs != 0 || disk.has_error()) ++bad;

    for (int o = 0; o < n_owners; ++o) {
        ck(cudaFree(d_pooled[o]), "f"); ck(cudaFree(d_pt[o]), "f");
        rings[o].free_all();
    }
    ck(cudaFree(d_q), "f"); ck(cudaFree(d_steps), "f"); ck(cudaFree(d_slots), "f");
    ck(cudaFree(d_segs), "f"); ck(cudaFree(d_scores), "f");
    disk.release();
    stage.free_all();
    return bad;
}

// End-to-end 4-slot async multi-owner prefetch + kv_stream_resolve_shared_disk_seg byte-exactness against ground truth.
int test_e2e_multislot_prefetch_resolve_parity(cudaStream_t st, const std::string& dir, int fmt) {
    k::wait_abort_clear();
    int bad = 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int n_owners = 4, rows_per_seg = 4, n_rows = n_owners * rows_per_seg;
    const int64_t n_blocks = 2048, n_slots = 2048, ring_blocks = 256;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    kvtest::Pools stages[n_owners], slots_pf, r_pf[n_owners];
    slots_pf.alloc(n_slots, s, false, 0, fmt);
    std::mt19937 rng(fmt == k::kKvInt8 ? 5501u : 5602u);

    k::KvDiskBacking d_pf;
    std::string err;
    if (!d_pf.init(dir, 1, n_blocks, s, err, ring_blocks, 4096, fmt, n_owners)) {
        std::fprintf(stderr, "e2e ms init failed: %s\n", err.c_str());
        return 1;
    }

    const size_t blk_bytes = slots_pf.block_plane_bytes(s);
    const size_t blk_sc_bytes =
        fmt == k::kKvInt8 ? (size_t) (s.n_head_kv * s.page_size * (s.head_dim / k::KV_Q8_GROUP) * 2) : 0;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_pooled[n_owners];
    float* d_pooled[n_owners] = {};
    std::vector<uint8_t> sk[n_owners], sv[n_owners], sks[n_owners], svs[n_owners];
    for (int o = 0; o < n_owners; ++o) {
        stages[o].alloc(n_blocks, s, false, 0, fmt);
        r_pf[o].alloc(ring_blocks, s, true, ring_blocks, fmt);
        sk[o].resize((size_t) n_blocks * blk_bytes); sv[o].resize((size_t) n_blocks * blk_bytes);
        for (size_t i = 0; i < sk[o].size(); ++i) { sk[o][i] = (uint8_t) (rng() & 0xFF); sv[o][i] = (uint8_t) (rng() & 0xFF); }
        ck(cudaMemcpy(stages[o].k_bytes(), sk[o].data(), sk[o].size(), cudaMemcpyHostToDevice), "up k");
        ck(cudaMemcpy(stages[o].v_bytes(), sv[o].data(), sv[o].size(), cudaMemcpyHostToDevice), "up v");
        if (blk_sc_bytes > 0) {
            sks[o].resize((size_t) n_blocks * blk_sc_bytes); svs[o].resize((size_t) n_blocks * blk_sc_bytes);
            for (size_t i = 0; i < sks[o].size(); ++i) { sks[o][i] = (uint8_t) ((rng() % 200) + 1); svs[o][i] = (uint8_t) ((rng() % 200) + 1); }
            ck(cudaMemcpy(stages[o].dev.k_scale, sks[o].data(), sks[o].size(), cudaMemcpyHostToDevice), "up ks");
            ck(cudaMemcpy(stages[o].dev.v_scale, svs[o].data(), svs[o].size(), cudaMemcpyHostToDevice), "up vs");
        }
        if (!r_pf[o].register_layer(d_pf, o, err) || !d_pf.flush_from_stage(o, stages[o].attn(nullptr), 0, n_blocks, st, err)) {
            std::fprintf(stderr, "e2e ms reg/flush failed: %s\n", err.c_str());
            return 1;
        }
        h_pooled[o].resize((size_t) n_blocks * kIdxDim);
        for (float& x : h_pooled[o]) x = nd(rng);
        d_pooled[o] = dalloc<float>(h_pooled[o].size());
        ck(cudaMemcpy(d_pooled[o], h_pooled[o].data(), h_pooled[o].size() * 4, cudaMemcpyHostToDevice), "up mp");
    }

    k::KvSharedMap m_pf{};
    m_pf.page_tables = dalloc<int32_t*>(n_owners);
    m_pf.slot_owner = dalloc<int32_t>((size_t) n_slots); m_pf.slot_block = dalloc<int32_t>((size_t) n_slots);
    m_pf.slot_stamp = dalloc<int32_t>((size_t) n_slots); m_pf.slot_ref = dalloc<int32_t>((size_t) n_slots);
    m_pf.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m_pf.miss_owner = dalloc<int32_t>((size_t) n_slots); m_pf.miss_block = dalloc<int32_t>((size_t) n_slots);
    m_pf.miss_slot = dalloc<int32_t>((size_t) n_slots);
    m_pf.n_blocks = n_blocks; m_pf.n_slots = n_slots; m_pf.n_owners = n_owners;
    std::vector<int32_t*> pts_pf(n_owners);
    std::vector<k::QsaSegSlot> hs_pf(n_owners);
    std::vector<k::QsaSeg> h_segs(n_rows, k::QsaSeg{-1, 0, 0, 0});
    for (int o = 0; o < n_owners; ++o) {
        pts_pf[o] = dalloc<int32_t>((size_t) n_blocks);
        if (!k::kv_shared_bind_owner(m_pf, o, pts_pf[o], st)) std::exit(1);
        h_segs[o] = k::QsaSeg{o, o * rows_per_seg, rows_per_seg, 0};
        k::QsaSegSlot& sl = hs_pf[o];
        sl = k::QsaSegSlot{};
        sl.k_pool = slots_pf.dev.k_pool; sl.v_pool = slots_pf.dev.v_pool;
        sl.k_q = slots_pf.dev.k_q; sl.v_q = slots_pf.dev.v_q;
        sl.k_scale = slots_pf.dev.k_scale; sl.v_scale = slots_pf.dev.v_scale;
        sl.page_table = pts_pf[o]; sl.host = r_pf[o].dev;
        sl.pooled = d_pooled[o]; sl.pooled_stride = kIdxDim;
    }
    if (!k::kv_shared_reset_all(m_pf, st)) std::exit(1);
    k::QsaSegSlot* ds_pf = dalloc<k::QsaSegSlot>(n_owners);
    k::QsaSeg* d_segs = dalloc<k::QsaSeg>(n_rows);
    ck(cudaMemcpy(ds_pf, hs_pf.data(), hs_pf.size() * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "up spf");
    ck(cudaMemcpy(d_segs, h_segs.data(), h_segs.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "up segs");

    std::vector<float> h_q((size_t) n_rows * kIdxQHeads * kIdxDim);
    float* d_q = dalloc<float>(h_q.size());
    std::vector<int32_t> h_steps((size_t) n_rows * k::kStepCount, 0);
    for (int r = 0; r < n_rows; ++r) k::qsa_step_fill(h_steps.data() + r * k::kStepCount, n_blocks * s.idx_block - 4 + (r % 4), s);
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up steps");
    uint8_t* d_scores = dalloc<uint8_t>((size_t) n_rows * n_blocks);
    std::vector<int32_t> h_ids((size_t) n_rows * cap, 0);
    int32_t* d_ids = dalloc<int32_t>(h_ids.size());

    d_pf.reset_counters();
    k::QsaSegTable tpf{ds_pf, d_segs, d_segs, n_rows, n_rows};
    for (int round = 0; round < 6; ++round) {
        for (float& x : h_q) x = nd(rng);
        ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "up q rnd");
        k::kv_disk_prefetch_select_seg(tpf, d_q, d_steps, n_rows, s, d_pf.prefetch_dev_batch(0), d_scores, st, 320);
        if (round < 3) ck(cudaStreamSynchronize(st), "pf sync");
        for (int o = 0; o < n_owners; ++o) {
            std::vector<std::pair<float, int32_t>> sc((size_t) n_blocks);
            for (int64_t b = 0; b < n_blocks; ++b) {
                float sum = 0.0f;
                for (int h = 0; h < kIdxQHeads; ++h) {
                    float dot = 0.0f;
                    for (int i = 0; i < kIdxDim; ++i)
                        dot += h_pooled[o][(size_t) b * kIdxDim + i] * h_q[((size_t) (o * rows_per_seg) * kIdxQHeads + h) * kIdxDim + i];
                    if (dot > 0.0f) sum += dot;
                }
                sc[(size_t) b] = {sum, (int32_t) b};
            }
            std::partial_sort(sc.begin(), sc.begin() + 200, sc.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int r = 0; r < rows_per_seg; ++r) {
                std::set<int32_t> blks;
                for (int j = 0; j < 200; ++j) blks.insert(sc[(size_t) j].second);
                for (int j = 0; j < 40; ++j) blks.insert((int32_t) (rng() % n_blocks));
                const int row = o * rows_per_seg + r;
                int pos = 0;
                for (int32_t b : blks)
                    for (int c = 0; c < s.page_size && pos < (int) cap; ++c)
                        h_ids[(size_t) row * cap + (size_t) pos++] = b * (int) s.page_size + c;
                h_steps[(size_t) row * k::kStepCount + k::kStepWidth] = pos;
            }
        }
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "up ids");
        ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up st");
        k::kv_stream_resolve_shared_disk_seg(m_pf, tpf, d_pf.dev_for_batch(0), 0, d_ids, d_steps, cap, s, st);
        ck(cudaStreamSynchronize(st), "rnd sync");
    }
    d_pf.drain_prefetch();

    const size_t pool_bytes = (size_t) n_slots * blk_bytes;
    std::vector<uint8_t> kp(pool_bytes), vp(pool_bytes), ksp, vsp;
    ck(cudaMemcpy(kp.data(), slots_pf.k_bytes(), pool_bytes, cudaMemcpyDeviceToHost), "dl kp");
    ck(cudaMemcpy(vp.data(), slots_pf.v_bytes(), pool_bytes, cudaMemcpyDeviceToHost), "dl vp");
    if (blk_sc_bytes > 0) {
        const size_t sb = (size_t) n_slots * blk_sc_bytes;
        ksp.resize(sb); vsp.resize(sb);
        ck(cudaMemcpy(ksp.data(), slots_pf.dev.k_scale, sb, cudaMemcpyDeviceToHost), "dl ksp");
        ck(cudaMemcpy(vsp.data(), slots_pf.dev.v_scale, sb, cudaMemcpyDeviceToHost), "dl vsp");
    }
    std::vector<int32_t> sop((size_t) n_slots), sbp((size_t) n_slots);
    ck(cudaMemcpy(sop.data(), m_pf.slot_owner, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "dl sop");
    ck(cudaMemcpy(sbp.data(), m_pf.slot_block, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "dl sbp");
    std::vector<std::vector<int32_t>> h_pt_pf(n_owners, std::vector<int32_t>((size_t) n_blocks, -1));
    for (int o = 0; o < n_owners; ++o)
        ck(cudaMemcpy(h_pt_pf[o].data(), pts_pf[o], (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "dl pt");

    bool kv_eq = !d_pf.has_error() && k::wait_abort_code() == 0, map_eq = true;
    int checked_slots = 0;
    for (int64_t sl = 0; sl < n_slots; ++sl) {
        const int o = sop[(size_t) sl], b = sbp[(size_t) sl];
        if (o < 0) continue;
        ++checked_slots;
        if (o >= n_owners || b < 0 || b >= n_blocks || h_pt_pf[o][(size_t) b] != (int32_t) sl) { map_eq = false; continue; }
        if (std::memcmp(kp.data() + (size_t) sl * blk_bytes, sk[o].data() + (size_t) b * blk_bytes, blk_bytes) != 0 ||
            std::memcmp(vp.data() + (size_t) sl * blk_bytes, sv[o].data() + (size_t) b * blk_bytes, blk_bytes) != 0)
            kv_eq = false;
        if (blk_sc_bytes > 0 &&
            (std::memcmp(ksp.data() + (size_t) sl * blk_sc_bytes, sks[o].data() + (size_t) b * blk_sc_bytes, blk_sc_bytes) != 0 ||
             std::memcmp(vsp.data() + (size_t) sl * blk_sc_bytes, svs[o].data() + (size_t) b * blk_sc_bytes, blk_sc_bytes) != 0))
            kv_eq = false;
    }
    for (int o = 0; o < n_owners; ++o)
        for (int r = 0; r < rows_per_seg; ++r) {
            const int row = o * rows_per_seg + r, w = h_steps[(size_t) row * k::kStepCount + k::kStepWidth];
            for (int j = 0; j < w; j += (int) s.page_size)
                if (h_pt_pf[o][(size_t) (h_ids[(size_t) row * cap + (size_t) j] / (int) s.page_size)] < 0) map_eq = false;
        }
    const k::KvDiskCounters cp = d_pf.counters();
    const bool ok = kv_eq && map_eq && checked_slots == n_slots && cp.prefetch_batches == 6 && cp.prefetch_hits > 0;
    std::printf("  e2e 4-slot async prefetch + shared resolve (%s): kv_eq=%d map_eq=%d checked=%d reads=%llu pf_batches=%llu pf_hits=%llu %s\n",
                fmt == k::kKvInt8 ? "int8" : "fp16", (int) kv_eq, (int) map_eq, checked_slots,
                (unsigned long long) cp.disk_reads, (unsigned long long) cp.prefetch_batches,
                (unsigned long long) cp.prefetch_hits, ok ? "ok" : "FAIL");
    if (!ok) ++bad;

    for (int32_t* p : pts_pf) ck(cudaFree(p), "f");
    ck(cudaFree(m_pf.page_tables), "f"); ck(cudaFree(m_pf.slot_owner), "f"); ck(cudaFree(m_pf.slot_block), "f");
    ck(cudaFree(m_pf.slot_stamp), "f"); ck(cudaFree(m_pf.slot_ref), "f"); ck(cudaFree(m_pf.ctl), "f");
    ck(cudaFree(m_pf.miss_owner), "f"); ck(cudaFree(m_pf.miss_block), "f"); ck(cudaFree(m_pf.miss_slot), "f");
    ck(cudaFree(ds_pf), "f"); ck(cudaFree(d_segs), "f");
    ck(cudaFree(d_q), "f"); ck(cudaFree(d_steps), "f"); ck(cudaFree(d_scores), "f"); ck(cudaFree(d_ids), "f");
    d_pf.release(); slots_pf.free_all();
    for (int o = 0; o < n_owners; ++o) { ck(cudaFree(d_pooled[o]), "f"); stages[o].free_all(); r_pf[o].free_all(); }
    return bad;
}

// High-concurrency regression test: C=64 fair-share (0 starved slots when active > pf_cap/256) + C=32x8=256 rows.
int test_high_c_fair_cap_and_256_rows(cudaStream_t st, const std::string& dir) {
    int bad = 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int n_owners = 64;
    const int64_t n_blocks = 512, flushed = 480;
    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, n_blocks, s, err, 64, 4096, k::kKvInt8, n_owners)) return 1;
    kvtest::Pools stage;
    stage.alloc(n_blocks, s, false, 0, k::kKvInt8);
    std::vector<kvtest::Pools> rings(n_owners);
    for (int o = 0; o < n_owners; ++o) {
        rings[o].alloc(64, s, true, 64, k::kKvInt8);
        if (!rings[o].register_layer(disk, o, err) || !disk.flush_from_stage(o, stage.attn(nullptr), 0, flushed, st, err)) return 1;
    }
    const k::KvDiskBytes plan = k::kv_disk_bytes(s, 1, n_blocks, 4096, k::kKvInt8, n_owners), act = disk.actual_bytes();
    if (plan.pinned != act.pinned || plan.pageable != act.pageable || plan.vram != act.vram) ++bad;
    std::vector<float> hp((size_t) n_blocks * kIdxDim, 1.0f), hq((size_t) 256 * kIdxQHeads * kIdxDim, 1.0f);
    std::vector<int32_t> hpt((size_t) n_blocks, -1), hst((size_t) 256 * k::kStepCount, 0);
    for (int r = 0; r < 256; ++r) k::qsa_step_fill(hst.data() + r * k::kStepCount, (flushed + 8) * s.idx_block, s);
    float *dp = dalloc<float>(hp.size()), *dq = dalloc<float>(hq.size());
    int32_t *dpt = dalloc<int32_t>(hpt.size()), *dst = dalloc<int32_t>(hst.size());
    uint8_t* dsc = dalloc<uint8_t>((size_t) 256 * n_blocks);
    ck(cudaMemcpy(dp, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice), "hp"); ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "hq");
    ck(cudaMemcpy(dpt, hpt.data(), hpt.size() * 4, cudaMemcpyHostToDevice), "hpt"); ck(cudaMemcpy(dst, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "hst");
    std::vector<k::QsaSegSlot> hsl(n_owners);
    std::vector<k::QsaSeg> hsg(n_owners);
    for (int o = 0; o < n_owners; ++o) { hsl[o].page_table = dpt; hsl[o].pooled = dp; hsl[o].pooled_stride = kIdxDim; hsg[o] = k::QsaSeg{o, o, 1, 0}; }
    k::QsaSegSlot* dsl = dalloc<k::QsaSegSlot>(n_owners); k::QsaSeg* dsg = dalloc<k::QsaSeg>(n_owners);
    ck(cudaMemcpy(dsl, hsl.data(), hsl.size() * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "hsl");
    ck(cudaMemcpy(dsg, hsg.data(), hsg.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "hsg64");
    const k::KvDiskPrefetchDev pf = disk.prefetch_dev_batch(0);
    k::kv_disk_prefetch_select_seg(k::QsaSegTable{dsl, dsg, dsg, 64, 64}, dq, dst, 64, s, pf, dsc, st, 256);
    ck(cudaStreamSynchronize(st), "c64"); disk.drain_prefetch();
    uint32_t cnt64 = 0, cnt256 = 0;
    ck(cudaMemcpy(&cnt64, (const void*) &pf.doorbell->pf_count, 4, cudaMemcpyDeviceToHost), "cnt64");
    std::vector<int32_t> owners64(cnt64);
    if (cnt64 > 0) ck(cudaMemcpy(owners64.data(), pf.pf_owners, cnt64 * 4, cudaMemcpyDeviceToHost), "own64");
    std::set<int32_t> uniq64(owners64.begin(), owners64.end());
    for (int o = 0; o < 32; ++o) hsg[o] = k::QsaSeg{o, o * 8, 8, 0};
    ck(cudaMemcpy(dsg, hsg.data(), 32 * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "hsg32");
    k::kv_disk_prefetch_select_seg(k::QsaSegTable{dsl, dsg, dsg, 256, 32}, dq, dst, 256, s, pf, dsc, st, 256);
    ck(cudaStreamSynchronize(st), "c32x8"); disk.drain_prefetch();
    ck(cudaMemcpy(&cnt256, (const void*) &pf.doorbell->pf_count, 4, cudaMemcpyDeviceToHost), "cnt256");
    const bool ok = (uniq64.size() == 64 && cnt64 == 4096 && cnt256 > 0 && !disk.has_error());
    std::printf("  high-C scaling (C=64x1 fair owners=%zu/64 cnt=%u; C=32x8=256 cnt=%u): %s\n", uniq64.size(), cnt64, cnt256, ok ? "ok" : "FAIL");
    if (!ok) ++bad;
    for (void* p : {(void*) dp, (void*) dq, (void*) dpt, (void*) dst, (void*) dsc, (void*) dsl, (void*) dsg}) ck(cudaFree(p), "f");
    disk.release(); stage.free_all(); for (auto& r : rings) r.free_all();
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    int iters = 30;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--selftest") == 0) do_bench = false;
        else iters = std::max(1, std::atoi(argv[i]));
    }
    const auto dir = std::filesystem::temp_directory_path() / "basalt_kv_disk_prefetch_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    int bad = 0;
    bad += test_quantize_and_selector_parity(st, dir.string());
    bad += test_e2e_prefetch_resolve_parity(st, dir.string(), k::kKvInt8);
    bad += test_e2e_prefetch_resolve_parity(st, dir.string(), k::kKvF16);
    bad += test_seg_bf16_selector_parity(st, dir.string());
    bad += test_e2e_multislot_prefetch_resolve_parity(st, dir.string(), k::kKvInt8);
    bad += test_e2e_multislot_prefetch_resolve_parity(st, dir.string(), k::kKvF16);
    bad += test_high_c_fair_cap_and_256_rows(st, dir.string());
    if (do_bench) run_bench(st, dir.string(), iters);
    ck(cudaStreamDestroy(st), "destroy");
    std::filesystem::remove_all(dir, ec);
    std::printf("kv_disk_prefetch_test: %s\n", bad == 0 ? "OK" : "FAIL");
    return bad == 0 ? 0 : 1;
}
