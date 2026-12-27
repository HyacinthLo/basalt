// tests/models/qwen4exp/kernels/kv_stream_warm_seed_test.cpp - parity, CLOCK invariants, e2e disk & microbench.
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream_shared.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "kv_disk_test_util.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

using kvtest::ck;
using kvtest::dalloc;

struct RawPools {
    int fmt = k::kKvInt8;
    int64_t n_pages = 0;
    size_t plane_bytes[4] = {};
    int n_planes = 0;
    void* dev_ptr[4] = {};
    std::vector<uint8_t> host_ref[4];

    void alloc(int f, int64_t pages, const k::QsaShapes& s, uint32_t seed) {
        fmt = f;
        n_pages = pages;
        const int64_t rows = s.n_head_kv * s.page_size;
        if (f == k::kKvInt8) {
            n_planes = 4;
            plane_bytes[0] = plane_bytes[1] = (size_t) (rows * s.head_dim);
            plane_bytes[2] = plane_bytes[3] = (size_t) (rows * (s.head_dim / k::KV_Q8_GROUP) * 2);
        } else if (f == k::kKvF16) {
            n_planes = 2;
            plane_bytes[0] = plane_bytes[1] = (size_t) (rows * s.head_dim * 2);
        } else if (f == k::kKvQ4) {
            n_planes = 2;
            plane_bytes[0] = plane_bytes[1] = (size_t) (rows * k::kv_q4_bytes_per_head((int) s.head_dim));
        } else {
            n_planes = 2;
            plane_bytes[0] = (size_t) (rows * k::kv8_key_bytes((uint64_t) s.head_dim));
            plane_bytes[1] = (size_t) (rows * k::kv8_value_bytes((uint64_t) s.head_dim));
        }
        std::mt19937 rng(seed);
        for (int a = 0; a < n_planes; ++a) {
            const size_t total = (size_t) pages * plane_bytes[a];
            dev_ptr[a] = dalloc<uint8_t>(total);
            if (seed != 0) {
                host_ref[a].resize(total);
                for (size_t i = 0; i < total; ++i) host_ref[a][i] = static_cast<uint8_t>((rng() & 0xFEu) | 1u);
                ck(cudaMemcpy(dev_ptr[a], host_ref[a].data(), total, cudaMemcpyHostToDevice), "up raw");
            } else {
                ck(cudaMemset(dev_ptr[a], 0, total), "zero raw");
            }
        }
    }

    k::QsaAttnPools as_slots(const int32_t* pt) const {
        k::QsaAttnPools p{};
        p.page_table = pt;
        if (fmt == k::kKvInt8) {
            p.k_q = static_cast<int8_t*>(dev_ptr[0]);
            p.v_q = static_cast<int8_t*>(dev_ptr[1]);
            p.k_scale = static_cast<uint16_t*>(dev_ptr[2]);
            p.v_scale = static_cast<uint16_t*>(dev_ptr[3]);
        } else if (fmt == k::kKvF16) {
            p.k_pool = static_cast<uint16_t*>(dev_ptr[0]);
            p.v_pool = static_cast<uint16_t*>(dev_ptr[1]);
        } else if (fmt == k::kKvQ4) {
            p.k_q4 = static_cast<uint8_t*>(dev_ptr[0]);
            p.v_q4 = static_cast<uint8_t*>(dev_ptr[1]);
        } else {
            p.k_q80 = static_cast<uint8_t*>(dev_ptr[0]);
            p.v_q51 = static_cast<uint8_t*>(dev_ptr[1]);
        }
        return p;
    }

    k::KvHostPools as_stage() const {
        k::KvHostPools h{};
        if (fmt == k::kKvInt8) {
            h.k_q = static_cast<int8_t*>(dev_ptr[0]);
            h.v_q = static_cast<int8_t*>(dev_ptr[1]);
            h.k_scale = static_cast<uint16_t*>(dev_ptr[2]);
            h.v_scale = static_cast<uint16_t*>(dev_ptr[3]);
        } else if (fmt == k::kKvF16) {
            h.k_pool = static_cast<uint16_t*>(dev_ptr[0]);
            h.v_pool = static_cast<uint16_t*>(dev_ptr[1]);
        } else if (fmt == k::kKvQ4) {
            h.k_q4 = static_cast<uint8_t*>(dev_ptr[0]);
            h.v_q4 = static_cast<uint8_t*>(dev_ptr[1]);
        } else {
            h.k_q80 = static_cast<uint8_t*>(dev_ptr[0]);
            h.v_q51 = static_cast<uint8_t*>(dev_ptr[1]);
        }
        return h;
    }

    void free_all() {
        for (int a = 0; a < n_planes; ++a) {
            if (dev_ptr[a] != nullptr) { ck(cudaFree(dev_ptr[a]), "free raw"); dev_ptr[a] = nullptr; }
        }
    }
};

k::KvStreamMap alloc_map(int64_t n_blocks, int64_t n_slots, cudaStream_t st) {
    k::KvStreamMap m{};
    m.page_table = dalloc<int32_t>((size_t) n_blocks);
    m.slot_block = dalloc<int32_t>((size_t) n_slots);
    m.slot_stamp = dalloc<int32_t>((size_t) n_slots);
    m.slot_ref = dalloc<int32_t>((size_t) n_slots);
    m.miss_block = dalloc<int32_t>((size_t) n_slots);
    m.miss_slot = dalloc<int32_t>((size_t) n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;
    if (!k::kv_stream_reset(m, st)) std::exit(1);
    return m;
}

void free_map(k::KvStreamMap& m) {
    ck(cudaFree(m.page_table), "f"); ck(cudaFree(m.slot_block), "f"); ck(cudaFree(m.slot_stamp), "f");
    ck(cudaFree(m.slot_ref), "f"); ck(cudaFree(m.miss_block), "f"); ck(cudaFree(m.miss_slot), "f");
    ck(cudaFree(m.ctl), "f");
}

bool verify_map_and_bytes(const k::KvStreamMap& m, const RawPools& slots, const RawPools& stage,
                          int64_t total_blocks, std::vector<int32_t>& pt_out, std::vector<int32_t>& sb_out,
                          std::vector<int32_t>& ref_out, int& resident_cnt) {
    pt_out.resize((size_t) m.n_blocks);
    sb_out.resize((size_t) m.n_slots);
    ref_out.resize((size_t) m.n_slots);
    ck(cudaMemcpy(pt_out.data(), m.page_table, (size_t) m.n_blocks * 4, cudaMemcpyDeviceToHost), "dl pt");
    ck(cudaMemcpy(sb_out.data(), m.slot_block, (size_t) m.n_slots * 4, cudaMemcpyDeviceToHost), "dl sb");
    ck(cudaMemcpy(ref_out.data(), m.slot_ref, (size_t) m.n_slots * 4, cudaMemcpyDeviceToHost), "dl ref");

    std::vector<uint8_t> got[4];
    for (int a = 0; a < slots.n_planes; ++a) {
        got[a].resize((size_t) m.n_slots * slots.plane_bytes[a]);
        ck(cudaMemcpy(got[a].data(), slots.dev_ptr[a], got[a].size(), cudaMemcpyDeviceToHost), "dl slots");
    }

    resident_cnt = 0;
    for (int64_t b = 0; b < m.n_blocks; ++b) {
        const int32_t sl = pt_out[(size_t) b];
        if (sl < -1 || sl >= m.n_slots) return false;
        if (sl < 0) continue;
        if (b >= total_blocks || sb_out[(size_t) sl] != (int32_t) b) return false;
        ++resident_cnt;
        for (int a = 0; a < slots.n_planes; ++a) {
            const size_t pb = slots.plane_bytes[a];
            if (std::memcmp(got[a].data() + (size_t) sl * pb, stage.host_ref[a].data() + (size_t) b * pb, pb) != 0)
                return false;
        }
    }
    for (int64_t sl = 0; sl < m.n_slots; ++sl) {
        const int32_t b = sb_out[(size_t) sl];
        if (b < -1 || b >= total_blocks) return false;
        if (b >= 0 && pt_out[(size_t) b] != (int32_t) sl) return false;
    }
    return true;
}

// Verifies all 4 formats (INT8, FP16, NVFP4, K8V5): fresh full-stage seed, Tier 1 guarantee, backfill ref=0,
// multi-turn sparse (!stage_full) safety (never copies unstaged blocks!), and untouched decode counters.
int test_formats_and_invariants(cudaStream_t st) {
    int bad = 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 8192;
    const int64_t total_blocks = 6000;
    const int64_t n_slots = 1536;
    const int64_t n_rows = 64;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    // Build deterministic selections across 64 trailing rows:
    //  - blocks 100..299 selected by ALL 64 rows (highest frequency)
    //  - blocks 500..699 selected ONLY by the last row (Tier 1 guaranteed!)
    //  - blocks 1000..2499 selected sparsely by earlier rows
    std::vector<int32_t> h_ids((size_t) (n_rows * cap), 0);
    std::vector<int32_t> h_steps((size_t) (n_rows * k::kStepCount), 0);
    std::set<int32_t> last_row_blks;
    std::set<int32_t> all_sel_blks;
    for (int64_t t = 0; t < n_rows; ++t) {
        std::set<int32_t> row_blks;
        for (int b = 100; b < 300; ++b) row_blks.insert(b);
        if (t == n_rows - 1) {
            for (int b = 500; b < 700; ++b) { row_blks.insert(b); last_row_blks.insert(b); }
        } else {
            const int base = 1000 + (int) (t * 23);
            for (int j = 0; j < 40; ++j) row_blks.insert(base + j);
        }
        int pos = 0;
        for (int32_t b : row_blks) {
            all_sel_blks.insert(b);
            for (int c = 0; c < s.page_size && pos < (int) cap; ++c)
                h_ids[(size_t) (t * cap) + (size_t) pos++] = b * (int) s.page_size + c;
        }
        h_steps[(size_t) (t * k::kStepCount) + k::kStepWidth] = pos;
    }
    int32_t* d_ids = dalloc<int32_t>(h_ids.size());
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    uint32_t* d_scratch = dalloc<uint32_t>((size_t) n_blocks + 512);
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "up ids");
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up steps");

    const char* names[4] = {"fp16", "int8", "nvfp4", "k8v5"};
    for (int fmt : {k::kKvInt8, k::kKvF16, k::kKvQ4, k::kKvK8V5}) {
        RawPools stage, slots;
        stage.alloc(fmt, n_blocks, s, 42u + (uint32_t) fmt);
        slots.alloc(fmt, n_slots, s, 0u);
        k::KvStreamMap m = alloc_map(n_blocks, n_slots, st);

        // 1. Fresh prompt (stage_full = true, partial tail block included): must fill all 1536 slots.
        const bool ok1 = k::kv_stream_warm_seed(m, slots.as_slots(m.page_table), stage.as_stage(), fmt, d_ids, d_steps,
                                                n_rows, cap, 5950, total_blocks, -1, true, s, d_scratch,
                                                (size_t) n_blocks * 4, st);
        ck(cudaStreamSynchronize(st), "ws1");
        std::vector<int32_t> pt, sb, ref;
        int res_cnt = 0;
        bool valid1 = ok1 && verify_map_and_bytes(m, slots, stage, total_blocks, pt, sb, ref, res_cnt);
        // Every block selected by the last row (500..699) AND local tail (5950..5999) MUST be resident with ref == 1.
        for (int32_t b : last_row_blks) {
            if (pt[(size_t) b] < 0 || ref[(size_t) pt[(size_t) b]] != 1) valid1 = false;
        }
        for (int b = 5950; b < (int) total_blocks; ++b) {
            if (pt[(size_t) b] < 0 || ref[(size_t) pt[(size_t) b]] != 1) valid1 = false;
        }
        const k::KvStreamCounters cnt1 = k::kv_stream_counters(m);
        if (res_cnt != (int) n_slots || cnt1.misses != 0 || cnt1.lookups != 0 || cnt1.calls != 0 || cnt1.overflow)
            valid1 = false;

        // 2. Sparse multi-turn continuation (stage_full = false) on a fresh map with skip_block = 500:
        //    ONLY blocks in (all_sel_blks \ {500}) U [5980, 6000) may be seeded; NEVER block 500 or un-staged blocks!
        if (!k::kv_stream_reset(m, st)) std::exit(1);
        const bool ok2 = k::kv_stream_warm_seed(m, slots.as_slots(m.page_table), stage.as_stage(), fmt, d_ids, d_steps,
                                                n_rows, cap, 5980, total_blocks, 500, false, s, d_scratch,
                                                (size_t) n_blocks * 4, st);
        ck(cudaStreamSynchronize(st), "ws2");
        int res_cnt2 = 0;
        bool valid2 = ok2 && verify_map_and_bytes(m, slots, stage, total_blocks, pt, sb, ref, res_cnt2);
        if (pt[500] != -1) valid2 = false;
        for (int64_t b = 0; b < total_blocks; ++b) {
            if (pt[(size_t) b] >= 0) {
                const bool allowed = (b != 500) && ((b >= 5980) || (all_sel_blks.count((int32_t) b) != 0));
                if (!allowed) valid2 = false;
            }
        }
        // 3. Second warm-seed on ALREADY-WARM map (multi-turn Turn 2 selecting brand-new blocks 3000..3399):
        //    must keep bijection intact, place all new Turn-2 last-row blocks, and copy exact bytes!
        std::vector<int32_t> h_ids2((size_t) (4 * cap), 0);
        std::vector<int32_t> h_steps2((size_t) (4 * k::kStepCount), 0);
        for (int t = 0; t < 4; ++t) {
            int pos = 0;
            for (int b = 3000; b < 3400; ++b)
                for (int c = 0; c < s.page_size && pos < (int) cap; ++c)
                    h_ids2[(size_t) (t * cap) + (size_t) pos++] = b * (int) s.page_size + c;
            h_steps2[(size_t) (t * k::kStepCount) + k::kStepWidth] = pos;
        }
        ck(cudaMemcpy(d_ids, h_ids2.data(), h_ids2.size() * 4, cudaMemcpyHostToDevice), "up ids2");
        ck(cudaMemcpy(d_steps, h_steps2.data(), h_steps2.size() * 4, cudaMemcpyHostToDevice), "up steps2");
        const bool ok3 = k::kv_stream_warm_seed(m, slots.as_slots(m.page_table), stage.as_stage(), fmt, d_ids, d_steps,
                                                4, cap, 6000, 6020, -1, false, s, d_scratch,
                                                (size_t) n_blocks * 4, st);
        ck(cudaStreamSynchronize(st), "ws3");
        int res_cnt3 = 0;
        bool valid3 = ok3 && verify_map_and_bytes(m, slots, stage, 6020, pt, sb, ref, res_cnt3);
        for (int b = 3000; b < 3400; ++b)
            if (pt[(size_t) b] < 0) valid3 = false;
        for (int b = 6000; b < 6020; ++b)
            if (pt[(size_t) b] < 0) valid3 = false;

        // Restore d_ids / d_steps for next format iteration.
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "re-up ids");
        ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "re-up steps");

        std::printf("  warm_seed format=%-5s: full=%d (res=%d) sparse=%d (res=%d) turn2=%d (res=%d) %s\n",
                    names[fmt], (int) valid1, res_cnt, (int) valid2, res_cnt2, (int) valid3, res_cnt3,
                    (valid1 && valid2 && valid3) ? "ok" : "FAIL");
        if (!valid1 || !valid2 || !valid3) ++bad;

        free_map(m);
        stage.free_all();
        slots.free_all();
    }

    ck(cudaFree(d_ids), "f"); ck(cudaFree(d_steps), "f"); ck(cudaFree(d_scratch), "f");
    return bad;
}

// End-to-end test: compares cold start vs warm-seeded start followed by kv_stream_resolve_disk; verifies massive disk
// read reduction on Window 1 AND 100% byte-for-byte identical resident K/V/scale pools.
int test_e2e_disk_parity(cudaStream_t st, const std::string& dir, int fmt) {
    k::wait_abort_clear();
    int bad = 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 4096;
    const int64_t n_slots = 1536;
    const int64_t ring_blocks = 256;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    kvtest::Pools stage, slots_cold, slots_warm, ring_cold, ring_warm;
    stage.alloc(n_blocks, s, false, 0, fmt);
    slots_cold.alloc(n_slots, s, false, 0, fmt);
    slots_warm.alloc(n_slots, s, false, 0, fmt);
    ring_cold.alloc(ring_blocks, s, true, ring_blocks, fmt);
    ring_warm.alloc(ring_blocks, s, true, ring_blocks, fmt);

    std::mt19937 rng(fmt == k::kKvInt8 ? 777 : 888);
    const size_t blk_bytes = stage.block_plane_bytes(s);
    const size_t k_bytes = (size_t) n_blocks * blk_bytes;
    std::vector<uint8_t> h_k(k_bytes), h_v(k_bytes), h_ks, h_vs;
    for (size_t i = 0; i < k_bytes; ++i) { h_k[i] = (uint8_t) (rng() & 0xFF); h_v[i] = (uint8_t) (rng() & 0xFF); }
    ck(cudaMemcpy(stage.k_bytes(), h_k.data(), k_bytes, cudaMemcpyHostToDevice), "up k");
    ck(cudaMemcpy(stage.v_bytes(), h_v.data(), k_bytes, cudaMemcpyHostToDevice), "up v");
    const size_t blk_sc_bytes =
        fmt == k::kKvInt8 ? (size_t) (s.n_head_kv * s.page_size * (s.head_dim / k::KV_Q8_GROUP) * 2) : 0;
    if (blk_sc_bytes > 0) {
        h_ks.resize((size_t) n_blocks * blk_sc_bytes);
        h_vs.resize((size_t) n_blocks * blk_sc_bytes);
        for (size_t i = 0; i < h_ks.size(); ++i) { h_ks[i] = (uint8_t) ((rng() % 200) + 1); h_vs[i] = (uint8_t) ((rng() % 200) + 1); }
        ck(cudaMemcpy(stage.dev.k_scale, h_ks.data(), h_ks.size(), cudaMemcpyHostToDevice), "up ks");
        ck(cudaMemcpy(stage.dev.v_scale, h_vs.data(), h_vs.size(), cudaMemcpyHostToDevice), "up vs");
    }

    k::KvDiskBacking d_cold, d_warm;
    std::string err;
    if (!d_cold.init(dir, 1, n_blocks, s, err, ring_blocks, 2048, fmt) || !ring_cold.register_layer(d_cold, 0, err) ||
        !d_warm.init(dir, 1, n_blocks, s, err, ring_blocks, 2048, fmt) || !ring_warm.register_layer(d_warm, 0, err)) {
        std::fprintf(stderr, "e2e disk init failed: %s\n", err.c_str());
        return 1;
    }
    if (!d_cold.flush_from_stage(0, stage.attn(nullptr), 0, n_blocks, st, err) ||
        !d_warm.flush_from_stage(0, stage.attn(nullptr), 0, n_blocks, st, err)) {
        std::fprintf(stderr, "e2e disk flush failed: %s\n", err.c_str());
        return 1;
    }

    k::KvStreamMap m_cold = alloc_map(n_blocks, n_slots, st);
    k::KvStreamMap m_warm = alloc_map(n_blocks, n_slots, st);

    // Build prefill trailing selection (32 rows) and a 4-query decode window overlapping 85% with prefill's hot set.
    std::vector<int32_t> h_ids((size_t) (32 * cap), 0);
    std::vector<int32_t> h_steps((size_t) (32 * k::kStepCount), 0);
    for (int t = 0; t < 32; ++t) {
        int pos = 0;
        for (int b = 0; b < 320; ++b)
            for (int c = 0; c < s.page_size && pos < (int) cap; ++c)
                h_ids[(size_t) (t * cap) + (size_t) pos++] = (b * 5) * (int) s.page_size + c;
        h_steps[(size_t) (t * k::kStepCount) + k::kStepWidth] = pos;
    }
    int32_t* d_ids = dalloc<int32_t>(h_ids.size());
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    uint32_t* d_scratch = dalloc<uint32_t>((size_t) n_blocks);
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "up pids");
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up psteps");

    // Warm-seed ONLY m_warm before Decode Window 1.
    const bool ws_ok = k::kv_stream_warm_seed(m_warm, slots_warm.attn(m_warm.page_table), stage.dev, fmt, d_ids, d_steps,
                                              32, cap, 3900, n_blocks, -1, true, s, d_scratch,
                                              (size_t) n_blocks * 4, st);
    if (!ws_ok) ++bad;

    // Decode Window 1: 4 queries selecting 320 prefill-hot blocks + 60 unpredicted blocks.
    std::vector<int32_t> d_h_ids((size_t) (4 * cap), 0);
    std::vector<int32_t> d_h_steps((size_t) (4 * k::kStepCount), 0);
    for (int t = 0; t < 4; ++t) {
        std::set<int32_t> blks;
        for (int b = 0; b < 320; ++b) blks.insert(b * 5);
        for (int j = 0; j < 60; ++j) blks.insert(2000 + t * 60 + j);
        int pos = 0;
        for (int32_t b : blks)
            for (int c = 0; c < s.page_size && pos < (int) cap; ++c)
                d_h_ids[(size_t) (t * cap) + (size_t) pos++] = b * (int) s.page_size + c;
        d_h_steps[(size_t) (t * k::kStepCount) + k::kStepWidth] = pos;
    }
    ck(cudaMemcpy(d_ids, d_h_ids.data(), d_h_ids.size() * 4, cudaMemcpyHostToDevice), "up dids");
    ck(cudaMemcpy(d_steps, d_h_steps.data(), d_h_steps.size() * 4, cudaMemcpyHostToDevice), "up dsteps");

    d_cold.reset_counters();
    d_warm.reset_counters();
    k::kv_stream_resolve_disk(m_cold, slots_cold.attn(m_cold.page_table), ring_cold.dev, d_cold.dev_for_layer(0), 0,
                              d_ids, d_steps, 4, cap, s, st);
    k::kv_stream_resolve_disk(m_warm, slots_warm.attn(m_warm.page_table), ring_warm.dev, d_warm.dev_for_layer(0), 0,
                              d_ids, d_steps, 4, cap, s, st);
    ck(cudaStreamSynchronize(st), "e2e sync");

    // Verify 100% byte-for-byte parity of every block selected in Decode Window 1.
    std::vector<int32_t> pt_w((size_t) n_blocks), sb_w((size_t) n_slots);
    ck(cudaMemcpy(pt_w.data(), m_warm.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "dl ptw");
    ck(cudaMemcpy(sb_w.data(), m_warm.slot_block, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "dl sbw");
    std::vector<uint8_t> wk((size_t) n_slots * blk_bytes), wv((size_t) n_slots * blk_bytes), wks, wvs;
    ck(cudaMemcpy(wk.data(), slots_warm.k_bytes(), wk.size(), cudaMemcpyDeviceToHost), "dl wk");
    ck(cudaMemcpy(wv.data(), slots_warm.v_bytes(), wv.size(), cudaMemcpyDeviceToHost), "dl wv");
    if (blk_sc_bytes > 0) {
        wks.resize((size_t) n_slots * blk_sc_bytes);
        wvs.resize((size_t) n_slots * blk_sc_bytes);
        ck(cudaMemcpy(wks.data(), slots_warm.dev.k_scale, wks.size(), cudaMemcpyDeviceToHost), "dl wks");
        ck(cudaMemcpy(wvs.data(), slots_warm.dev.v_scale, wvs.size(), cudaMemcpyDeviceToHost), "dl wvs");
    }

    bool eq = !d_warm.has_error() && k::wait_abort_code() == 0;
    for (int64_t b = 0; eq && b < n_blocks; ++b) {
        const int32_t sl = pt_w[(size_t) b];
        if (sl < 0) continue;
        if (sl >= n_slots || sb_w[(size_t) sl] != (int32_t) b) { eq = false; break; }
        if (std::memcmp(wk.data() + (size_t) sl * blk_bytes, h_k.data() + (size_t) b * blk_bytes, blk_bytes) != 0 ||
            std::memcmp(wv.data() + (size_t) sl * blk_bytes, h_v.data() + (size_t) b * blk_bytes, blk_bytes) != 0)
            eq = false;
        if (blk_sc_bytes > 0 &&
            (std::memcmp(wks.data() + (size_t) sl * blk_sc_bytes, h_ks.data() + (size_t) b * blk_sc_bytes, blk_sc_bytes) != 0 ||
             std::memcmp(wvs.data() + (size_t) sl * blk_sc_bytes, h_vs.data() + (size_t) b * blk_sc_bytes, blk_sc_bytes) != 0))
            eq = false;
    }
    const k::KvDiskCounters cc = d_cold.counters(), cw = d_warm.counters();
    const bool reduced = (cc.disk_reads == 560) && (cw.disk_reads < 250);
    std::printf("  e2e warm_seed + resolve_disk (%s): kv_eq=%d cold_reads=%llu warm_reads=%llu (-%.1f%%) %s\n",
                fmt == k::kKvInt8 ? "int8" : "fp16", (int) eq, (unsigned long long) cc.disk_reads,
                (unsigned long long) cw.disk_reads,
                cc.disk_reads > 0 ? (1.0 - (double) cw.disk_reads / (double) cc.disk_reads) * 100.0 : 0.0,
                (eq && reduced) ? "ok" : "FAIL");
    if (!eq || !reduced) ++bad;

    free_map(m_cold); free_map(m_warm);
    ck(cudaFree(d_ids), "f"); ck(cudaFree(d_steps), "f"); ck(cudaFree(d_scratch), "f");
    d_cold.release(); d_warm.release();
    stage.free_all(); slots_cold.free_all(); slots_warm.free_all(); ring_cold.free_all(); ring_warm.free_all();
    return bad;
}

// Multi-slot shared pool warm-seed: sequential warm-seeds across 4 owners preserve every owner's fair-share hot set
// (ref=1) while evicting empty/filler (ref=0) first, maintain strict bijection, and cut multi-slot disk reads > 50%.
int test_shared_warm_seed_multislot(cudaStream_t st, const std::string& dir, int fmt) {
    k::wait_abort_clear();
    int bad = 0;
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int n_owners = 4;
    const int64_t n_blocks = 2048;
    const int64_t n_slots = 2048;   // fair-share hot_cap = 513 per owner
    const int64_t ring_blocks = 256;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    const size_t blk_bytes = (size_t) (s.n_head_kv * s.page_size * s.head_dim * (fmt == k::kKvF16 ? 2 : 1));
    const size_t blk_sc_bytes =
        fmt == k::kKvInt8 ? (size_t) (s.n_head_kv * s.page_size * (s.head_dim / k::KV_Q8_GROUP) * 2) : 0;

    kvtest::Pools stages[n_owners], slots_cold, slots_warm, rings_cold[n_owners], rings_warm[n_owners];
    slots_cold.alloc(n_slots, s, false, 0, fmt);
    slots_warm.alloc(n_slots, s, false, 0, fmt);
    std::vector<uint8_t> hk[n_owners], hv[n_owners], hks[n_owners], hvs[n_owners];
    std::mt19937 rng(fmt == k::kKvInt8 ? 9101u : 9202u);

    k::KvDiskBacking d_cold, d_warm;
    std::string err;
    if (!d_cold.init(dir, 1, n_blocks, s, err, ring_blocks, 4096, fmt, n_owners) ||
        !d_warm.init(dir, 1, n_blocks, s, err, ring_blocks, 4096, fmt, n_owners)) {
        std::fprintf(stderr, "shared ws init failed: %s\n", err.c_str());
        return 1;
    }
    for (int o = 0; o < n_owners; ++o) {
        stages[o].alloc(n_blocks, s, false, 0, fmt);
        rings_cold[o].alloc(ring_blocks, s, true, ring_blocks, fmt);
        rings_warm[o].alloc(ring_blocks, s, true, ring_blocks, fmt);
        hk[o].resize((size_t) n_blocks * blk_bytes);
        hv[o].resize((size_t) n_blocks * blk_bytes);
        for (size_t i = 0; i < hk[o].size(); ++i) {
            hk[o][i] = (uint8_t) ((rng() + (uint32_t) o * 37u) & 0xFFu);
            hv[o][i] = (uint8_t) ((rng() + (uint32_t) o * 53u) & 0xFFu);
        }
        ck(cudaMemcpy(stages[o].k_bytes(), hk[o].data(), hk[o].size(), cudaMemcpyHostToDevice), "up sk");
        ck(cudaMemcpy(stages[o].v_bytes(), hv[o].data(), hv[o].size(), cudaMemcpyHostToDevice), "up sv");
        if (blk_sc_bytes > 0) {
            hks[o].resize((size_t) n_blocks * blk_sc_bytes);
            hvs[o].resize((size_t) n_blocks * blk_sc_bytes);
            for (size_t i = 0; i < hks[o].size(); ++i) {
                hks[o][i] = (uint8_t) ((rng() % 200) + 1);
                hvs[o][i] = (uint8_t) ((rng() % 200) + 1);
            }
            ck(cudaMemcpy(stages[o].dev.k_scale, hks[o].data(), hks[o].size(), cudaMemcpyHostToDevice), "up sks");
            ck(cudaMemcpy(stages[o].dev.v_scale, hvs[o].data(), hvs[o].size(), cudaMemcpyHostToDevice), "up svs");
        }
        if (!rings_cold[o].register_layer(d_cold, o, err) || !rings_warm[o].register_layer(d_warm, o, err) ||
            !d_cold.flush_from_stage(o, stages[o].attn(nullptr), 0, n_blocks, st, err) ||
            !d_warm.flush_from_stage(o, stages[o].attn(nullptr), 0, n_blocks, st, err)) {
            std::fprintf(stderr, "shared ws reg/flush failed: %s\n", err.c_str());
            return 1;
        }
    }

    auto alloc_shared = [&](std::vector<int32_t*>& pts) {
        k::KvSharedMap m{};
        m.page_tables = dalloc<int32_t*>(n_owners);
        m.slot_owner = dalloc<int32_t>((size_t) n_slots);
        m.slot_block = dalloc<int32_t>((size_t) n_slots);
        m.slot_stamp = dalloc<int32_t>((size_t) n_slots);
        m.slot_ref = dalloc<int32_t>((size_t) n_slots);
        m.ctl = dalloc<int32_t>(k::kKvCtlInts);
        m.miss_owner = dalloc<int32_t>((size_t) n_slots);
        m.miss_block = dalloc<int32_t>((size_t) n_slots);
        m.miss_slot = dalloc<int32_t>((size_t) n_slots);
        m.n_blocks = n_blocks;
        m.n_slots = n_slots;
        m.n_owners = n_owners;
        pts.resize(n_owners);
        for (int o = 0; o < n_owners; ++o) {
            pts[o] = dalloc<int32_t>((size_t) n_blocks);
            if (!k::kv_shared_bind_owner(m, o, pts[o], st)) std::exit(1);
        }
        if (!k::kv_shared_reset_all(m, st)) std::exit(1);
        return m;
    };
    std::vector<int32_t*> pts_cold, pts_warm;
    k::KvSharedMap m_cold = alloc_shared(pts_cold);
    k::KvSharedMap m_warm = alloc_shared(pts_warm);

    // Sequentially warm-seed owners 0..3 with 300 distinct hot blocks each (total 1200 < 2048).
    std::vector<int32_t> h_ids((size_t) (16 * cap), 0);
    std::vector<int32_t> h_steps((size_t) (16 * k::kStepCount), 0);
    int32_t* d_ids = dalloc<int32_t>((size_t) (16 * cap));
    int32_t* d_steps = dalloc<int32_t>((size_t) (16 * k::kStepCount));
    uint32_t* d_scratch = dalloc<uint32_t>((size_t) n_blocks);
    for (int o = 0; o < n_owners; ++o) {
        for (int t = 0; t < 16; ++t) {
            int pos = 0;
            for (int b = 0; b < 300; ++b)
                for (int c = 0; c < s.page_size && pos < (int) cap; ++c)
                    h_ids[(size_t) (t * cap) + (size_t) pos++] = (b * 5 + o) * (int) s.page_size + c;
            h_steps[(size_t) (t * k::kStepCount) + k::kStepWidth] = pos;
        }
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "up sh ids");
        ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up sh steps");
        if (!k::kv_stream_warm_seed_shared(m_warm, o, slots_warm.attn(pts_warm[o]), stages[o].dev, fmt, d_ids, d_steps,
                                           16, cap, 1984, n_blocks, -1, true, s, d_scratch, (size_t) n_blocks * 4, st))
            ++bad;
    }
    ck(cudaStreamSynchronize(st), "ws shared sync");

    // Verify all 4 owners simultaneously hold >= 300 resident blocks (owner 0's hot blocks survived owners 1..3!).
    std::vector<int32_t> so((size_t) n_slots), sb((size_t) n_slots);
    ck(cudaMemcpy(so.data(), m_warm.slot_owner, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "dl so");
    ck(cudaMemcpy(sb.data(), m_warm.slot_block, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "dl sb");
    int owner_cnt[n_owners] = {};
    bool bij_ok = true;
    for (int o = 0; o < n_owners; ++o) {
        std::vector<int32_t> pt((size_t) n_blocks);
        ck(cudaMemcpy(pt.data(), pts_warm[o], (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "dl pt");
        for (int64_t b = 0; b < n_blocks; ++b) {
            if (pt[(size_t) b] >= 0) {
                ++owner_cnt[o];
                const int32_t sl = pt[(size_t) b];
                if (sl >= n_slots || so[(size_t) sl] != o || sb[(size_t) sl] != (int32_t) b) bij_ok = false;
            }
        }
    }
    const bool fair = owner_cnt[0] >= 300 && owner_cnt[1] >= 300 && owner_cnt[2] >= 300 && owner_cnt[3] >= 300;

    // Decode Window 1 across all 4 slots (1 query per slot: 300 warm blocks + 40 cold blocks each = 1360 total).
    std::vector<int32_t> d_h_ids((size_t) (n_owners * cap), 0);
    std::vector<int32_t> d_h_steps((size_t) (n_owners * k::kStepCount), 0);
    std::vector<k::QsaSeg> h_segs(n_owners);
    std::vector<k::QsaSegSlot> h_slots_cold(n_owners), h_slots_warm(n_owners);
    for (int o = 0; o < n_owners; ++o) {
        std::set<int32_t> blks;
        for (int b = 0; b < 300; ++b) blks.insert(b * 5 + o);
        for (int j = 0; j < 40; ++j) blks.insert(1600 + o * 40 + j);
        int pos = 0;
        for (int32_t b : blks)
            for (int c = 0; c < s.page_size && pos < (int) cap; ++c)
                d_h_ids[(size_t) (o * cap) + (size_t) pos++] = b * (int) s.page_size + c;
        d_h_steps[(size_t) (o * k::kStepCount) + k::kStepWidth] = pos;
        h_segs[o] = k::QsaSeg{o, o, 1, 0};
        auto fill_slot = [&](k::QsaSegSlot& sl, kvtest::Pools& pool, kvtest::Pools& ring, int32_t* pt) {
            sl = k::QsaSegSlot{};
            sl.k_pool = pool.dev.k_pool; sl.v_pool = pool.dev.v_pool;
            sl.k_q = pool.dev.k_q; sl.v_q = pool.dev.v_q;
            sl.k_scale = pool.dev.k_scale; sl.v_scale = pool.dev.v_scale;
            sl.page_table = pt; sl.host = ring.dev;
        };
        fill_slot(h_slots_cold[o], slots_cold, rings_cold[o], pts_cold[o]);
        fill_slot(h_slots_warm[o], slots_warm, rings_warm[o], pts_warm[o]);
    }
    ck(cudaMemcpy(d_ids, d_h_ids.data(), d_h_ids.size() * 4, cudaMemcpyHostToDevice), "up d ids");
    ck(cudaMemcpy(d_steps, d_h_steps.data(), d_h_steps.size() * 4, cudaMemcpyHostToDevice), "up d steps");
    k::QsaSeg* d_segs = dalloc<k::QsaSeg>(n_owners);
    k::QsaSegSlot *d_sc = dalloc<k::QsaSegSlot>(n_owners), *d_sw = dalloc<k::QsaSegSlot>(n_owners);
    ck(cudaMemcpy(d_segs, h_segs.data(), h_segs.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "up segs");
    ck(cudaMemcpy(d_sc, h_slots_cold.data(), h_slots_cold.size() * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "up sc");
    ck(cudaMemcpy(d_sw, h_slots_warm.data(), h_slots_warm.size() * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "up sw");

    d_cold.reset_counters();
    d_warm.reset_counters();
    k::QsaSegTable tc{d_sc, d_segs, d_segs, n_owners, n_owners};
    k::QsaSegTable tw{d_sw, d_segs, d_segs, n_owners, n_owners};
    k::kv_stream_resolve_shared_disk_seg(m_cold, tc, d_cold.dev_for_batch(0), 0, d_ids, d_steps, cap, s, st);
    k::kv_stream_resolve_shared_disk_seg(m_warm, tw, d_warm.dev_for_batch(0), 0, d_ids, d_steps, cap, s, st);
    ck(cudaStreamSynchronize(st), "resolve shared sync");

    // Byte-for-byte verification of all warm-seeded + disk-resolved resident pages.
    ck(cudaMemcpy(so.data(), m_warm.slot_owner, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "dl so2");
    ck(cudaMemcpy(sb.data(), m_warm.slot_block, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "dl sb2");
    std::vector<uint8_t> wk((size_t) n_slots * blk_bytes), wv((size_t) n_slots * blk_bytes), wks, wvs;
    ck(cudaMemcpy(wk.data(), slots_warm.k_bytes(), wk.size(), cudaMemcpyDeviceToHost), "dl wk");
    ck(cudaMemcpy(wv.data(), slots_warm.v_bytes(), wv.size(), cudaMemcpyDeviceToHost), "dl wv");
    if (blk_sc_bytes > 0) {
        wks.resize((size_t) n_slots * blk_sc_bytes);
        wvs.resize((size_t) n_slots * blk_sc_bytes);
        ck(cudaMemcpy(wks.data(), slots_warm.dev.k_scale, wks.size(), cudaMemcpyDeviceToHost), "dl wks");
        ck(cudaMemcpy(wvs.data(), slots_warm.dev.v_scale, wvs.size(), cudaMemcpyDeviceToHost), "dl wvs");
    }
    bool kv_eq = !d_warm.has_error() && k::wait_abort_code() == 0 && bij_ok && fair;
    for (int64_t sl = 0; kv_eq && sl < n_slots; ++sl) {
        const int o = so[(size_t) sl], b = sb[(size_t) sl];
        if (o < 0) continue;
        if (o >= n_owners || b < 0 || b >= n_blocks) { kv_eq = false; break; }
        if (std::memcmp(wk.data() + (size_t) sl * blk_bytes, hk[o].data() + (size_t) b * blk_bytes, blk_bytes) != 0 ||
            std::memcmp(wv.data() + (size_t) sl * blk_bytes, hv[o].data() + (size_t) b * blk_bytes, blk_bytes) != 0)
            kv_eq = false;
        if (blk_sc_bytes > 0 &&
            (std::memcmp(wks.data() + (size_t) sl * blk_sc_bytes, hks[o].data() + (size_t) b * blk_sc_bytes, blk_sc_bytes) != 0 ||
             std::memcmp(wvs.data() + (size_t) sl * blk_sc_bytes, hvs[o].data() + (size_t) b * blk_sc_bytes, blk_sc_bytes) != 0))
            kv_eq = false;
    }
    const k::KvDiskCounters cc = d_cold.counters(), cw = d_warm.counters();
    const bool reduced = cc.disk_reads == 1360 && cw.disk_reads <= 200;
    std::printf("  shared warm_seed 4-slot (%s): fair=%d [%d,%d,%d,%d] kv_eq=%d cold_reads=%llu warm_reads=%llu (-%.1f%%) %s\n",
                fmt == k::kKvInt8 ? "int8" : "fp16", (int) fair, owner_cnt[0], owner_cnt[1], owner_cnt[2], owner_cnt[3],
                (int) kv_eq, (unsigned long long) cc.disk_reads, (unsigned long long) cw.disk_reads,
                cc.disk_reads > 0 ? (1.0 - (double) cw.disk_reads / (double) cc.disk_reads) * 100.0 : 0.0,
                (kv_eq && reduced) ? "ok" : "FAIL");
    if (!kv_eq || !reduced) ++bad;

    auto free_shared = [&](k::KvSharedMap& m, std::vector<int32_t*>& pts) {
        for (int32_t* p : pts) ck(cudaFree(p), "f");
        ck(cudaFree(m.page_tables), "f"); ck(cudaFree(m.slot_owner), "f"); ck(cudaFree(m.slot_block), "f");
        ck(cudaFree(m.slot_stamp), "f"); ck(cudaFree(m.slot_ref), "f"); ck(cudaFree(m.ctl), "f");
        ck(cudaFree(m.miss_owner), "f"); ck(cudaFree(m.miss_block), "f"); ck(cudaFree(m.miss_slot), "f");
    };
    free_shared(m_cold, pts_cold); free_shared(m_warm, pts_warm);
    ck(cudaFree(d_ids), "f"); ck(cudaFree(d_steps), "f"); ck(cudaFree(d_scratch), "f");
    ck(cudaFree(d_segs), "f"); ck(cudaFree(d_sc), "f"); ck(cudaFree(d_sw), "f");
    d_cold.release(); d_warm.release();
    slots_cold.free_all(); slots_warm.free_all();
    for (int o = 0; o < n_owners; ++o) {
        stages[o].free_all(); rings_cold[o].free_all(); rings_warm[o].free_all();
    }
    return bad;
}

void run_bench(cudaStream_t st, int iters) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_slots = 5120;
    const int64_t max_blocks = 131072;   // 512K context
    const int64_t n_rows = 512;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    std::vector<int32_t> h_ids((size_t) (n_rows * cap), 0);
    std::vector<int32_t> h_steps((size_t) (n_rows * k::kStepCount), 0);
    std::mt19937 rng(12345);
    for (int64_t t = 0; t < n_rows; ++t) {
        std::set<int32_t> blks;
        for (int j = 0; j < 256; ++j) blks.insert(j * 3);
        for (int j = 0; j < 256; ++j) blks.insert((int) (rng() % 16000));
        int pos = 0;
        for (int32_t b : blks)
            for (int c = 0; c < s.page_size && pos < (int) cap; ++c)
                h_ids[(size_t) (t * cap) + (size_t) pos++] = b * (int) s.page_size + c;
        h_steps[(size_t) (t * k::kStepCount) + k::kStepWidth] = pos;
    }
    int32_t* d_ids = dalloc<int32_t>(h_ids.size());
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    uint32_t* d_scratch = dalloc<uint32_t>((size_t) max_blocks);
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "up bids");
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "up bsteps");

    const size_t flush_n = 256u << 20;
    char* flush = dalloc<char>(flush_n);

    std::printf("\n--- Cold-L2 kv_stream_warm_seed microbench (%d iters, n_slots=%lld) ---\n", iters, (long long) n_slots);
    for (int fmt : {k::kKvInt8, k::kKvF16}) {
        RawPools stage, slots;
        stage.alloc(fmt, max_blocks, s, 99u);
        slots.alloc(fmt, n_slots, s, 0u);
        k::KvStreamMap m = alloc_map(max_blocks, n_slots, st);
        const double move_bytes = (double) n_slots * (double) k::kv_block_bytes(s, fmt) * 2.0;   // D2D read + write

        for (int64_t ctx : {65536, 131072, 262144, 524288}) {
            const int64_t nb = ctx / s.page_size;
            if (!k::kv_stream_reset(m, st)) std::exit(1);
            if (!k::kv_stream_warm_seed(m, slots.as_slots(m.page_table), stage.as_stage(), fmt, d_ids, d_steps,
                                        n_rows, cap, nb - 2048, nb, -1, true, s, d_scratch,
                                        (size_t) max_blocks * 4, st))
                std::exit(1);
            ck(cudaStreamSynchronize(st), "warm");

            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
            double sum_ms = 0.0;
            for (int it = 0; it < iters; ++it) {
                if (!k::kv_stream_reset(m, st)) std::exit(1);
                ck(cudaMemsetAsync(flush, it & 0xFF, flush_n, st), "flush");
                ck(cudaEventRecord(e0, st), "r0");
                if (!k::kv_stream_warm_seed(m, slots.as_slots(m.page_table), stage.as_stage(), fmt, d_ids, d_steps,
                                            n_rows, cap, nb - 2048, nb, -1, true, s, d_scratch,
                                            (size_t) max_blocks * 4, st))
                    std::exit(1);
                ck(cudaEventRecord(e1, st), "r1");
                ck(cudaEventSynchronize(e1), "es");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "et");
                sum_ms += ms;
            }
            ck(cudaEventDestroy(e0), "d0"); ck(cudaEventDestroy(e1), "d1");
            const double us = (sum_ms / iters) * 1000.0;
            std::printf("  fmt=%-4s ctx=%6lld | %6.1f us/call | %.1f GB/s D2D (%.2f MB moved)\n",
                        fmt == k::kKvInt8 ? "int8" : "fp16", (long long) ctx, us, move_bytes / (us * 1e3),
                        move_bytes / 1e6);
        }
        free_map(m);
        stage.free_all();
        slots.free_all();
    }
    ck(cudaFree(d_ids), "f"); ck(cudaFree(d_steps), "f"); ck(cudaFree(d_scratch), "f"); ck(cudaFree(flush), "f");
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
    const auto dir = std::filesystem::temp_directory_path() / "basalt_kv_stream_warm_seed_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    int bad = 0;
    bad += test_formats_and_invariants(st);
    bad += test_e2e_disk_parity(st, dir.string(), k::kKvInt8);
    bad += test_e2e_disk_parity(st, dir.string(), k::kKvF16);
    bad += test_shared_warm_seed_multislot(st, dir.string(), k::kKvInt8);
    bad += test_shared_warm_seed_multislot(st, dir.string(), k::kKvF16);
    if (do_bench) run_bench(st, iters);
    ck(cudaStreamDestroy(st), "destroy");
    std::filesystem::remove_all(dir, ec);
    std::printf("kv_stream_warm_seed_test: %s\n", bad == 0 ? "OK" : "FAIL");
    return bad == 0 ? 0 : 1;
}
