// tests/models/qwen4exp/kernels/kv_stream_shared_parity.cpp - GPU parity tests for cross-slot shared VRAM KV pool
// and multi-slot KvDiskBacking (RAM-streamed INT8/FP16 + disk-backed INT8/FP16, hot-slot protection, single-slot
// eviction, solo cross-slot eviction, and padded multi-segment batch resolves).
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream_shared.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/platform/system.hpp"
#include "kv_disk_test_util.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

struct SharedMapAlloc {
    k::KvSharedMap m{};
    void alloc(int64_t n_blocks, int64_t n_slots, int32_t n_owners) {
        m.n_blocks = n_blocks;
        m.n_slots = n_slots;
        m.n_owners = n_owners;
        m.page_tables = kvtest::dalloc<int32_t*>((size_t) n_owners);
        m.slot_owner = kvtest::dalloc<int32_t>((size_t) n_slots);
        m.slot_block = kvtest::dalloc<int32_t>((size_t) n_slots);
        m.slot_stamp = kvtest::dalloc<int32_t>((size_t) n_slots);
        m.slot_ref = kvtest::dalloc<int32_t>((size_t) n_slots);
        m.miss_owner = kvtest::dalloc<int32_t>((size_t) n_slots);
        m.miss_block = kvtest::dalloc<int32_t>((size_t) n_slots);
        m.miss_slot = kvtest::dalloc<int32_t>((size_t) n_slots);
        m.ctl = kvtest::dalloc<int32_t>((size_t) k::kKvCtlInts);
    }
    void free_all() {
        for (void* p : {(void*) m.page_tables, (void*) m.slot_owner, (void*) m.slot_block, (void*) m.slot_stamp,
                        (void*) m.slot_ref, (void*) m.miss_owner, (void*) m.miss_block, (void*) m.miss_slot,
                        (void*) m.ctl}) {
            if (p != nullptr) cudaFree(p);
        }
        m = k::KvSharedMap{};
    }
};

// Deterministic byte pattern unique per (owner, block, plane).
void fill_owner_pool(kvtest::Pools& hp, int owner, int64_t n_blocks, const k::QsaShapes& s, int fmt) {
    const size_t block_elems = (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) s.head_dim;
    const size_t block_scales = block_elems / (size_t) k::KV_Q8_GROUP;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint32_t seed = (uint32_t) (owner * 100003 + b * 97 + 17);
        if (fmt == k::kKvInt8) {
            for (size_t i = 0; i < block_elems; ++i) {
                hp.h_kq[(size_t) b * block_elems + i] = (int8_t) (((seed + i * 7) & 0x7f) - 64);
                hp.h_vq[(size_t) b * block_elems + i] = (int8_t) (((seed + i * 13 + 31) & 0x7f) - 64);
            }
            for (size_t i = 0; i < block_scales; ++i) {
                hp.h_ks[(size_t) b * block_scales + i] = (uint16_t) (0x3800u | ((seed + i) & 0x03ffu));
                hp.h_vs[(size_t) b * block_scales + i] = (uint16_t) (0x3c00u | ((seed + i * 3) & 0x03ffu));
            }
        } else {
            for (size_t i = 0; i < block_elems; ++i) {
                hp.h_kp[(size_t) b * block_elems + i] = (uint16_t) ((seed + i * 5) & 0x7bffu);
                hp.h_vp[(size_t) b * block_elems + i] = (uint16_t) ((seed + i * 11 + 19) & 0x7bffu);
            }
        }
    }
}

bool verify_block_in_vram(const kvtest::Pools& vram, int32_t phys_slot, const kvtest::Pools& ref_host, int64_t blk,
                          const k::QsaShapes& s, int fmt) {
    const size_t block_elems = (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) s.head_dim;
    const size_t block_scales = block_elems / (size_t) k::KV_Q8_GROUP;
    if (fmt == k::kKvInt8) {
        std::vector<int8_t> gk(block_elems), gv(block_elems);
        std::vector<uint16_t> gks(block_scales), gvs(block_scales);
        kvtest::ck(cudaMemcpy(gk.data(), vram.dev.k_q + (size_t) phys_slot * block_elems, block_elems,
                              cudaMemcpyDeviceToHost), "D2H k_q");
        kvtest::ck(cudaMemcpy(gv.data(), vram.dev.v_q + (size_t) phys_slot * block_elems, block_elems,
                              cudaMemcpyDeviceToHost), "D2H v_q");
        kvtest::ck(cudaMemcpy(gks.data(), vram.dev.k_scale + (size_t) phys_slot * block_scales,
                              block_scales * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H k_scale");
        kvtest::ck(cudaMemcpy(gvs.data(), vram.dev.v_scale + (size_t) phys_slot * block_scales,
                              block_scales * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H v_scale");
        return std::memcmp(gk.data(), ref_host.h_kq + (size_t) blk * block_elems, block_elems) == 0 &&
               std::memcmp(gv.data(), ref_host.h_vq + (size_t) blk * block_elems, block_elems) == 0 &&
               std::memcmp(gks.data(), ref_host.h_ks + (size_t) blk * block_scales, block_scales * sizeof(uint16_t)) == 0 &&
               std::memcmp(gvs.data(), ref_host.h_vs + (size_t) blk * block_scales, block_scales * sizeof(uint16_t)) == 0;
    }
    std::vector<uint16_t> gk(block_elems), gv(block_elems);
    kvtest::ck(cudaMemcpy(gk.data(), vram.dev.k_pool + (size_t) phys_slot * block_elems,
                          block_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H k_pool");
    kvtest::ck(cudaMemcpy(gv.data(), vram.dev.v_pool + (size_t) phys_slot * block_elems,
                          block_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H v_pool");
    return std::memcmp(gk.data(), ref_host.h_kp + (size_t) blk * block_elems, block_elems * sizeof(uint16_t)) == 0 &&
           std::memcmp(gv.data(), ref_host.h_vp + (size_t) blk * block_elems, block_elems * sizeof(uint16_t)) == 0;
}

// Verify mutual consistency between page_tables[owner][blk] and (slot_owner[sl], slot_block[sl]) across all owners.
bool check_invariants(const k::KvSharedMap& m, const std::vector<int32_t*>& d_pts) {
    std::vector<int32_t> so((size_t) m.n_slots), sb((size_t) m.n_slots);
    kvtest::ck(cudaMemcpy(so.data(), m.slot_owner, (size_t) m.n_slots * sizeof(int32_t), cudaMemcpyDeviceToHost), "so");
    kvtest::ck(cudaMemcpy(sb.data(), m.slot_block, (size_t) m.n_slots * sizeof(int32_t), cudaMemcpyDeviceToHost), "sb");
    std::vector<std::vector<int32_t>> pts(d_pts.size(), std::vector<int32_t>((size_t) m.n_blocks));
    for (size_t o = 0; o < d_pts.size(); ++o)
        kvtest::ck(cudaMemcpy(pts[o].data(), d_pts[o], (size_t) m.n_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost), "pt");

    for (int64_t j = 0; j < m.n_slots; ++j) {
        if (so[(size_t) j] >= 0) {
            const int o = so[(size_t) j], b = sb[(size_t) j];
            if (o >= (int) d_pts.size() || b < 0 || b >= m.n_blocks) return false;
            if (pts[(size_t) o][(size_t) b] != (int32_t) j) return false;
        }
    }
    for (size_t o = 0; o < d_pts.size(); ++o) {
        for (int64_t b = 0; b < m.n_blocks; ++b) {
            const int32_t sl = pts[o][(size_t) b];
            if (sl == -1) continue;
            if (sl < 0 || sl >= m.n_slots) return false;
            if (so[(size_t) sl] != (int32_t) o || sb[(size_t) sl] != (int32_t) b) return false;
        }
    }
    return true;
}

void test_ram_shared(int fmt, const char* label) {
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int kOwners = 4;
    constexpr int64_t kBlocks = 1536;
    constexpr int64_t kPhysSlots = 1024;   // minimum CLOCK sweep width
    constexpr int64_t kCap = 2048;

    kvtest::Pools vram;
    vram.alloc(kPhysSlots, s, false, 0, fmt);
    std::vector<kvtest::Pools> hosts(kOwners);
    std::vector<int32_t*> d_pts(kOwners, nullptr);
    SharedMapAlloc map;
    map.alloc(kBlocks, kPhysSlots, kOwners);

    std::vector<k::QsaSegSlot> h_slots(kOwners);
    for (int o = 0; o < kOwners; ++o) {
        hosts[(size_t) o].alloc(kBlocks, s, true, 0, fmt);
        fill_owner_pool(hosts[(size_t) o], o, kBlocks, s, fmt);
        d_pts[(size_t) o] = kvtest::dalloc<int32_t>((size_t) kBlocks);
        expect(k::kv_shared_bind_owner(map.m, o, d_pts[(size_t) o]), "bind owner");
        k::QsaSegSlot& sl = h_slots[(size_t) o];
        sl.k_pool = vram.dev.k_pool; sl.v_pool = vram.dev.v_pool;
        sl.k_q = vram.dev.k_q; sl.v_q = vram.dev.v_q;
        sl.k_scale = vram.dev.k_scale; sl.v_scale = vram.dev.v_scale;
        sl.page_table = d_pts[(size_t) o];
        sl.host = hosts[(size_t) o].dev;
    }
    expect(k::kv_shared_reset_all(map.m, nullptr), "reset all");
    kvtest::ck(cudaDeviceSynchronize(), "sync reset");

    k::QsaSegSlot* d_slots = kvtest::dalloc<k::QsaSegSlot>(kOwners);
    kvtest::ck(cudaMemcpy(d_slots, h_slots.data(), kOwners * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "slots");

    // 1. Hot slot (owner 0) resolves 768 blocks across 2 queries, cold slots (1, 2, 3) resolve 64 blocks each
    //    (768 + 192 = 960 <= 1024 -> 100% resident simultaneously, hot slot uses 75% of shared pool!).
    constexpr int kTotalRows = 5;
    constexpr int kNSegs = 6;   // 4 active + 2 padded (-1) segments to verify arrival barrier with inactive CTAs
    std::vector<k::QsaSeg> h_segs(kNSegs, k::QsaSeg{-1, 0, 0, 0});
    h_segs[0] = {0, 0, 2, 0};   // owner 0: rows 0, 1 (blocks 0..383 and 384..767)
    h_segs[1] = {1, 2, 1, 0};   // owner 1: row 2 (blocks 0..63)
    h_segs[2] = {2, 3, 1, 0};   // owner 2: row 3 (blocks 100..163)
    h_segs[3] = {3, 4, 1, 0};   // owner 3: row 4 (blocks 200..263)
    k::QsaSeg* d_segs = kvtest::dalloc<k::QsaSeg>(kNSegs);
    kvtest::ck(cudaMemcpy(d_segs, h_segs.data(), kNSegs * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "segs");

    std::vector<int32_t> h_ids((size_t) kTotalRows * kCap, 0);
    std::vector<int32_t> h_steps((size_t) kTotalRows * k::kStepCount, 0);
    auto set_row = [&](int r, int64_t b0, int64_t nb) {
        h_steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) (nb * s.page_size);
        for (int64_t i = 0; i < nb * s.page_size; ++i) h_ids[(size_t) r * kCap + (size_t) i] = (int32_t) (b0 * s.page_size + i);
    };
    set_row(0, 0, 384);
    set_row(1, 384, 384);
    set_row(2, 0, 64);
    set_row(3, 100, 64);
    set_row(4, 200, 64);
    int32_t* d_ids = kvtest::dalloc<int32_t>(h_ids.size());
    int32_t* d_steps = kvtest::dalloc<int32_t>(h_steps.size());
    kvtest::ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
    kvtest::ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "steps");

    const k::QsaSegTable tab{d_slots, nullptr, d_segs, kTotalRows, kNSegs};
    k::kv_stream_resolve_shared_seg(map.m, tab, d_ids, d_steps, kCap, s, nullptr);
    kvtest::ck(cudaDeviceSynchronize(), "resolve 1");
    expect(check_invariants(map.m, d_pts), "invariants after initial asymmetric batch resolve");
    const k::KvStreamCounters c1 = k::kv_shared_counters(map.m);
    expect(!c1.overflow && c1.misses == 960, "initial misses == 960 without overflow");

    // Re-resolve same selection -> 0 misses (100% cache hit across hot + cold slots!).
    k::kv_stream_resolve_shared_seg(map.m, tab, d_ids, d_steps, kCap, s, nullptr);
    kvtest::ck(cudaDeviceSynchronize(), "resolve 2");
    const k::KvStreamCounters c2 = k::kv_shared_counters(map.m);
    expect(c2.misses == 960, "repeat batch resolve has 0 misses (hot slot retained >75% of shared pool)");

    // Spot-check bitwise parity across all 4 owners in the shared VRAM pool.
    for (int o = 0; o < kOwners; ++o) {
        std::vector<int32_t> pt(kBlocks);
        kvtest::ck(cudaMemcpy(pt.data(), d_pts[(size_t) o], kBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost), "pt");
        const int64_t b0 = o == 0 ? 0 : o == 1 ? 0 : o == 2 ? 100 : 200;
        const int64_t nb = o == 0 ? 768 : 64;
        for (int64_t b = b0; b < b0 + nb; b += 17) {
            expect(pt[(size_t) b] >= 0 && verify_block_in_vram(vram, pt[(size_t) b], hosts[(size_t) o], b, s, fmt),
                   "bitwise block match after batch resolve");
        }
    }

    // 2. Single-slot eviction of owner 1 -> owner 1 fully cleared, owners 0, 2, 3 untouched!
    expect(k::kv_shared_evict_slot(map.m, 1, nullptr), "evict slot 1");
    kvtest::ck(cudaDeviceSynchronize(), "sync evict 1");
    expect(check_invariants(map.m, d_pts), "invariants after evict slot 1");
    {
        std::vector<int32_t> pt0(kBlocks), pt1(kBlocks);
        kvtest::ck(cudaMemcpy(pt0.data(), d_pts[0], kBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost), "pt0");
        kvtest::ck(cudaMemcpy(pt1.data(), d_pts[1], kBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost), "pt1");
        int res0 = 0, res1 = 0;
        for (int32_t v : pt0) res0 += (v >= 0);
        for (int32_t v : pt1) res1 += (v >= 0);
        expect(res1 == 0 && res0 == 768, "evict slot 1 clears only slot 1 while keeping slot 0's 768 pages hot");
    }

    // 3. Cross-slot eviction via solo resolve on owner 2 (500 new blocks forces eviction of owner 0's cold pages).
    set_row(0, 400, 500);
    kvtest::ck(cudaMemcpy(d_ids, h_ids.data(), kCap * sizeof(int32_t), cudaMemcpyHostToDevice), "solo ids");
    kvtest::ck(cudaMemcpy(d_steps, h_steps.data(), k::kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice), "solo steps");
    k::kv_stream_resolve_shared_solo(map.m, 2, vram.attn(d_pts[2]), hosts[2].dev, fmt, d_ids, d_steps, 1, kCap, s, nullptr);
    kvtest::ck(cudaDeviceSynchronize(), "sync solo cross-slot evict");
    expect(check_invariants(map.m, d_pts), "invariants after solo cross-slot eviction");
    {
        std::vector<int32_t> pt2(kBlocks);
        kvtest::ck(cudaMemcpy(pt2.data(), d_pts[2], kBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost), "pt2");
        for (int64_t b = 400; b < 900; b += 19)
            expect(pt2[(size_t) b] >= 0 && verify_block_in_vram(vram, pt2[(size_t) b], hosts[2], b, s, fmt),
                   "solo cross-slot resolved blocks bitwise identical");
    }

    cudaFree(d_slots);
    cudaFree(d_segs);
    cudaFree(d_ids);
    cudaFree(d_steps);
    for (int32_t* p : d_pts) cudaFree(p);
    for (auto& h : hosts) h.free_all();
    vram.free_all();
    map.free_all();
    std::printf("kv_stream_shared_parity: RAM %s OK\n", label);
}

void test_disk_shared(int fmt, const char* label) {
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int kOwners = 4;
    constexpr int kQsaLayers = 2;
    constexpr int64_t kBlocks = 256;
    constexpr int64_t kRingBlocks = 64;
    constexpr int64_t kPhysSlots = 1024;
    constexpr int64_t kCap = 2048;

    const std::string dir =
        (std::filesystem::temp_directory_path() / ("basalt_kv_shared_disk_" + std::string(label))).string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    k::KvDiskBacking disk;
    std::string err;
    expect(disk.init(dir, kQsaLayers, kBlocks, s, err, kRingBlocks, 1024, fmt, kOwners), "disk.init multi-slot");

    // Check planned vs actual byte accounting for multi-slot KvDiskBacking.
    const k::KvDiskBytes planned = k::kv_disk_bytes(s, kQsaLayers, kBlocks, 1024, fmt, kOwners);
    const k::KvDiskBytes actual = disk.actual_bytes();
    expect(planned.pinned == actual.pinned && planned.vram == actual.vram, "multi-slot kv_disk_bytes matches actual");

    // Ground truth host pools + per-owner ring pools for layer 1 (test non-zero qsa_layer = 1!).
    const int test_layer = 1;
    std::vector<kvtest::Pools> truth(kOwners);
    std::vector<kvtest::Pools> rings(kOwners);
    std::vector<kvtest::Pools> rings_l0(kOwners);
    const int64_t flushed_per_owner[kOwners] = {192, 128, 0, 160};
    const int64_t valid_per_owner[kOwners] = {212, 144, 36, 160};   // [flushed, valid) live in circular ring

    const size_t block_elems = (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) s.head_dim;
    const size_t block_scales = block_elems / (size_t) k::KV_Q8_GROUP;

    for (int o = 0; o < kOwners; ++o) {
        truth[(size_t) o].alloc(kBlocks, s, true, 0, fmt);
        fill_owner_pool(truth[(size_t) o], o + 10, kBlocks, s, fmt);
        rings_l0[(size_t) o].alloc(kRingBlocks, s, true, kRingBlocks, fmt);
        rings[(size_t) o].alloc(kRingBlocks, s, true, kRingBlocks, fmt);

        const int s0 = o * kQsaLayers + 0;
        const int s1 = o * kQsaLayers + test_layer;
        if (fmt == k::kKvInt8) {
            expect(disk.register_layer(s0, rings_l0[(size_t) o].h_kq, rings_l0[(size_t) o].h_vq,
                                       rings_l0[(size_t) o].h_ks, rings_l0[(size_t) o].h_vs, err), "reg l0");
            expect(disk.register_layer(s1, rings[(size_t) o].h_kq, rings[(size_t) o].h_vq,
                                       rings[(size_t) o].h_ks, rings[(size_t) o].h_vs, err), "reg l1");
        } else {
            expect(disk.register_layer(s0, reinterpret_cast<int8_t*>(rings_l0[(size_t) o].h_kp),
                                       reinterpret_cast<int8_t*>(rings_l0[(size_t) o].h_vp), nullptr, nullptr, err), "reg l0");
            expect(disk.register_layer(s1, reinterpret_cast<int8_t*>(rings[(size_t) o].h_kp),
                                       reinterpret_cast<int8_t*>(rings[(size_t) o].h_vp), nullptr, nullptr, err), "reg l1");
        }

        // Populate ring & flush in chunks of <= kRingBlocks so ring never wraps.
        int64_t written = 0;
        while (written < flushed_per_owner[o]) {
            const int64_t batch = std::min<int64_t>(kRingBlocks, flushed_per_owner[o] - written);
            for (int64_t i = 0; i < batch; ++i) {
                const int64_t blk = written + i;
                const int64_t rslot = blk % kRingBlocks;
                if (fmt == k::kKvInt8) {
                    std::memcpy(rings[(size_t) o].h_kq + (size_t) rslot * block_elems,
                                truth[(size_t) o].h_kq + (size_t) blk * block_elems, block_elems);
                    std::memcpy(rings[(size_t) o].h_vq + (size_t) rslot * block_elems,
                                truth[(size_t) o].h_vq + (size_t) blk * block_elems, block_elems);
                    std::memcpy(rings[(size_t) o].h_ks + (size_t) rslot * block_scales,
                                truth[(size_t) o].h_ks + (size_t) blk * block_scales, block_scales * sizeof(uint16_t));
                    std::memcpy(rings[(size_t) o].h_vs + (size_t) rslot * block_scales,
                                truth[(size_t) o].h_vs + (size_t) blk * block_scales, block_scales * sizeof(uint16_t));
                } else {
                    std::memcpy(rings[(size_t) o].h_kp + (size_t) rslot * block_elems,
                                truth[(size_t) o].h_kp + (size_t) blk * block_elems, block_elems * sizeof(uint16_t));
                    std::memcpy(rings[(size_t) o].h_vp + (size_t) rslot * block_elems,
                                truth[(size_t) o].h_vp + (size_t) blk * block_elems, block_elems * sizeof(uint16_t));
                }
            }
            written += batch;
            expect(disk.flush_committed(s1, written, err), "flush_committed");
        }
        // Copy remaining un-flushed [flushed, valid) blocks into the circular ring.
        for (int64_t blk = flushed_per_owner[o]; blk < valid_per_owner[o]; ++blk) {
            const int64_t rslot = blk % kRingBlocks;
            if (fmt == k::kKvInt8) {
                std::memcpy(rings[(size_t) o].h_kq + (size_t) rslot * block_elems,
                            truth[(size_t) o].h_kq + (size_t) blk * block_elems, block_elems);
                std::memcpy(rings[(size_t) o].h_vq + (size_t) rslot * block_elems,
                            truth[(size_t) o].h_vq + (size_t) blk * block_elems, block_elems);
                std::memcpy(rings[(size_t) o].h_ks + (size_t) rslot * block_scales,
                            truth[(size_t) o].h_ks + (size_t) blk * block_scales, block_scales * sizeof(uint16_t));
                std::memcpy(rings[(size_t) o].h_vs + (size_t) rslot * block_scales,
                            truth[(size_t) o].h_vs + (size_t) blk * block_scales, block_scales * sizeof(uint16_t));
            } else {
                std::memcpy(rings[(size_t) o].h_kp + (size_t) rslot * block_elems,
                            truth[(size_t) o].h_kp + (size_t) blk * block_elems, block_elems * sizeof(uint16_t));
                std::memcpy(rings[(size_t) o].h_vp + (size_t) rslot * block_elems,
                            truth[(size_t) o].h_vp + (size_t) blk * block_elems, block_elems * sizeof(uint16_t));
            }
        }
    }

    kvtest::Pools vram;
    vram.alloc(kPhysSlots, s, false, 0, fmt);
    SharedMapAlloc map;
    map.alloc(kBlocks, kPhysSlots, kOwners);
    std::vector<int32_t*> d_pts(kOwners, nullptr);
    std::vector<k::QsaSegSlot> h_slots(kOwners);
    for (int o = 0; o < kOwners; ++o) {
        d_pts[(size_t) o] = kvtest::dalloc<int32_t>((size_t) kBlocks);
        expect(k::kv_shared_bind_owner(map.m, o, d_pts[(size_t) o]), "disk bind owner");
        k::QsaSegSlot& sl = h_slots[(size_t) o];
        sl.k_pool = vram.dev.k_pool; sl.v_pool = vram.dev.v_pool;
        sl.k_q = vram.dev.k_q; sl.v_q = vram.dev.v_q;
        sl.k_scale = vram.dev.k_scale; sl.v_scale = vram.dev.v_scale;
        sl.page_table = d_pts[(size_t) o];
        sl.host = rings[(size_t) o].dev;
    }
    expect(k::kv_shared_reset_all(map.m, nullptr), "disk reset all");
    kvtest::ck(cudaDeviceSynchronize(), "disk sync reset");

    k::QsaSegSlot* d_slots = kvtest::dalloc<k::QsaSegSlot>(kOwners);
    kvtest::ck(cudaMemcpy(d_slots, h_slots.data(), kOwners * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "d_slots");

    // Batch resolve spanning BOTH disk-flushed AND ring-resident blocks across all 4 owners simultaneously!
    std::vector<k::QsaSeg> h_segs = {
        {0, 0, 1, 0}, {1, 1, 1, 0}, {2, 2, 1, 0}, {3, 3, 1, 0}, {-1, 0, 0, 0}
    };
    k::QsaSeg* d_segs = kvtest::dalloc<k::QsaSeg>(h_segs.size());
    kvtest::ck(cudaMemcpy(d_segs, h_segs.data(), h_segs.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "d_segs");

    std::vector<int32_t> h_ids(4 * kCap, 0), h_steps(4 * k::kStepCount, 0);
    auto set_blocks = [&](int r, const std::vector<int64_t>& blks) {
        h_steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) (blks.size() * (size_t) s.page_size);
        for (size_t i = 0; i < blks.size(); ++i)
            for (int64_t c = 0; c < s.page_size; ++c)
                h_ids[(size_t) r * kCap + i * (size_t) s.page_size + (size_t) c] = (int32_t) (blks[i] * s.page_size + c);
    };
    std::vector<std::vector<int64_t>> sel(4);
    // Owner 0: disk [0..40) + ring [192..212)
    for (int64_t b = 0; b < 40; ++b) sel[0].push_back(b);
    for (int64_t b = 192; b < 212; ++b) sel[0].push_back(b);
    // Owner 1: scattered disk + ring [128..144)
    for (int64_t b = 5; b < 120; b += 3) sel[1].push_back(b);
    for (int64_t b = 128; b < 144; ++b) sel[1].push_back(b);
    // Owner 2: ring-only [0..36)
    for (int64_t b = 0; b < 36; ++b) sel[2].push_back(b);
    // Owner 3: disk-only [10..90)
    for (int64_t b = 10; b < 90; ++b) sel[3].push_back(b);
    for (int o = 0; o < 4; ++o) set_blocks(o, sel[(size_t) o]);

    int32_t* d_ids = kvtest::dalloc<int32_t>(h_ids.size());
    int32_t* d_steps = kvtest::dalloc<int32_t>(h_steps.size());
    kvtest::ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
    kvtest::ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "steps");

    const k::QsaSegTable tab{d_slots, nullptr, d_segs, 4, (int) h_segs.size()};
    k::kv_stream_resolve_shared_disk_seg(map.m, tab, disk.dev_for_batch(test_layer), test_layer, d_ids, d_steps, kCap, s, nullptr);
    kvtest::ck(cudaDeviceSynchronize(), "disk batch resolve");
    expect(!disk.has_error(), "disk batch resolve no error");
    expect(check_invariants(map.m, d_pts), "disk invariants after batch resolve");

    for (int o = 0; o < kOwners; ++o) {
        std::vector<int32_t> pt(kBlocks);
        kvtest::ck(cudaMemcpy(pt.data(), d_pts[(size_t) o], kBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost), "pt");
        for (int64_t b : sel[(size_t) o]) {
            expect(pt[(size_t) b] >= 0 && verify_block_in_vram(vram, pt[(size_t) b], truth[(size_t) o], b, s, fmt),
                   "multi-slot disk+ring resolved block bitwise identical");
        }
    }

    // Rewind slot 1 (partial block 50) & reset slot 2: verify slots 0 and 3 keep their flushed counts intact!
    bool rewound = false;
    expect(disk.prepare_slot_decode_pos(1, 50 * s.page_size + 2, s.page_size, rewound, err) && rewound, "rewind slot 1");
    expect(disk.flushed_blocks(1 * kQsaLayers + test_layer) == 50, "slot 1 rewound to 50");
    expect(disk.flushed_blocks(0 * kQsaLayers + test_layer) == 192 && disk.flushed_blocks(3 * kQsaLayers + test_layer) == 160,
           "rewind slot 1 leaves slots 0 and 3 intact");
    disk.reset_slot(2);
    expect(disk.flushed_blocks(0 * kQsaLayers + test_layer) == 192, "reset_slot(2) leaves slot 0 intact");

    // Solo disk resolve on owner 3 for disk blocks [100..150).
    std::vector<int64_t> solo_blks;
    for (int64_t b = 100; b < 150; ++b) solo_blks.push_back(b);
    set_blocks(0, solo_blks);
    kvtest::ck(cudaMemcpy(d_ids, h_ids.data(), kCap * sizeof(int32_t), cudaMemcpyHostToDevice), "solo disk ids");
    kvtest::ck(cudaMemcpy(d_steps, h_steps.data(), k::kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice), "solo disk steps");
    const int s3 = 3 * kQsaLayers + test_layer;
    k::kv_stream_resolve_shared_disk_solo(map.m, 3, vram.attn(d_pts[3]), rings[3].dev, disk.dev_for_layer(s3), s3,
                                          d_ids, d_steps, 1, kCap, s, nullptr);
    kvtest::ck(cudaDeviceSynchronize(), "solo disk resolve");
    expect(!disk.has_error(), "solo disk resolve no error");
    expect(check_invariants(map.m, d_pts), "invariants after solo disk resolve");
    {
        std::vector<int32_t> pt3(kBlocks);
        kvtest::ck(cudaMemcpy(pt3.data(), d_pts[3], kBlocks * sizeof(int32_t), cudaMemcpyDeviceToHost), "pt3");
        for (int64_t b : solo_blks)
            expect(pt3[(size_t) b] >= 0 && verify_block_in_vram(vram, pt3[(size_t) b], truth[3], b, s, fmt),
                   "solo disk resolved block bitwise identical");
    }

    disk.release();
    std::filesystem::remove_all(dir, ec);
    cudaFree(d_slots);
    cudaFree(d_segs);
    cudaFree(d_ids);
    cudaFree(d_steps);
    for (int32_t* p : d_pts) cudaFree(p);
    for (auto& h : truth) h.free_all();
    for (auto& h : rings) h.free_all();
    for (auto& h : rings_l0) h.free_all();
    vram.free_all();
    map.free_all();
    std::printf("kv_stream_shared_parity: Disk %s OK\n", label);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("kv_stream_shared_parity: no CUDA device, skipping\n");
        return 77;
    }
    test_ram_shared(k::kKvInt8, "int8");
    test_ram_shared(k::kKvF16, "fp16");
    test_disk_shared(k::kKvInt8, "int8");
    test_disk_shared(k::kKvF16, "fp16");
    if (g_fail != 0) {
        std::fprintf(stderr, "kv_stream_shared_parity: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("kv_stream_shared_parity: ALL PASS\n");
    return 0;
}
