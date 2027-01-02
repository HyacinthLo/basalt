// src/models/mistral5/kv_stream_plan_test.cpp - host tests for shared SdsaKvStream slot sizing and VRAM budgeting.
#include "basalt/models/mistral5/kv_stream.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace basalt::models::mistral5;

    // Flash 422B at 1M context: 12 SDSA FP8 layers (528 B/row) + 1 MTP BF16 layer (1024 B/row), top_k=2048.
    constexpr int64_t kCtx1M = 1048576;
    constexpr int kTopK = 2048;

    // Solo slot (n_owners = 1): 16,384 SDSA slots + 8,192 MTP slots, elastic page_table lives in PooledKv.
    const SdsaKvStreamPlan p_sdsa1 = plan_sdsa_kv_stream(kCtx1M, kTopK, kv_row_bytes(KvFmt::Fp8), false, 1);
    const SdsaKvStreamPlan p_mtp1 = plan_sdsa_kv_stream(kCtx1M, kTopK, kv_row_bytes(KvFmt::Bf16), true, 1);
    expect(p_sdsa1.n_slots == kSdsaStreamDefaultSlots, "solo SDSA 1M uses 16384 slots");
    expect(p_sdsa1.max_resolve_rows == 8, "solo SDSA 16384 slots holds 8 disjoint top_k=2048 rows without overflow");
    expect(p_sdsa1.max_resolve_rows * kTopK <= p_sdsa1.n_slots, "solo SDSA overflow-proof invariant");
    expect(p_sdsa1.n_slots >= kSdsaStreamMinSlots, "solo SDSA slots >= resolve block size");
    expect(p_mtp1.n_slots == kSdsaStreamMtpSlots, "solo MTP 1M uses 8192 slots");
    expect(p_mtp1.max_resolve_rows == 4, "solo MTP 8192 slots holds 4 disjoint top_k=2048 rows without overflow");

    const uint64_t vram_solo = sdsa_kv_stream_vram_bytes(12, true, KvFmt::Fp8, kCtx1M, kTopK, 64, 1);
    const uint64_t host_1m = (12ull * kv_row_bytes(KvFmt::Fp8) + kv_row_bytes(KvFmt::Bf16)) * (uint64_t) kCtx1M;
    expect(vram_solo < (120ull << 20), "solo shared pool VRAM stays under 120 MiB (elastic page_table in PooledKv)");
    expect(vram_solo * 60 < host_1m, "solo shared pool is >60x smaller than 7.19 GiB full KV");

    // 4-slot shared pool (n_owners = 4): 32,768 SDSA slots (16 batch rows in 1 epoch) + 8,192 MTP slots (4 draft rows).
    const SdsaKvStreamPlan p_sdsa4 = plan_sdsa_kv_stream(kCtx1M, kTopK, kv_row_bytes(KvFmt::Fp8), false, 4);
    const SdsaKvStreamPlan p_mtp4 = plan_sdsa_kv_stream(kCtx1M, kTopK, kv_row_bytes(KvFmt::Bf16), true, 4);
    expect(p_sdsa4.n_slots == kSdsaStreamSharedBatchSlots, "4-slot shared SDSA uses 32768 slots");
    expect(p_sdsa4.max_resolve_rows == 16, "4-slot shared SDSA covers 4 x 4 = 16 batch rows in one epoch");
    expect(p_sdsa4.max_resolve_rows * kTopK <= p_sdsa4.n_slots, "4-slot SDSA overflow-proof invariant");
    expect(p_mtp4.n_slots == kSdsaStreamMtpSlots, "4-slot shared MTP uses 8192 slots (4 draft rows in one epoch)");
    expect(p_mtp4.max_resolve_rows == 4, "4-slot MTP covers 4 draft rows in one epoch");

    const uint64_t vram_4slot = sdsa_kv_stream_vram_bytes(12, true, KvFmt::Fp8, kCtx1M, kTopK, 64, 4);
    expect(vram_4slot < (230ull << 20), "4-slot shared pool VRAM stays under 230 MiB (vs ~654 MiB per-slot)");
    expect(vram_4slot < 2 * vram_solo + (16ull << 20), "4-slot shared pool scales sub-linearly vs 4x per-slot");

    // 8-slot shared pool: MTP expands up to kSdsaStreamMtpMaxSlots (16384 = 8 draft rows in one epoch).
    const SdsaKvStreamPlan p_mtp8 = plan_sdsa_kv_stream(kCtx1M, kTopK, kv_row_bytes(KvFmt::Bf16), true, 8);
    expect(p_mtp8.n_slots == kSdsaStreamMtpMaxSlots, "8-slot shared MTP scales up to 16384 slots");
    expect(p_mtp8.max_resolve_rows == 8, "8-slot shared MTP holds 8 draft rows in one epoch");

    // Small context (4K solo): clamps to 4096 while preserving >= top_k and >= kSdsaStreamMinSlots.
    const SdsaKvStreamPlan p_4k = plan_sdsa_kv_stream(4096, kTopK, kv_row_bytes(KvFmt::Fp8), false, 1);
    expect(p_4k.n_slots == 4096, "4K solo context caps slots at 4096");
    expect(p_4k.max_resolve_rows == 2, "4K solo context allows 2 disjoint top_k=2048 rows");

    // Small context across 4 slots (4 * 4K = 16K total positions): clamps shared slots to 16384.
    const SdsaKvStreamPlan p_4k4 = plan_sdsa_kv_stream(4096, kTopK, kv_row_bytes(KvFmt::Fp8), false, 4);
    expect(p_4k4.n_slots == 16384, "4K x 4 slots caps shared slots at 16384");

    // Tiny context (1K < top_k=2048): guarantees at least top_k rounded to 1024 so single-row resolve fits.
    const SdsaKvStreamPlan p_1k = plan_sdsa_kv_stream(1024, kTopK, kv_row_bytes(KvFmt::Fp8), false, 1);
    expect(p_1k.n_slots == 2048, "1K context keeps at least top_k slots");
    expect(p_1k.max_resolve_rows == 1, "1K context allows 1 row per resolve");

    if (g_fail) return 1;
    std::printf("PASS mistral5_kv_stream_plan_test (solo=%.1f MiB, 4-slot shared=%.1f MiB vs 1M host=%.1f MiB)\n",
                (double) vram_solo / 1048576.0, (double) vram_4slot / 1048576.0, (double) host_1m / 1048576.0);
    return 0;
}
