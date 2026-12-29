// src/models/mistral5/kv_stream_plan_test.cpp - host tests for SdsaKvStream slot sizing and VRAM budgeting.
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
    const SdsaKvStreamPlan p_sdsa = plan_sdsa_kv_stream(kCtx1M, kTopK, kv_row_bytes(KvFmt::Fp8), false);
    const SdsaKvStreamPlan p_mtp = plan_sdsa_kv_stream(kCtx1M, kTopK, kv_row_bytes(KvFmt::Bf16), true);

    expect(p_sdsa.n_slots == kSdsaStreamDefaultSlots, "SDSA 1M uses default 16384 slots");
    expect(p_sdsa.max_resolve_rows == 8, "SDSA 16384 slots holds 8 disjoint top_k=2048 rows without overflow");
    expect(p_sdsa.max_resolve_rows * kTopK <= p_sdsa.n_slots, "SDSA max_resolve_rows overflow-proof invariant");
    expect(p_sdsa.n_slots >= kSdsaStreamMinSlots, "SDSA slots >= resolve block size");
    expect(p_mtp.n_slots == kSdsaStreamMtpSlots, "MTP 1M uses 8192 slots");
    expect(p_mtp.max_resolve_rows == 4, "MTP 8192 slots holds 4 disjoint top_k=2048 rows without overflow");
    expect(p_mtp.max_resolve_rows * kTopK <= p_mtp.n_slots, "MTP max_resolve_rows overflow-proof invariant");

    const uint64_t vram_1m = sdsa_kv_stream_vram_bytes(12, true, KvFmt::Fp8, kCtx1M, kTopK, 64);
    const uint64_t host_1m = (12ull * kv_row_bytes(KvFmt::Fp8) + kv_row_bytes(KvFmt::Bf16)) * (uint64_t) kCtx1M;
    expect(vram_1m < (200ull << 20), "1M SdsaKvStream VRAM stays under 200 MiB");
    expect(vram_1m * 40 < host_1m, "1M SdsaKvStream is >40x smaller than 7.19 GiB full KV");

    // Small context (e.g. 4K test): clamps to context size while preserving >= top_k and >= kSdsaStreamMinSlots.
    const SdsaKvStreamPlan p_4k = plan_sdsa_kv_stream(4096, kTopK, kv_row_bytes(KvFmt::Fp8), false);
    expect(p_4k.n_slots == 4096, "4K context caps slots at 4096");
    expect(p_4k.max_resolve_rows == 2, "4K context allows 2 disjoint top_k=2048 rows");

    // Tiny context (1K < top_k=2048): still guarantees at least top_k rounded to 1024 so single-row resolve fits.
    const SdsaKvStreamPlan p_1k = plan_sdsa_kv_stream(1024, kTopK, kv_row_bytes(KvFmt::Fp8), false);
    expect(p_1k.n_slots == 2048, "1K context keeps at least top_k slots");
    expect(p_1k.max_resolve_rows == 1, "1K context allows 1 row per resolve");

    // 256K context: metadata shrinks 4x vs 1M.
    const uint64_t vram_256k = sdsa_kv_stream_vram_bytes(12, true, KvFmt::Fp8, 262144, kTopK, 64);
    expect(vram_256k < vram_1m, "256K VRAM smaller than 1M VRAM");

    if (g_fail) return 1;
    std::printf("PASS mistral5_kv_stream_plan_test (1M VRAM=%.1f MiB vs host=%.1f MiB)\n",
                (double) vram_1m / 1048576.0, (double) host_1m / 1048576.0);
    return 0;
}
