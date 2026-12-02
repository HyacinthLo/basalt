// src/models/deepseek41/prefill_plan_test.cpp - the prompt chunk choice and the cache give-back rule (host only).
#include "models/deepseek41/prefill_plan.hpp"

#include <cstdio>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    constexpr uint64_t GiB = 1ull << 30;
    // a read's rows left short: nothing from one window before its stop on reads one, at the last layer either
    {
        constexpr int kLayers = 40, kSkip = 20, kWin = 128;
        constexpr int64_t kStop = 100000;
        const int64_t cut = far_below(kStop, kLayers, kSkip, kWin);
        const int64_t whole = whole_from(kStop, kWin);
        CHECK(cut == kStop - 2668);
        // the last layer's input is wrong below this; a token at `whole` reads its window from whole - (kWin - 1)
        CHECK(whole - (kWin - 1) >= cut + (kLayers - 1 - kSkip) * (kWin - 1));
        CHECK(whole_from(50, kWin) == 0);
        // saves and resumes: at the stop and past it, not inside the part
        CHECK(may_save(kStop, whole) && may_save(kStop + 7, whole) && may_save(whole, whole));
        CHECK(!may_save(whole - 1, whole) && !may_save(cut, whole) && !may_save(cut - 1, whole));
        CHECK(may_resume(kStop, kStop, whole) && may_resume(whole, kStop, whole));
        CHECK(!may_resume(whole - 1, kStop, whole) && !may_resume(cut, kStop, whole) && !may_resume(1, kStop, whole));
        // forward through the part, and a new sequence, need nothing behind them
        CHECK(may_resume(cut, cut, whole) && may_resume(0, kStop, whole));
    }
    Dims d;
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 256; d.n_ff_exp = 2304; d.engram_cols = 8 * 256;
    d.expert_blob_bytes = 6ull << 20;

    CHECK(per_token_bytes(d) > 0 && fixed_bytes(d, 1024) > 0);
    CHECK(workspace_bytes(d, 8192) - workspace_bytes(d, 4096) == per_token_bytes(d) * 4096);
    // a short chunk's launches hold its rows only; the long ones are capped
    CHECK(stage_rows(6, 256) == kShortChunk * 6 && stage_rows(6, 1024) == kShortChunk * 6);
    CHECK(stage_rows(6, 2048) == 2048 * 6 && stage_rows(6, 16384) == kStageRows);
    CHECK(fixed_bytes(d, 1024) < fixed_bytes(d, 4096));

    constexpr int kLong = 1 << 20;   // tokens of a prompt longer than any chunk
    // plenty of memory: the full chunk
    Fit f = plan_chunk(d, 24 * GiB, kMargin, kLong);
    CHECK(f.chunk == kMaxChunk && f.error.empty());
    // less memory: a smaller power-of-two fraction whose workspaces, staged groups and margin fit
    const uint64_t w4096 = chunk_bytes(d, 4096, kLong) + kMargin;
    f = plan_chunk(d, w4096, kMargin, kLong);
    CHECK(f.chunk == 4096);
    f = plan_chunk(d, w4096 - 1, kMargin, kLong);
    CHECK(f.chunk == 2048);
    // never below the least chunk, with a message naming the memory
    f = plan_chunk(d, 1 * GiB, kMargin, kLong);
    CHECK(f.chunk == 0 && f.error.find("not enough free device memory") != std::string::npos);
    f = plan_chunk(d, 0, 0, kLong);
    CHECK(f.chunk == 0 && !f.error.empty());
    // an explicit range
    f = plan_chunk(d, 24 * GiB, kMargin, kLong, 1024, 512);
    CHECK(f.chunk == 1024);
    // a prompt a smaller chunk holds takes that one
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 554).chunk == 1024);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2).chunk == kMaxChunk / 2);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2 + 1).chunk == kMaxChunk);
    // the staged groups count from the pairs a chunk of this prompt holds
    CHECK(chunk_bytes(d, 1024, 554) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 1024, 5000) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 16384, 20000) == workspace_bytes(d, 16384) + ahead_bytes(d));
    // a chunk that fits only without its staged groups does not fit
    const int64_t pairs_chunk = (kAheadPairs + d.n_used - 1) / d.n_used;
    CHECK(chunk_bytes(d, (int) pairs_chunk, kLong) == workspace_bytes(d, (int) pairs_chunk) + ahead_bytes(d));
    CHECK(plan_chunk(d, workspace_bytes(d, 16384) + kMargin, kMargin, kLong).chunk < 16384);
    // the batched attention is a prompt workspace: it counts in every chunk, so the room a tier leaves beside a short
    // read (the short chunk's workspaces and kShortMargin) holds it, and a chunk is never planned without it
    {
        Dims a = d;
        a.attn_fixed_bytes = 600ull << 20;
        a.attn_token_bytes = 10272;
        CHECK(workspace_bytes(a, kShortChunk) ==
              workspace_bytes(d, kShortChunk) + a.attn_fixed_bytes + a.attn_token_bytes * kShortChunk);
        CHECK(workspace_bytes(a, 8192) - workspace_bytes(a, 4096) == per_token_bytes(a) * 4096);
        CHECK(plan_chunk(a, workspace_bytes(a, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk == kShortChunk);
        CHECK(plan_chunk(a, workspace_bytes(d, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk < kShortChunk);
    }

    // give-back: a short context keeps what it has; a long one drops to the kept positions
    const std::vector<int> ratios = {2, 2, 2, 1};
    CHECK(keep_positions(1000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 1000);
    CHECK(keep_positions(kKeepPositions, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(kKeepPositions + 4096, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions + 4096);   // too little to free
    CHECK(keep_positions(700000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(1048576, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);

    // Engram ahead-staging: each card holds one rows_all slot, so a later Engram layer on that card must never
    // overwrite an earlier unconsumed layer's staged rows (#1134), nor skip past an unready earlier layer on that card.
    {
        auto simulate = [&](const std::vector<int>& layers, int n_run, int n_cards, int xcut,
                            const std::vector<int>& ready_at, std::vector<int>& staged_at) {
            const std::vector<size_t> order = engram_order(layers, n_run);
            std::vector<uint8_t> staged(layers.size(), 0);
            std::vector<uint8_t> consumed(layers.size(), 0);
            std::vector<int> slot_owner((size_t) n_cards, -1);   // currently holding rows_all on each card
            std::vector<uint8_t> slot_busy((size_t) n_cards, 0); // 1 while staged and not yet consumed
            staged_at.assign(layers.size(), -1);
            auto card_of = [&](int l) { return n_cards > 1 && l >= xcut ? 1 : 0; };
            auto stage_one = [&](size_t k, int il) {
                const int c = card_of(layers[k]);
                CHECK(!slot_busy[(size_t) c]);   // must never overwrite an unconsumed staged layer on this card
                slot_owner[(size_t) c] = (int) k;
                slot_busy[(size_t) c] = 1;
                staged[k] = 1;
                staged_at[k] = il;
            };
            for (int il = 0; il < n_run; ++il) {
                for (size_t k = 0; k < layers.size(); ++k) {
                    if (layers[k] != il) continue;
                    if (!staged[k]) stage_one(k, il);
                    const int c = card_of(il);
                    CHECK(slot_owner[(size_t) c] == (int) k);   // layer consumes its own rows, never another layer's
                    slot_busy[(size_t) c] = 0;
                    consumed[k] = 1;
                }
                const std::vector<size_t> ready_k = engram_ahead_ready(
                    order, layers, n_cards, il, staged, consumed, card_of,
                    [&](size_t k) { return ready_at[k] <= il; });
                for (size_t nk : ready_k) stage_one(nk, il);
            }
            for (size_t k : order) CHECK(consumed[k] == 1);
        };

        std::vector<int> staged_at;
        // #1134 regression: DeepSeek-V4.1 has two Engram layers on card 0 ({1, 15}), both ready at il = 0 (small prompt,
        // page cache, --ple-io ram, or chunk 2+ via ahead_ reads). Layer 1 stages at il = 0; layer 15 must NOT stage
        // until layer 1 has been consumed at il = 1.
        simulate({1, 15}, 40, 1, 0, {0, 0}, staged_at);
        CHECK(staged_at[0] == 0 && staged_at[1] == 1);

        // Two Engram layers separated from il = 0 ({2, 15}): il = 1 must not clobber layer 2 before il = 2 consumes it.
        simulate({2, 15}, 40, 1, 0, {0, 0}, staged_at);
        CHECK(staged_at[0] == 0 && staged_at[1] == 2);

        // Out-of-order readiness on one card: layer 15 ready at il = 0 while layer 1 is slow (ready at il = 5).
        // Layer 15 must NOT skip ahead of layer 1; layer 1 stages on-demand at il = 1, then layer 15 stages at il = 1.
        simulate({1, 15}, 40, 1, 0, {5, 0}, staged_at);
        CHECK(staged_at[0] == 1 && staged_at[1] == 1);

        // Unsorted metadata ({15, 1}) on one card: behaves identically in layer order.
        simulate({15, 1}, 40, 1, 0, {0, 0}, staged_at);
        CHECK(staged_at[1] == 0 && staged_at[0] == 1);

        // Split mode (2 cards, xcut = 15): layer 1 on card 0 and layer 15 on card 1 stage independently at il = 0.
        simulate({1, 15}, 40, 2, 15, {0, 0}, staged_at);
        CHECK(staged_at[0] == 0 && staged_at[1] == 0);

        // Split mode with slow card 0 read: card 1 still stages layer 15 at il = 0 without waiting for card 0.
        simulate({1, 15}, 40, 2, 15, {5, 0}, staged_at);
        CHECK(staged_at[0] == 1 && staged_at[1] == 0);

        // Split mode with 2 Engram layers per card ({1, 5} on card 0, {15, 20} on card 1): each card serializes its own
        // pair while both cards run independently.
        simulate({1, 5, 15, 20}, 40, 2, 10, {0, 0, 0, 0}, staged_at);
        CHECK(staged_at[0] == 0 && staged_at[1] == 1 && staged_at[2] == 0 && staged_at[3] == 15);

        // Engram at layer 0 ({0, 15}): layer 0 stages on-demand at il = 0, then layer 15 stages ahead right after it.
        simulate({0, 15}, 40, 1, 0, {0, 0}, staged_at);
        CHECK(staged_at[0] == 0 && staged_at[1] == 0);

        // Duplicate layer entry ({1, 1}) and n_run cutoff (n_run = 10 skips layer 15).
        simulate({1, 1}, 10, 1, 0, {0, 0}, staged_at);
        CHECK(staged_at[0] == 0 && staged_at[1] == 1);
        simulate({1, 15}, 10, 1, 0, {0, 0}, staged_at);
        CHECK(staged_at[0] == 0 && staged_at[1] == -1);
    }

    if (g_fail) return 1;
    std::printf("prefill_plan_test: ok\n");
    return 0;
}
