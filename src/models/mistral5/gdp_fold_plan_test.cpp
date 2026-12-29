// src/models/mistral5/gdp_fold_plan_test.cpp - unit tests for the DeltaProduct folded settle state machine.
#include "models/mistral5/gdp_fold_plan.hpp"

#include <cstdio>

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

using namespace basalt::models::mistral5;

}  // namespace

int main() {
    constexpr int kSolo = 32;
    constexpr int kBatch = 16;

    // 1. Steady-state solo speculative decode: partial accept, full accept, lookup wide, 1-row inplace.
    {
        GdpFoldState st;
        auto p = plan_gdp_settle(st, 0, true, kSolo);
        check(p.ok && p.action == GdpSettleAction::Zero && !p.had_window, "pos=0 resets state");
        apply_gdp_settle(st, 0, p);

        // First solo window of 5 rows at pos 0.
        note_solo_window(st, 0, 5, kSolo);
        check(st.win_folded && !st.win_inplace && st.fold_pending == 0, "5-row solo window is folded");

        // Partial accept (3 of 5) with allow_fold=true defers commit.
        p = plan_gdp_settle(st, 3, true, kSolo);
        check(p.ok && p.action == GdpSettleAction::DeferFold && p.kept == 3 && p.stride == kSolo && !p.commit_conv && p.had_window,
              "solo partial accept defers commit");
        apply_gdp_settle(st, 3, p);
        check(st.win_rows == 0 && st.win_pos == 3 && st.fold_pending == 3 && st.fold_stride == kSolo,
              "deferred state records 3 pending rows");

        // Next solo window consumes fold_pending and runs 5 rows.
        note_solo_window(st, 3, 5, kSolo);
        check(st.fold_pending == 0 && st.win_pos == 3 && st.win_rows == 5 && st.win_folded,
              "next solo window consumes pending fold");

        // Full accept (5 of 5) with allow_fold=true ALSO defers commit (no gs_win_ copy!).
        p = plan_gdp_settle(st, 8, true, kSolo);
        check(p.ok && p.action == GdpSettleAction::DeferFold && p.kept == 5 && p.stride == kSolo && !p.commit_conv,
              "solo full accept defers commit");
        apply_gdp_settle(st, 8, p);
        check(st.fold_pending == 5 && st.win_pos == 8, "full accept leaves 5 pending rows");

        // Wide lookup window (24 rows) consumes fold_pending, then settles 19 rows deferred.
        note_solo_window(st, 8, 24, kSolo);
        p = plan_gdp_settle(st, 27, true, kSolo);
        check(p.ok && p.action == GdpSettleAction::DeferFold && p.kept == 19 && p.stride == kSolo,
              "wide solo lookup window defers 19 kept rows");
        apply_gdp_settle(st, 27, p);

        // 1-row solo window consumes pending 19 rows and updates state+conv in place.
        note_solo_window(st, 27, 1, kSolo);
        check(st.win_inplace && st.win_conv_inplace && !st.win_folded && st.fold_pending == 0,
              "1-row solo window updates state and conv in place");
        p = plan_gdp_settle(st, 28, true, kSolo);
        check(p.ok && p.action == GdpSettleAction::None && !p.commit_conv && p.had_window && p.kept == 1,
              "1-row solo settle requires no GPU state/conv work");
        apply_gdp_settle(st, 28, p);
        check(st.win_rows == 0 && st.win_pos == 28 && st.fold_pending == 0, "post-1-row state is clean");
    }

    // 2. Non-folding transitions (checkpoint / prefill / batch_reserve) MUST materialize gs_ and gconv_.
    {
        GdpFoldState st;
        note_solo_window(st, 10, 5, kSolo);

        // Full accept of a folded window with allow_fold=false MUST use CommitRecord (gs_win_ was never written!).
        auto p = plan_gdp_settle(st, 15, false, kSolo);
        check(p.ok && p.action == GdpSettleAction::CommitRecord && p.kept == 5 && p.stride == kSolo && p.commit_conv,
              "folded full accept with allow_fold=false commits from record, never gs_win");
        apply_gdp_settle(st, 15, p);
        check(st.win_rows == 0 && st.fold_pending == 0 && st.win_pos == 15, "materialized state is clean");

        // FlushFold: if fold_pending > 0 when win_rows == 0 and allow_fold=false.
        note_solo_window(st, 15, 5, kSolo);
        p = plan_gdp_settle(st, 18, true, kSolo);
        apply_gdp_settle(st, 18, p);
        check(st.fold_pending == 3, "3 pending before flush");
        auto pf = plan_gdp_settle(st, 18, false, kSolo);
        check(pf.ok && pf.action == GdpSettleAction::FlushFold && pf.kept == 3 && pf.stride == kSolo &&
                  pf.commit_conv && !pf.had_window,
              "allow_fold=false flushes pending fold without re-settling window");
        apply_gdp_settle(st, 18, pf);
        check(st.fold_pending == 0 && st.win_pos == 18, "flush clears fold_pending");

        // Calling settle again at same pos is a no-op.
        pf = plan_gdp_settle(st, 18, false, kSolo);
        check(pf.ok && pf.action == GdpSettleAction::None && !pf.commit_conv && !pf.had_window,
              "second settle at same pos is None");
    }

    // 3. Batch -> solo and solo -> batch interoperability (multi-slot server where solo_stride == kBatch).
    {
        GdpFoldState st;
        note_batch_window(st, 0, 4, kBatch);
        check(!st.win_folded && !st.win_inplace, "4-row batch window is non-folded");

        // Full accept of batch window even when next call is solo decode uses CommitFullWin (gs_win_ valid).
        auto p = plan_gdp_settle(st, 4, true, kBatch);
        check(p.ok && p.action == GdpSettleAction::CommitFullWin && p.kept == 4 && p.commit_conv,
              "batch full accept uses CommitFullWin");
        apply_gdp_settle(st, 4, p);

        // Partial accept of batch window uses CommitRecord.
        note_batch_window(st, 4, 4, kBatch);
        p = plan_gdp_settle(st, 6, true, kBatch);
        check(p.ok && p.action == GdpSettleAction::CommitRecord && p.kept == 2 && p.stride == kBatch && p.commit_conv,
              "batch partial accept uses CommitRecord");
        apply_gdp_settle(st, 6, p);

        // Solo window followed by batch_reserve (allow_fold=false) materializes before batch runs.
        note_solo_window(st, 6, 4, kBatch);
        p = plan_gdp_settle(st, 10, false, kBatch);
        check(p.ok && p.action == GdpSettleAction::CommitRecord && p.kept == 4 && p.stride == kBatch && p.commit_conv,
              "solo->batch full accept materializes via CommitRecord");
        apply_gdp_settle(st, 10, p);

        // 1-row batch window updates both state and conv in place.
        note_batch_window(st, 10, 1, kBatch);
        p = plan_gdp_settle(st, 11, false, kBatch);
        check(p.ok && p.action == GdpSettleAction::None && !p.commit_conv && p.had_window,
              "1-row batch window needs no state/conv commit");
        apply_gdp_settle(st, 11, p);
    }

    // 4. Error cases: out-of-range positions rejected without corrupting state.
    {
        GdpFoldState st;
        note_solo_window(st, 10, 5, kSolo);
        check(!plan_gdp_settle(st, 10, true, kSolo).ok, "kept == 0 rejected");
        check(!plan_gdp_settle(st, 16, true, kSolo).ok, "kept > win_rows rejected");
        note_settled_pos(st, 10);
        check(!plan_gdp_settle(st, 11, true, kSolo).ok, "settled pos mismatch rejected");
        check(plan_gdp_settle(st, 10, true, kSolo).ok, "settled pos match accepted");
    }

    if (g_fail) return 1;
    std::printf("PASS mistral5_gdp_fold_plan_test\n");
    return 0;
}
