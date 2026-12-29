// src/models/mistral5/gdp_fold_plan.hpp - state machine for deferred (folded) solo DeltaProduct window commits.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

enum class GdpSettleAction : uint8_t {
    None,           ///< nothing to do for GDP state (already settled or 1-row updated in place)
    Zero,           ///< pos == 0: zero gs_ and gconv_
    DeferFold,      ///< defer kept rows into fold_pending so the next solo window commits them inside scan+conv
    FlushFold,      ///< win_rows == 0 with fold_pending > 0 and !allow_fold: materialize pending fold now
    CommitRecord,   ///< materialize via gdp_commit (and gdp_conv_commit when commit_conv)
    CommitFullWin,  ///< materialize full non-folded window via swap/copy of gs_win_ (and gdp_conv_commit when commit_conv)
};

struct GdpFoldState {
    int64_t win_pos = 0;
    int win_rows = 0;
    int win_rec_stride = 0;
    bool win_inplace = false;
    bool win_conv_inplace = false;
    bool win_folded = false;
    int fold_pending = 0;
    int fold_stride = 0;
};

struct GdpSettlePlan {
    bool ok = true;
    GdpSettleAction action = GdpSettleAction::None;
    int kept = 0;           ///< kept rows from the window (or pending rows for FlushFold)
    int stride = 0;         ///< record stride in rows for gdp_commit / gdp_conv_commit
    bool commit_conv = false;
    bool had_window = false;
};

/// Plan how Session::settle(pos) updates the DeltaProduct state given the current fold state.
/// When `allow_fold` is true, a folded solo window's kept rows are deferred to the next solo forward
/// (skipping gdp_commit, gs_win_ copy, and gdp_conv_commit); when false (checkpoints, prompts, batch),
/// any deferred or un-committed window is materialized into gs_ and gconv_.
inline GdpSettlePlan plan_gdp_settle(const GdpFoldState& st, int64_t pos, bool allow_fold, int solo_stride) {
    GdpSettlePlan p;
    if (pos == 0) {
        p.action = GdpSettleAction::Zero;
        return p;
    }
    if (st.win_rows == 0) {
        if (pos != st.win_pos) {
            p.ok = false;
            return p;
        }
        if (!allow_fold && st.fold_pending > 0) {
            p.action = GdpSettleAction::FlushFold;
            p.kept = st.fold_pending;
            p.stride = st.fold_stride;
            p.commit_conv = true;
        }
        return p;
    }
    const int64_t kept = pos - st.win_pos;
    if (kept < 1 || kept > st.win_rows) {
        p.ok = false;
        return p;
    }
    const int n = (int) kept;
    p.kept = n;
    p.stride = st.win_rec_stride;
    p.had_window = true;
    if (st.win_inplace) {
        p.action = GdpSettleAction::None;
        p.commit_conv = !st.win_conv_inplace;
        return p;
    }
    if (allow_fold && st.win_folded && st.win_rec_stride == solo_stride) {
        p.action = GdpSettleAction::DeferFold;
        p.commit_conv = false;
        return p;
    }
    if (n < st.win_rows || st.win_folded) {
        p.action = GdpSettleAction::CommitRecord;
        p.commit_conv = !st.win_conv_inplace;
        return p;
    }
    p.action = GdpSettleAction::CommitFullWin;
    p.commit_conv = !st.win_conv_inplace;
    return p;
}

inline void apply_gdp_settle(GdpFoldState& st, int64_t pos, const GdpSettlePlan& p) {
    if (!p.ok) return;
    if (p.action == GdpSettleAction::Zero) {
        st = GdpFoldState{};
        return;
    }
    if (p.action == GdpSettleAction::FlushFold) {
        st.fold_pending = 0;
        st.fold_stride = 0;
        return;
    }
    if (p.action == GdpSettleAction::DeferFold) {
        st.win_pos = pos;
        st.win_rows = 0;
        st.win_rec_stride = 0;
        st.win_inplace = false;
        st.win_conv_inplace = false;
        st.win_folded = false;
        st.fold_pending = p.kept;
        st.fold_stride = p.stride;
        return;
    }
    if (p.had_window) {
        st.win_pos = pos;
        st.win_rows = 0;
        st.win_rec_stride = 0;
        st.win_inplace = false;
        st.win_conv_inplace = false;
        st.win_folded = false;
    }
}

inline void note_solo_window(GdpFoldState& st, int64_t pos0, int rows, int solo_stride) {
    st.fold_pending = 0;
    st.fold_stride = 0;
    st.win_pos = pos0;
    st.win_rows = rows;
    st.win_rec_stride = solo_stride;
    st.win_inplace = (rows == 1);
    st.win_conv_inplace = (rows == 1);
    st.win_folded = (rows > 1);
}

inline void note_batch_window(GdpFoldState& st, int64_t pos0, int rows, int batch_stride) {
    st.fold_pending = 0;
    st.fold_stride = 0;
    st.win_pos = pos0;
    st.win_rows = rows;
    st.win_rec_stride = batch_stride;
    st.win_inplace = (rows == 1);
    st.win_conv_inplace = (rows == 1);
    st.win_folded = false;
}

inline void note_settled_pos(GdpFoldState& st, int64_t pos) {
    st = GdpFoldState{};
    st.win_pos = pos;
}

}  // namespace basalt::models::mistral5
