// src/models/mistral5/scan_fork_plan_test.cpp - CUDA-free host tests for prompt scan-fork buffer placement.
#include "models/mistral5/scan_fork_plan.hpp"
#include "models/mistral5/kv_stage_plan.hpp"

#include <cstdint>
#include <cstdio>

namespace {

using basalt::core::cuda_malloc_bytes;
using basalt::models::mistral5::ScanForkMode;
using basalt::models::mistral5::ScanForkPlan;
using basalt::models::mistral5::plan_scan_fork;
using basalt::models::mistral5::scan_fork_align256;

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_placement_tiers() {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kXq = 660 * kMiB;
    constexpr uint64_t kEx = 480 * kMiB;
    const uint64_t xq_off = scan_fork_align256(kXq);
    const uint64_t ex_n = scan_fork_align256(kEx);
    const uint64_t slab_own = cuda_malloc_bytes(xq_off + kEx);
    const uint64_t xq_own = cuda_malloc_bytes(kXq);
    const uint64_t loan = 2048 * kMiB;

    // 1. Spare-first: both buffers fit in spare VRAM; entire loan remains untouched.
    {
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, loan, slab_own);
        check(p.mode == ScanForkMode::Owned, "spare >= slab_own picks Owned");
        check(p.loan_used == 0 && p.untouched == loan, "Owned leaves entire loan untouched");
        check(p.xq_offset == xq_off && p.slab_bytes == xq_off + kEx, "Owned slab layout matches alignment");
    }

    // 2. OwnedPlusLoan: xq_h in spare VRAM, ex_rows spills into tail of loan.
    {
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, loan, slab_own - 1);
        check(p.mode == ScanForkMode::OwnedPlusLoan, "spare below slab_own picks OwnedPlusLoan");
        check(p.loan_used == ex_n, "OwnedPlusLoan carves aligned ex_rows from loan");
        check(p.ex_loan_offset + p.ex_bytes <= loan, "OwnedPlusLoan ex_rows stays within loan");
        check(p.untouched == p.ex_loan_offset && p.untouched + p.loan_used == loan,
              "OwnedPlusLoan untouched prefix is strictly disjoint");
    }

    // 3. Loan: spare cannot fit xq_h, both buffers spill into tail of loan.
    {
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, loan, xq_own - 1);
        check(p.mode == ScanForkMode::Loan, "tight spare picks Loan");
        check(p.loan_used == xq_off + ex_n, "Loan carves aligned xq_h + ex_rows");
        check(p.xq_loan_offset + kXq <= p.ex_loan_offset, "Loan xq_h and ex_rows are disjoint");
        check(p.ex_loan_offset + kEx <= loan, "Loan ex_rows stays within loan");
        check(p.untouched == p.xq_loan_offset && p.untouched + p.loan_used == loan,
              "Loan untouched prefix is strictly disjoint");
    }

    // 4. Unaligned loan_pool rounds loan_end down to 256 bytes so carved offsets stay aligned and in range.
    {
        const uint64_t unaligned_loan = xq_off + ex_n + 137;
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, unaligned_loan, 0);
        check(p.mode == ScanForkMode::Loan, "unaligned loan still fits exact 256B-aligned pair");
        check((p.xq_loan_offset & 255u) == 0 && (p.ex_loan_offset & 255u) == 0,
              "unaligned loan keeps both offsets 256B-aligned");
        check(p.ex_loan_offset + kEx <= unaligned_loan, "unaligned loan stays strictly inside loan_pool");
        check(p.untouched == p.xq_loan_offset && p.untouched == 0, "unaligned loan untouched prefix stays exact");
    }

    // 5. OwnedPlusLoan with unaligned loan_pool stays aligned and strictly inside loan_pool.
    {
        const uint64_t unaligned_loan = ex_n + 137;
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, unaligned_loan, xq_own);
        check(p.mode == ScanForkMode::OwnedPlusLoan, "OwnedPlusLoan fits exact 256B-aligned ex_rows in unaligned loan");
        check((p.ex_loan_offset & 255u) == 0, "OwnedPlusLoan keeps ex_loan_offset 256B-aligned");
        check(p.ex_loan_offset + kEx <= unaligned_loan, "OwnedPlusLoan ex_rows stays inside unaligned loan_pool");
        check(p.untouched == p.ex_loan_offset && p.untouched == 0,
              "OwnedPlusLoan untouched prefix stays exact on unaligned loan");
    }

    // 6. Boundary: spare fits xq_h, but loan_end < ex_n falls through to None.
    {
        const uint64_t short_loan = ex_n - 1;
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, short_loan, xq_own);
        check(p.mode == ScanForkMode::None && p.loan_used == 0 && p.untouched == short_loan,
              "OwnedPlusLoan falls through to None when loan_end < ex_n");
    }

    // 7. Boundary: loan_pool one byte below aligned xq_off + ex_n skips Loan cleanly.
    {
        const uint64_t short_loan = xq_off + ex_n - 1;
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, short_loan, 0);
        check(p.mode == ScanForkMode::None && p.loan_used == 0 && p.untouched == short_loan,
              "Loan skips when loan_end < loan_fork_b");
    }
}

void test_skip_cases() {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kXq = 660 * kMiB;
    constexpr uint64_t kEx = 480 * kMiB;
    const uint64_t loan = 1000 * kMiB;

    // Without input aliasing.
    const ScanForkPlan no_alias = plan_scan_fork(false, false, kXq, kEx, 4096 * kMiB, 4096 * kMiB);
    check(no_alias.mode == ScanForkMode::None && no_alias.loan_used == 0 && no_alias.untouched == 4096 * kMiB,
          "no inp_alias skips scan fork");

    // External VRAM loan (boundary_ >= 0) stays completely untouched.
    const ScanForkPlan ext = plan_scan_fork(true, true, kXq, kEx, 4096 * kMiB, 4096 * kMiB);
    check(ext.mode == ScanForkMode::None && ext.loan_used == 0 && ext.untouched == 4096 * kMiB,
          "external loan skips scan fork and keeps loan untouched");

    // Tight VRAM and insufficient loan_pool skip cleanly.
    const ScanForkPlan tight = plan_scan_fork(true, false, kXq, kEx, loan, 100 * kMiB);
    check(tight.mode == ScanForkMode::None && tight.loan_used == 0 && tight.untouched == loan,
          "tight VRAM and short loan skip scan fork");

    // Zero-sized buffers skip cleanly.
    const ScanForkPlan zero_xq = plan_scan_fork(true, false, 0, kEx, loan, loan);
    check(zero_xq.mode == ScanForkMode::None && zero_xq.untouched == loan, "zero xq_bytes skips scan fork");
    const ScanForkPlan zero_ex = plan_scan_fork(true, false, kXq, 0, loan, loan);
    check(zero_ex.mode == ScanForkMode::None && zero_ex.untouched == loan, "zero ex_bytes skips scan fork");
}

void test_host_kv_loan() {
    using basalt::models::mistral5::kv_stage_loan_bytes;
    constexpr uint64_t mib = 1ull << 20;
    constexpr uint64_t pool = 401 * mib, stage = 198 * mib;
    const auto bytes = kv_stage_loan_bytes(393216, 528, pool, 0);
    check(bytes == stage, "one full FP8 layer on the loan when the free pool cannot stage it");
    const auto scan = plan_scan_fork(true, false, 29 * mib, 256 * mib, pool - bytes, 0);
    check(scan.mode == ScanForkMode::None && scan.untouched == pool - stage,
          "optional scan cannot overlap KV staging or expose it to displaced experts");
    check(kv_stage_loan_bytes(393216, 528, pool, stage) == 0, "keep all expert copies when ordinary staging fits");
    check(kv_stage_loan_bytes(393216, 528, stage - 1, 0) == 0, "short loan stays intact");
    check(kv_stage_loan_bytes(1, 528, 768, 0) == 768, "round a tail allocation to 256 bytes");
    check(kv_stage_loan_bytes(1, 528, 767, 0) == 0, "leave a short unaligned tail alone");
    check(kv_stage_loan_bytes(0, 528, pool, 0) == 0 && kv_stage_loan_bytes(1, 0, pool, 0) == 0, "empty layer");
    check(kv_stage_loan_bytes(UINT64_MAX, 528, pool, 0) == 0, "reject size overflow");
    check(kv_stage_loan_bytes(UINT64_MAX, 1, pool, 0) == 0, "reject alignment overflow");

    using basalt::models::mistral5::kv_stage_loan_bytes_for;
    using basalt::models::mistral5::kv_stage_loan_fits;
    constexpr uint64_t full_1m = 1048576, prompt_192k = 192230;
    const uint64_t stage_192k = (prompt_192k * 528 + 255) & ~uint64_t(255);
    check(kv_stage_loan_bytes_for(393216, prompt_192k, 528, pool, 0) == stage,
          "prefer full context loan when it fits");
    check(kv_stage_loan_bytes_for(full_1m, prompt_192k, 528, 285 * mib, 0) == stage_192k,
          "fall back to prompt-end loan when full context does not fit");
    check(kv_stage_loan_bytes_for(full_1m, prompt_192k, 528, stage_192k - 1, 0) == 0,
          "return zero when neither full context nor prompt end fits");
    check(kv_stage_loan_bytes_for(full_1m, 0, 528, 285 * mib, 0) == 0,
          "skip fallback when kv_end is zero");
    check(kv_stage_loan_bytes_for(full_1m, full_1m, 528, 285 * mib, 0) == 0,
          "skip fallback when kv_end equals full context");
    check(kv_stage_loan_bytes_for(full_1m, prompt_192k, 528, 285 * mib, stage_192k) == 0,
          "skip fallback when prompt end fits in spare VRAM");
    check(kv_stage_loan_fits(0, 528, stage_192k) && kv_stage_loan_fits(prompt_192k, 528, stage_192k),
          "loan fits exact prompt end and zero");
    check(kv_stage_loan_fits(prompt_192k / 2, 528, stage_192k),
          "shrinking prompt reuses larger loan");
    check(!kv_stage_loan_fits(prompt_192k + 1, 528, stage_192k),
          "growing prompt rejects undersized loan");
    check(!kv_stage_loan_fits(UINT64_MAX, 528, stage_192k),
          "overflow-safe fit check rejects huge kv_end");
}

void test_work_split() {
    using basalt::models::mistral5::WorkSplitPlan;
    using basalt::models::mistral5::plan_work_split;
    constexpr int64_t kMiB = 1ll << 20;
    const auto mx_act_bytes = [](int64_t rows, int64_t cols) -> size_t {
        return (size_t) rows * (size_t) cols + (((size_t) rows * (size_t) (cols / 32) + 15) & ~size_t(15));
    };
    const auto run_geom = [&](int64_t E, int64_t n_head, int64_t head_dim, int64_t idx_heads, int64_t idx_dim,
                              int64_t gdp_heads, int64_t n_used, int64_t n_latent, int64_t n_ff_exp, int64_t n_ff,
                              int64_t R, bool share) {
        const int64_t conv_cols = gdp_heads * (128 + 3 * 128 + 3 * 64);
        const int64_t out_cols = gdp_heads * 64;
        const int64_t pw = std::max<int64_t>({conv_cols + out_cols, n_head * head_dim + 2 * head_dim, 2 * E});
        const int64_t hidden = R * E;
        const size_t proj = (size_t) R * (size_t) pw * sizeof(float);
        const size_t planes = std::max(mx_act_bytes(R * n_used, n_ff_exp), mx_act_bytes(R, n_ff));
        const int64_t att = R * n_head * head_dim, idx = R * idx_heads * idx_dim;
        const int64_t out = std::max(R * out_cols, idx), pairs = R * n_used * n_latent;
        const int64_t prefix = std::max(att + 2 * R * head_dim, 2 * hidden);
        const int64_t front = std::max((int64_t) ((planes + 255) / 256 * 64), prefix);
        const int64_t tail = std::max({att, pairs, hidden});
        const int64_t offset = std::max(att, hidden);
        const int64_t history = ((R + 31) / 32) * 3 * conv_cols;
        const int64_t records = R * gdp_heads * (1 + 3 + 16);
        return plan_work_split(share, hidden, proj, planes, prefix, front, tail, out, offset, history, records);
    };

    // Nano (E=3072, 24 GDP heads, LT=768, ff_exp=4096): split/pack/overlay with zero proj expansion.
    for (int64_t R : {512ll, 8192ll, 16384ll}) {
        const WorkSplitPlan p = run_geom(3072, 16, 256, 4, 128, 24, 10, 768, 4096, 12288, R, true);
        const size_t raw_proj = (size_t) R * 18432u * sizeof(float);
        check(p.split && p.pack && p.overlay, "Nano enables split, pack, and overlay");
        check(p.proj_bytes == raw_proj, "Nano keeps proj_bytes unexpanded");
    }

    // Flash (E=5632, 40 GDP heads, LT=1536, ff_exp=7168): modest proj expansion (+195 MiB at 16K) unlocks
    // split/pack/overlay and saves >1.4 GiB in lay_work alone, plus inp_alias + scan_fork across all GDP layers.
    for (int64_t R : {512ll, 8192ll, 16384ll}) {
        const WorkSplitPlan shared = run_geom(5632, 32, 256, 8, 128, 40, 10, 1536, 7168, 22528, R, true);
        const WorkSplitPlan unshared = run_geom(5632, 32, 256, 8, 128, 40, 10, 1536, 7168, 22528, R, false);
        check(shared.split && shared.pack && shared.overlay, "Flash enables split, pack, and overlay");
        check(!unshared.split && !unshared.pack && !unshared.overlay, "unshared budget leaves split off");
        const size_t expand = shared.proj_bytes - unshared.proj_bytes;
        const size_t freed = (size_t) R * (10 * 1536 + 2 * 5632) * sizeof(float);
        check(freed > expand, "Flash split yields net VRAM savings");
        if (R == 16384) {
            check(expand == 195u * (size_t) kMiB, "Flash 16K proj expands by 195 MiB");
            check(freed - expand == 1469u * (size_t) kMiB, "Flash 16K lay_work saves 1469 MiB net");
        }
    }

    // Reject split when folding tail into proj would cost more than keeping conv separate.
    {
        const WorkSplitPlan bad = plan_work_split(true, 1024, 2048 * 4, 2048 * 4, 2048, 4096, 2048, 256, 1024, 2048, 64);
        check(!bad.split && !bad.pack && !bad.overlay, "reject non-saving proj expansion");
    }
}

}  // namespace

int main() {
    test_host_kv_loan();
    test_placement_tiers();
    test_skip_cases();
    test_work_split();
    if (g_fail != 0) return 1;
    std::printf("scan_fork_plan_test: ok\n");
    return 0;
}
