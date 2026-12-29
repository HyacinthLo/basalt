// src/models/mistral5/routed_split.hpp - which experts of a routed read go over the link, and whether such a read pays (no GPU
// types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

/// The longest routed read: one chunk of the prompt path.
inline constexpr int kRoutedRows = 16384;
/// The pool's rows of a layer that have page-locked room at once. A layer that leaves the pool more takes them in turns.
inline constexpr int kRoutedPoolRows = 32768;

/// The bytes between two latent rows as the pool reads them: 8-bit values with an eighth of scales and sums, to whole 64.
inline size_t routed_act_stride(int n_latent) { return ((size_t) n_latent + (size_t) n_latent / 8 + 63) / 64 * 64; }

/// The host memory of the routed reads, the same for every length and opened once.
struct RoutedRoom {
    uint64_t choices = 0;    ///< [rows * used] int32: the choices, and again the pairs of the pool's rows
    uint64_t latent = 0;     ///< [rows][latent] FP32
    uint64_t table = 0;      ///< [2][experts] addresses
    uint64_t pool = 0;       ///< [kRoutedPoolRows][latent] FP32
    uint64_t pageable = 0;   ///< [rows] activations as the pool reads them
    uint64_t pinned() const { return 2 * choices + latent + table + pool; }
};

inline RoutedRoom routed_room(int experts, int used, int latent) {
    RoutedRoom r;
    r.choices = (uint64_t) kRoutedRows * used * sizeof(int32_t);
    r.latent = (uint64_t) kRoutedRows * latent * sizeof(float);
    r.table = (uint64_t) 2 * experts * sizeof(void*);
    r.pool = (uint64_t) kRoutedPoolRows * latent * sizeof(float);
    r.pageable = (uint64_t) kRoutedRows * routed_act_stride(latent);
    return r;
}

/// Whether the start opens that room, for the engine and its dry run alike: `ram` is what the expert tier could take when it was sized
/// (core::ram_tier_room), `taken` what it and the buffers beside it did take. The room only gets what is left, so no expert loses its
/// place for it. Without it every read copies all off-card experts in.
inline bool routed_room_opens(uint64_t ram, uint64_t taken, const RoutedRoom& r) {
    return ram >= taken && ram - taken >= r.pinned() + r.pageable;
}

/// What must be left to page-lock before the start: the room, or what the link's probe takes for a moment where that is more.
inline uint64_t routed_pin_need(const RoutedRoom& r, uint64_t probe) { return std::max<uint64_t>(r.pinned(), probe); }

/// Whether the start may page-lock `need` bytes more. `told`: it is known what the driver still backs, `left`. Where it is not, only if
/// every layer was page-locked: past what a driver backs, a card can stop answering for good.
inline bool routed_room_backed(bool all_locked, bool told, uint64_t left, uint64_t need) { return told ? left >= need : all_locked; }

struct RoutedSplit {
    int copies = 0;          ///< the first experts of the order are copied in
    int pool_rows = 0;       ///< the rows of the others, the CPU pool's
    double pool_units = 0;   ///< their work, in full jobs
};

/// The work of `rows` rows of one expert in full jobs of `job_rows` rows. A job reads the expert's weights once: half its cost is
/// that read, half goes with its rows.
inline double routed_units(int rows, int job_rows) {
    return 0.5 * ((rows + job_rows - 1) / job_rows) + 0.5 * rows / job_rows;
}

/// The work of a turn of the pool: `jobs` jobs that hold `rows` rows between them.
inline double routed_turn_units(size_t jobs, int rows, int job_rows) { return 0.5 * (double) jobs + 0.5 * rows / job_rows; }

/// `order`: the off-card experts a layer's rows chose, the most rows first; `rows[e]`: the rows of expert e. Experts are copied in from
/// the front, at most `room`, until one more copy (`copy_ms` each) would end after the pool's work on the others (`job_ms` a full job).
inline RoutedSplit routed_split(const std::vector<int>& order, const std::vector<int>& rows, int room, int job_rows, double copy_ms,
                                double job_ms) {
    RoutedSplit s;
    for (int e : order) s.pool_rows += rows[(size_t) e], s.pool_units += routed_units(rows[(size_t) e], job_rows);
    room = std::min(room, (int) order.size());
    while (s.copies < room && (s.copies + 1) * copy_ms <= s.pool_units * job_ms) {
        const int n = rows[(size_t) order[(size_t) s.copies++]];
        s.pool_rows -= n, s.pool_units -= routed_units(n, job_rows);
    }
    return s;
}

/// The time of a copy, or of a full job, after a layer in which `n` of them took `ms`. Fewer than 32 scatter and carry what a batch costs by
/// itself, so they only count when they took less than half as long as thought: a time that a hold-up made far too long leaves that side few,
/// and they bring it back. One layer raises it by a quarter at most.
inline double routed_retimed(double now, double ms, double n) {
    const double each = ms / n;
    if (n < 32 && !(each < 0.5 * now)) return now;
    return 0.75 * now + 0.25 * std::min(each, 2 * now);
}

/// The link's time an expert, one for page-locked memory and one for a layer the driver did not page-lock: such a copy goes through the
/// driver's own buffer. One that was not timed at the start (0) counts as twice as long.
struct LinkTimes {
    double locked = 0, held = 0;
    void probed(double ms, double held_ms) { locked = ms, held = ms > 0 && held_ms > 0 ? std::max(ms, held_ms) : 2 * ms; }
    double& of(bool layer_locked) { return layer_locked ? locked : held; }
    double of(bool layer_locked) const { return layer_locked ? locked : held; }
};

/// What a layer of a routed read is expected to need of the link and the pool, from the choices of the reads before: the rows
/// that chose each expert, older reads at half the weight of the next. Before a layer's first read all experts are as likely.
class RoutedChoices {
public:
    void open(int layers, int experts, int used) {
        experts_ = experts, even_ = (double) used / experts;
        chosen_.assign((size_t) layers * experts, 0.f);
        rows_.assign((size_t) layers, 0.);
    }

    /// Layer `l` of a read of `rows` rows: `chosen[e]` of them chose expert e.
    void saw(int l, const std::vector<int>& chosen, int rows) {
        float* c = chosen_.data() + (size_t) l * experts_;
        for (int e = 0; e < experts_; ++e) c[e] = 0.5f * c[e] + (float) chosen[(size_t) e];
        rows_[(size_t) l] = 0.5 * rows_[(size_t) l] + rows;
    }

    /// Cold-start prior from a loaded expert frequency ranking (`ranked[0]` hottest) so the first short prompt accounts
    /// for hot experts already resident on the card; `saw()` observations decay this prior by half on the first read.
    void seed_ranks(int l, const int* ranked, int n, double alpha = 0.65, double r0 = 16.0) {
        if (!ranked || n != experts_ || n <= 0) return;
        float* c = chosen_.data() + (size_t) l * experts_;
        std::vector<double> w((size_t) n);
        double sum = 0.0;
        for (int r = 0; r < n; ++r) sum += (w[(size_t) r] = std::pow((double) r + r0, -alpha));
        if (sum <= 0.0) return;
        constexpr double kSeedRows = 4.0 * kEvenRows;
        const double total = kSeedRows * even_ * (double) experts_;
        for (int r = 0; r < n; ++r) {
            const int e = ranked[r];
            if (e >= 0 && e < n) c[e] = (float) (w[(size_t) r] * (total / sum));
        }
        rows_[(size_t) l] = kSeedRows;
    }

    /// The split of layer `l` a read of `rows` rows is expected to get; `off[e]`: expert e is off the card.
    RoutedSplit expect(int l, const uint8_t* off, int rows, int room, int job_rows, double copy_ms, double job_ms) {
        const float* c = chosen_.data() + (size_t) l * experts_;
        const double each = rows / (rows_[(size_t) l] + kEvenRows);
        expected_.assign((size_t) experts_, 0);
        order_.clear();
        double rare = 0;   // experts expected in less than one row: as many of them get one as that adds up to
        for (int e = 0; e < experts_; ++e) {
            if (!off[e]) continue;
            const double n = each * (c[e] + kEvenRows * even_);
            if (n < 1 && (rare += n) < 1) continue;
            if (n < 1) rare -= 1;
            expected_[(size_t) e] = std::max(1, (int) std::lround(n));
            order_.push_back(e);
        }
        std::sort(order_.begin(), order_.end(), [&](int a, int b) { return expected_[(size_t) a] > expected_[(size_t) b]; });
        return routed_split(order_, expected_, room, job_rows, copy_ms, job_ms);
    }

    /// Expected pairs across `rows` tokens for every off-card expert (`off[e] != 0`), sorted ascending (coldest first).
    void expected_off_asc(int l, const uint8_t* off, int rows, std::vector<std::pair<int, int>>& out) const {
        out.clear();
        if (!off || rows <= 0 || experts_ <= 0) return;
        const float* c = chosen_.data() + (size_t) l * experts_;
        const double each = rows / (rows_[(size_t) l] + kEvenRows);
        for (int e = 0; e < experts_; ++e) {
            if (!off[e]) continue;
            const double n = each * (c[e] + kEvenRows * even_);
            out.emplace_back((int) std::lround(n), e);
        }
        std::stable_sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    }

private:
    static constexpr double kEvenRows = 64;   // the rows' worth of even choices beside the seen ones: a short read misses most experts
    int experts_ = 0;
    double even_ = 0;
    std::vector<float> chosen_;   // [layer * experts + e]
    std::vector<double> rows_;    // [layer]
    std::vector<int> expected_, order_;
};

/// What the link and the pool are expected to take for a layer, side by side. The rows past kRoutedPoolRows wait for their turn until the
/// card has done its part, so their share of the pool's time comes on top.
inline double routed_layer_ms(const RoutedSplit& s, double copy_ms, double job_ms) {
    const double pool = s.pool_units * job_ms, first = s.pool_rows > kRoutedPoolRows ? pool * kRoutedPoolRows / s.pool_rows : pool;
    return std::max(s.copies * copy_ms, first) + (pool - first);
}

/// Whether a routed read is expected to take less than a pass that copies every off-card expert in. All in milliseconds, summed over
/// the layers: `split`, the link and the pool side by side; `card`, the card's work until the choices are back, or its upper bound
/// from a pass (negative: neither yet, then taken as long as the split); `copies`, a pass's copies, which the card's work of a pass
/// can hide behind but not shorten. On a link fast enough that the card's own work outlasts the copies this is never true.
inline bool routed_pays(double split, double card, double copies) { return split + (card < 0 ? split : card) < copies; }

/// Initial per-job pool time before any routed read has been timed: prefer live decode pool throughput once available,
/// falling back to the startup micro-probe so the first short prompt does not force a full off-card H2D sweep.
inline double routed_cold_job_ms(double pool_ms, int64_t pool_bytes, uint64_t blob_bytes, double probed_job_ms) {
    if (pool_bytes > 0 && pool_ms > 0.0 && blob_bytes > 0) return (double) blob_bytes * pool_ms / (double) pool_bytes;
    return probed_job_ms > 0.0 ? probed_job_ms : 0.0;
}

/// Conservative cold upper bound on GPU non-expert ms per row per MoE layer before any pass or routed read has been timed.
/// Scales non-expert weight volume (`dense_bytes` across `n_moe` MoE layers) against 20% of Blackwell FP8 peak throughput.
inline double routed_cold_card_ms(uint64_t dense_bytes, int n_moe, int sm_count, int clock_khz) {
    if (dense_bytes == 0 || n_moe <= 0 || sm_count <= 0 || clock_khz <= 0) return -1.0;
    const double flops_per_row_layer = 2.0 * (double) dense_bytes / (double) n_moe;
    const double eff_flops_per_ms = 0.20 * (double) sm_count * (double) clock_khz * 2048.0;
    return std::max(0.002, flops_per_row_layer / eff_flops_per_ms);
}

/// Static per-layer plan for offloading the coldest off-card experts to the CPU pool during a PCIe-bound streamed pass.
struct PassCpuPlan {
    int experts = 0;           ///< coldest prefix of `off_asc` computed on CPU instead of copied over PCIe
    int pairs_per_chunk = 0;   ///< expected CPU pairs per chunk
    double base_ms = 0.0;      ///< baseline per-layer time (all off-card copied over PCIe)
    double best_ms = 0.0;      ///< projected per-layer time with `experts` on CPU
};

/// Price how many coldest off-card experts from `off_asc` (sorted ascending by expected pairs across the pass) should
/// run asynchronously on the CPU pool beside overlapped PCIe H2D and GPU compute. Returns 0 whenever the pass is
/// GPU-compute bound (e.g. long multi-chunk passes) or predicted wall-time savings are under 4%.
inline PassCpuPlan plan_pass_cpu(const std::vector<std::pair<int, int>>& off_asc, int n_chunks, int chunk_rows,
                                 int n_latent, int n_used, int job_rows, double copy_ms, double blob_bytes,
                                 double job_ms, double gpu_layer_ms, int max_cpu_pairs_per_chunk = kRoutedPoolRows / 2) {
    PassCpuPlan p;
    const int n_off = (int) off_asc.size();
    if (n_off <= 0 || n_chunks <= 0 || chunk_rows <= 0 || job_rows <= 0 || copy_ms <= 0.0 || blob_bytes <= 0.0 ||
        job_ms <= 0.0 || gpu_layer_ms <= 0.0 || max_cpu_pairs_per_chunk <= 0)
        return p;
    const double h2d_all = (double) n_off * copy_ms;
    p.base_ms = std::max(h2d_all, gpu_layer_ms);
    p.best_ms = p.base_ms;
    if (h2d_all <= gpu_layer_ms * 1.05) return p;

    const double bytes_per_ms = blob_bytes / copy_ms;
    const double d2h_bytes = (double) chunk_rows * (double) (n_latent + n_used) * 4.0;
    const double d2h_ms = 1.25 * d2h_bytes / bytes_per_ms;
    const double quant_ms = 0.5 * d2h_ms;
    const double ret_pair_ms = (double) n_latent * 4.0 / bytes_per_ms;

    int cpu_pairs_chunk = 0;
    double cpu_compute_ms = 0.0;
    double best_t = p.base_ms;
    int best_m = 0, best_pairs = 0;

    for (int m = 1; m <= n_off; ++m) {
        const int c_pass = std::max(1, off_asc[(size_t) (m - 1)].first);
        const int c_chunk = (c_pass + n_chunks - 1) / n_chunks;
        if (cpu_pairs_chunk + c_chunk > max_cpu_pairs_per_chunk) break;
        cpu_pairs_chunk += c_chunk;
        cpu_compute_ms += (double) n_chunks * routed_units(c_chunk, job_rows) * job_ms;
        const double ret_ms = (double) n_chunks * (double) cpu_pairs_chunk * ret_pair_ms;
        const double t_h2d = (double) (n_off - m) * copy_ms + ret_ms;
        const double t_gpu = gpu_layer_ms + (double) n_chunks * d2h_ms + ret_ms;
        const double t_cpu = ((double) n_chunks * (d2h_ms + quant_ms) + cpu_compute_ms) * 1.35;
        const double t = std::max({t_h2d, t_gpu, t_cpu});
        if (t < best_t) {
            best_t = t;
            best_m = m;
            best_pairs = cpu_pairs_chunk;
        }
        if (t_cpu >= std::max(t_h2d, t_gpu)) break;
    }
    if (best_m > 0 && best_t < p.base_ms * 0.96) {
        p.experts = best_m;
        p.pairs_per_chunk = best_pairs;
        p.best_ms = best_t;
    }
    return p;
}

}  // namespace basalt::models::mistral5
