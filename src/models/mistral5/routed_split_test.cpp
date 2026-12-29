// src/models/mistral5/routed_split_test.cpp - the split of a routed read's experts between the link and the CPU pool, and the reads it
// pays for on a slow and on a fast link (routed_split.hpp).
#include "models/mistral5/routed_split.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace basalt::models::mistral5;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }
}  // namespace

int main() {
    // a job of eight rows costs one unit; one row costs the weights' read and an eighth of the rows' half
    check(near(routed_units(8, 8), 1.0), "a full job is one unit");
    check(near(routed_units(1, 8), 0.5625), "one row pays the whole read");
    check(near(routed_units(9, 8), 1.5625), "a ninth row opens a second job");

    const std::vector<int> rows = {4, 80, 1, 24, 0, 2};
    const std::vector<int> order = {1, 3, 0, 5, 2};
    const auto total = [&] {
        double u = 0;
        for (int e : order) u += routed_units(rows[(size_t) e], 8);
        return u;
    }();

    const RoutedSplit none = routed_split(order, rows, 0, 8, 1.0, 1.0);
    check(none.copies == 0 && none.pool_rows == 111 && near(none.pool_units, total), "no staging: the pool takes every row");
    check(routed_split(order, rows, 8, 8, 1000.0, 1.0).copies == 0, "a slow link: nothing is copied in");

    const RoutedSplit all = routed_split(order, rows, 8, 8, 0.0, 1.0);
    check(all.copies == 5 && all.pool_rows == 0 && std::fabs(all.pool_units) < 1e-9, "a free link takes every expert");
    check(routed_split(order, rows, 2, 8, 0.0, 1.0).copies == 2, "never more copies than the staging holds");

    // the busiest experts go first, and neither side waits long for the other: one more copy would end after the pool
    for (double copy_ms : {0.2, 0.5, 1.0, 2.0, 4.0}) {
        const RoutedSplit s = routed_split(order, rows, 8, 8, copy_ms, 1.0);
        double units = 0;
        int left = 0;
        for (size_t i = (size_t) s.copies; i < order.size(); ++i) {
            units += routed_units(rows[(size_t) order[i]], 8);
            left += rows[(size_t) order[i]];
        }
        check(left == s.pool_rows && std::fabs(units - s.pool_units) < 1e-9, "the pool's share is what is not copied in");
        check(s.copies == (int) order.size() || (s.copies + 1) * copy_ms > s.pool_units, "one more copy would end after the pool");
    }
    check(routed_split({}, rows, 8, 8, 1.0, 1.0).copies == 0, "no expert off the card");

    // the expected split follows the choices seen: even before the first read, then the busy experts' rows
    constexpr int NE = 512, K = 10, JOB = 8;
    const std::vector<uint8_t> off(NE, 1);
    RoutedChoices seen;
    seen.open(1, NE, K);
    const int even = seen.expect(0, off.data(), 1024, 0, JOB, 1, 1).pool_rows;
    check(std::abs(even - 1024 * K) < NE, "even choices add up to every row's");
    check(std::abs(seen.expect(0, off.data(), 16, 0, JOB, 1, 1).pool_rows - 16 * K) <= 1, "and so do those of a few rows");
    std::vector<int> busy(NE, 0);
    for (int e = 0; e < 40; ++e) busy[(size_t) e] = 4096 * K / 40;
    const double before = seen.expect(0, off.data(), 4096, 256, JOB, 0.5, 0.07).pool_units;
    seen.saw(0, busy, 4096);
    check(seen.expect(0, off.data(), 4096, 256, JOB, 0.5, 0.07).pool_units < 0.5 * before, "choices that fall on few experts leave the pool little");
    std::vector<uint8_t> held = off;
    for (int e = 0; e < 40; ++e) held[(size_t) e] = 0;
    check(seen.expect(0, held.data(), 4096, 256, JOB, 0.5, 0.07).pool_rows < 4096 * K / 20, "experts on the card are not counted");

    // a layer of a card with a slow link and most experts off it, and of one with a fast link and fewer off it
    const auto pays = [&](int n, double copy_ms, int n_off, double card_ms_a_row) {
        RoutedChoices c;
        c.open(1, NE, K);
        std::vector<uint8_t> o(NE, 0);
        std::fill(o.begin(), o.begin() + n_off, (uint8_t) 1);
        const RoutedSplit s = c.expect(0, o.data(), n, 256, JOB, copy_ms, 0.07);
        return routed_pays(std::max(s.copies * copy_ms, s.pool_units * 0.07), card_ms_a_row < 0 ? -1 : card_ms_a_row * n, n_off * copy_ms);
    };
    check(pays(1024, 0.48, 446, -1), "slow link: a short read pays before anything is measured");
    check(pays(4096, 0.48, 446, 0.0045), "slow link: a longer one once the card's time is known");
    check(!pays(16384, 0.068, 292, -1), "fast link: a full chunk is not tried unmeasured");
    check(!pays(16384, 0.068, 292, 0.002), "fast link: nor when the card's time is known");
    check(pays(256, 0.068, 292, 0.002), "fast link: a short read still pays");
    check(!pays(512, 0.068, 292, -1) && pays(512, 0.068, 292, 292 * 0.068 / 4096), "fast link: the time of a longer pass is enough to try one");
    check(!routed_pays(0, 5, 5), "the card's own work outlasts the copies: never");

    // a time that a hold-up made far too long is measured again, also where it leaves the link or the pool next to nothing
    std::vector<int> falling(NE), first(NE);
    for (int e = 0; e < NE; ++e) falling[(size_t) e] = std::max(1, 2500 / (e + 8)), first[(size_t) e] = e;
    const auto settles = [&](double copy_off, double job_off) {
        constexpr double REAL = 0.07;
        double copy_ms = REAL * copy_off, job_ms = REAL * job_off;
        for (int layer = 0; layer < 400; ++layer) {
            const RoutedSplit s = routed_split(first, falling, 256, JOB, copy_ms, job_ms);
            copy_ms = routed_retimed(copy_ms, s.copies * REAL, s.copies);
            job_ms = routed_retimed(job_ms, s.pool_units * REAL, s.pool_units);
        }
        return std::fabs(copy_ms / REAL - 1) < 0.1 && std::fabs(job_ms / REAL - 1) < 0.1;
    };
    check(settles(1, 1), "right times stay right");
    check(settles(20, 1) && settles(100, 1), "a link timed far too slow comes back");
    check(settles(1, 20) && settles(1, 100), "and so does the pool");
    check(settles(0.02, 1) && settles(1, 0.02), "or either of them timed too fast");
    check(near(routed_retimed(1, 48, 32), 1.125) && near(routed_retimed(1, 160, 320), 0.875), "from 32 on a layer counts a quarter");
    check(near(routed_retimed(1, 1e6, 100), 1.25), "a layer held up for long raises it by no more");
    check(near(routed_retimed(1, 200, 2), 1) && near(routed_retimed(1, 0.5, 2), 0.8125), "a few copies count when they were far quicker, not when slower");
    double few = 1;
    for (int layer = 0; layer < 400; ++layer) few = routed_retimed(few, layer % 2 ? 9.6 : 6.4, 8);
    check(near(few, 1) && near(routed_retimed(1, 0, 0), 1), "a few that scatter do not pull it down, none change nothing");

    // the host room: the same for every read, and only from what the experts leave
    const RoutedRoom room = routed_room(NE, K, 768);
    check(room.choices == 16384ull * 10 * 4 && room.latent == 16384ull * 768 * 4 && room.table == 2ull * 512 * sizeof(void*), "a chunk's rows");
    check(room.pool == 32768ull * 768 * 4, "the pool's rows");
    check(room.pinned() == 2 * room.choices + room.latent + room.table + room.pool, "the choices twice: the card's and the pool's");
    check(routed_act_stride(768) == 896 && room.pageable == 16384ull * 896, "an activation: 768 values and 96 bytes, to whole 64");
    const uint64_t need = room.pinned() + room.pageable, tier = 40ull << 30;
    check(routed_room_opens(tier + need, tier, room) && !routed_room_opens(tier + need - 1, tier, room), "a byte short: no room");
    check(!routed_room_opens(tier - 1, tier, room) && !routed_room_opens(0, 0, room), "a tier past its room, no reading of the RAM: no room");

    // a driver that refused a layer gets no more to page-lock on its silence, only on its word
    check(routed_room_backed(true, false, 0, 100) && !routed_room_backed(false, false, 0, 100), "nothing told: only after no refusal");
    for (const bool all : {false, true})
        check(routed_room_backed(all, true, 100, 100) && !routed_room_backed(all, true, 99, 100), "what is told decides");
    const uint64_t pins = room.pinned();
    check(routed_pin_need(room, 2 * pins) == 2 * pins && routed_pin_need(room, 1) == pins, "the probe's bytes where they are more than the room");

    // the two kinds of memory keep their own time
    LinkTimes link;
    link.probed(0.07, 0);
    check(near(link.of(true), 0.07) && near(link.of(false), 0.14), "not page-locked and not timed: twice as long");
    link.probed(0.07, 0.5);
    check(near(link.of(true), 0.07) && near(link.of(false), 0.5), "not page-locked: its own time from the start");
    link.probed(0.07, 0.01);
    check(near(link.of(false), 0.07), "never quicker than page-locked memory");
    for (int layer = 0; layer < 400; ++layer) link.of(false) = routed_retimed(link.of(false), 100 * 0.35, 100);
    check(std::fabs(link.of(false) / 0.35 - 1) < 0.01 && near(link.of(true), 0.07), "its layers move its time and leave the other");
    link.probed(-1, 0.5);
    check(link.of(true) < 0 && link.of(false) < 0, "a failed probe is one for both");

    // rows past the room wait for the card: below it a layer takes the longer of both sides, above it the pool's rest on top
    RoutedSplit s;
    s.copies = 100, s.pool_units = 1000, s.pool_rows = kRoutedPoolRows;
    check(near(routed_layer_ms(s, 0.5, 0.07), 70) && near(routed_layer_ms(s, 1.0, 0.07), 100), "one turn: side by side");
    s.pool_rows = 2 * kRoutedPoolRows;
    check(near(routed_layer_ms(s, 0.5, 0.07), 50 + 35) && near(routed_layer_ms(s, 0.1, 0.07), 70), "two turns: the second after the card");
    check(near(routed_turn_units(3, 20, 8), routed_units(20, 8)), "a turn's units are those of its jobs");

    // cold routed job time uses live decode pool throughput once available, else falls back to the startup micro-probe
    check(near(routed_cold_job_ms(0.0, 0, 12000000, 0.12), 0.12), "cold start falls back to startup pool probe");
    check(near(routed_cold_job_ms(20.0, 1200000000, 12000000, 0.12), 0.2), "live decode pool throughput overrides startup probe");
    check(near(routed_cold_job_ms(0.0, 0, 12000000, 0.0), 0.0), "missing live and probed timings disable routed reads");

    // profile-seeded cold prior reflects resident hot experts and cold_card_ms unlocks 4K routed read while keeping 16K on full pass
    {
        RoutedChoices seeded;
        seeded.open(1, NE, K);
        std::vector<int> ranks(NE);
        for (int r = 0; r < NE; ++r) ranks[(size_t) r] = r;
        seeded.seed_ranks(0, ranks.data(), NE);
        std::vector<uint8_t> off_flash(NE, 1);
        for (int r = 0; r < 153; ++r) off_flash[(size_t) r] = 0;
        const double card_ms = routed_cold_card_ms(15260000000ull, 36, 188, 2400000);
        check(card_ms > 0.003 && card_ms < 0.010, "Flash cold_card_ms falls in plausible ms/row/layer range");
        check(routed_cold_card_ms(0, 36, 188, 2400000) < 0.0, "zero dense_bytes returns negative cold_card_ms");
        const RoutedSplit s4k = seeded.expect(0, off_flash.data(), 3737, 256, JOB, 0.206, 0.074);
        const RoutedSplit s16k = seeded.expect(0, off_flash.data(), 14856, 256, JOB, 0.206, 0.074);
        const double copies_full = 359 * 0.206;
        check(routed_pays(routed_layer_ms(s4k, 0.206, 0.074), card_ms * 3737, copies_full),
              "seeded Flash cold 4K chooses routed read");
        check(!routed_pays(routed_layer_ms(s16k, 0.206, 0.074), card_ms * 14856, copies_full),
              "seeded Flash cold 16K stays on full pass");

        // pass CPU offload: PCIe-bound 8K/16K passes offload coldest off-card experts while GPU-bound 65K/131K passes stay GPU-only
        std::vector<std::pair<int, int>> asc8k, asc16k, asc32k;
        seeded.expected_off_asc(0, off_flash.data(), 8192, asc8k);
        seeded.expected_off_asc(0, off_flash.data(), 15360, asc16k);
        seeded.expected_off_asc(0, off_flash.data(), 32768, asc32k);
        constexpr double kBlob = 11.43 * 1048576.0;
        const PassCpuPlan p8k = plan_pass_cpu(asc8k, 1, 8192, 1536, K, JOB, 0.206, kBlob, 0.074, 0.0033 * 8192);
        const PassCpuPlan p16k = plan_pass_cpu(asc16k, 2, 7680, 1536, K, JOB, 0.206, kBlob, 0.074, 0.0033 * 15360);
        const PassCpuPlan p32k = plan_pass_cpu(asc32k, 4, 8192, 1536, K, JOB, 0.206, kBlob, 0.074, 0.0033 * 32768);
        const PassCpuPlan pfast = plan_pass_cpu(asc16k, 2, 7680, 1536, K, JOB, 0.05, kBlob, 0.074, 0.0033 * 15360);
        check(p8k.experts > 40 && p8k.best_ms < p8k.base_ms * 0.96, "PCIe-bound Flash 8K pass offloads cold experts to CPU");
        check(p16k.experts > 20 && p16k.pairs_per_chunk <= kRoutedPoolRows / 2 && p16k.best_ms < p16k.base_ms * 0.96,
              "PCIe-bound Flash 16K pass offloads cold experts to CPU within safety cap");
        check(p32k.experts == 0, "GPU-compute-bound 32K/65K pass skips pass CPU offload");
        check(pfast.experts == 0, "fast-link pass skips pass CPU offload");
    }

    if (failures) return 1;
    std::printf("mistral5 routed split: ok\n");
    return 0;
}
