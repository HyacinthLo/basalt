// sdsa_parity_stream.inc - bitwise GPU parity for SdsaKvStream host-resident CLOCK slot cache. Included by sdsa_parity.cpp.

void test_sdsa_kv_stream(cudaStream_t st) {
    constexpr int kCtx = 5000, kTop = 512, kSlots = 2048, kDim = kSdsaHeadDim, kHeads = 8, kRows = 4;
    const float scale = 1.0f / std::sqrt((float) kDim);
    const size_t q_floats = (size_t) kRows * kHeads * kDim;
    const size_t q8_bytes = (size_t) kRows * kHeads * (size_t) (kDim / 32) * 36u;

    const auto q_h = rnd(q_floats, -1.5f, 1.5f, 901u);
    const auto k_h = rnd((size_t) kCtx * kDim, -1.5f, 1.5f, 902u);
    const auto v_h = rnd((size_t) kCtx * kDim, -1.5f, 1.5f, 903u);
    const auto k_new_h = rnd(8u * kDim, -2.0f, 2.0f, 904u);
    const auto v_new_h = rnd(8u * kDim, -2.0f, 2.0f, 905u);
    std::vector<int32_t> all_pos((size_t) kCtx);
    std::iota(all_pos.begin(), all_pos.end(), 0);

    float* d_q = dev(q_h);
    float* d_k = dev(k_h);
    float* d_v = dev(v_h);
    float* d_k_new = dev(k_new_h);
    float* d_v_new = dev(v_new_h);
    int32_t* d_all_pos = dev(all_pos);
    float* d_ref = zeros<float>(q_floats);
    float* d_got = zeros<float>(q_floats);
    uint8_t* d_q8_ref = zeros<uint8_t>(q8_bytes);
    uint8_t* d_q8_got = zeros<uint8_t>(q8_bytes);
    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(kRows, kHeads, kTop, kCtx));
    int32_t* d_qpos = zeros<int32_t>(kRows);
    int32_t* d_sel = zeros<int32_t>((size_t) kRows * kTop);
    int32_t* d_sel_map = zeros<int32_t>((size_t) kRows * kTop);
    int32_t* d_alloc_slots = zeros<int32_t>(16);
    int32_t* d_ow_pos = zeros<int32_t>(16);

    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16}) {
        const size_t rb = kv_row_bytes(fmt);
        void* h_kv = nullptr;
        void* d_kv_ptr = nullptr;
        ck(cudaHostAlloc(&h_kv, (size_t) kCtx * rb, cudaHostAllocMapped), "kv_stream host alloc");
        ck(cudaHostGetDevicePointer(&d_kv_ptr, h_kv, 0), "kv_stream dev ptr");

        SdsaCache host_sc{static_cast<uint8_t*>(d_kv_ptr), nullptr, fmt, (int64_t) rb, 0};
        kv_store(d_k, d_v, kDim, d_all_pos, kCtx, host_sc, st);

        SdsaKvStreamMap sm{};
        sm.n_pos = kCtx;
        sm.n_slots = kSlots;
        sm.row_bytes = (int32_t) rb;
        sm.page_table = zeros<int32_t>(kCtx);
        sm.slot_pos = zeros<int32_t>(kSlots);
        sm.slot_stamp = zeros<int32_t>(kSlots);
        sm.slot_ref = zeros<int32_t>(kSlots);
        sm.miss_pos = zeros<int32_t>(kSlots);
        sm.miss_slot = zeros<int32_t>(kSlots);
        sm.ctl = zeros<int32_t>(kSdsaStreamCtlInts);
        sm.slots = zeros<uint8_t>((size_t) kSlots * rb);

        SdsaCache gpu_sc{sm.slots, nullptr, fmt, (int64_t) rb, 0};
        sdsa_kv_stream_warm_seed(sm, host_sc.kv, (int64_t) rb, kCtx, 1024, st);

        auto verify_round = [&](const std::vector<int32_t>& qpos_h, const std::vector<int32_t>& sel_h,
                                const char* phase) {
            const int nr = (int) qpos_h.size();
            ck(cudaMemcpyAsync(d_qpos, qpos_h.data(), (size_t) nr * sizeof(int32_t), cudaMemcpyHostToDevice, st),
               "qpos H2D");
            ck(cudaMemcpyAsync(d_sel, sel_h.data(), sel_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st),
               "sel H2D");
            sdsa_kv_stream_resolve(sm, host_sc.kv, (int64_t) rb, d_qpos, d_sel, d_sel_map, nr, kTop, st);

            sdsa_attend(d_q, (int64_t) kHeads * kDim, d_qpos, d_sel, nr, kHeads, kTop, scale, host_sc, kCtx, d_scr,
                        d_ref, st);
            sdsa_attend(d_q, (int64_t) kHeads * kDim, d_qpos, d_sel_map, nr, kHeads, kTop, scale, gpu_sc, kCtx, d_scr,
                        d_got, st, nullptr, true);
            sdsa_attend_q8_1(d_q, (int64_t) kHeads * kDim, d_qpos, d_sel, nr, kHeads, kTop, scale, host_sc, kCtx,
                             d_scr, d_q8_ref, st);
            sdsa_attend_q8_1(d_q, (int64_t) kHeads * kDim, d_qpos, d_sel_map, nr, kHeads, kTop, scale, gpu_sc, kCtx,
                             d_scr, d_q8_got, st, nullptr, true);
            ck(cudaStreamSynchronize(st), phase);

            const auto ref_v = host(d_ref, (size_t) nr * kHeads * kDim);
            const auto got_v = host(d_got, (size_t) nr * kHeads * kDim);
            const auto q8_ref = host(d_q8_ref, (size_t) nr * kHeads * (size_t) (kDim / 32) * 36u);
            const auto q8_got = host(d_q8_got, (size_t) nr * kHeads * (size_t) (kDim / 32) * 36u);
            const auto ctl = host(sm.ctl, kSdsaStreamCtlInts);
            const bool eq_f32 = std::memcmp(ref_v.data(), got_v.data(), ref_v.size() * sizeof(float)) == 0;
            const bool eq_q8 = std::memcmp(q8_ref.data(), q8_got.data(), q8_ref.size()) == 0;

            sdsa_attend_rows(d_q, (int64_t) kHeads * kDim, d_qpos, d_sel, nr, kHeads, kTop, scale, host_sc, d_ref, st);
            sdsa_attend_rows(d_q, (int64_t) kHeads * kDim, d_qpos, d_sel_map, nr, kHeads, kTop, scale, gpu_sc, d_got,
                             st, true);
            ck(cudaStreamSynchronize(st), phase);
            const auto ref_r = host(d_ref, (size_t) nr * kHeads * kDim);
            const auto got_r = host(d_got, (size_t) nr * kHeads * kDim);
            const bool eq_rows = std::memcmp(ref_r.data(), got_r.data(), ref_r.size() * sizeof(float)) == 0;

            char msg[160];
            std::snprintf(msg, sizeof(msg), "sdsa_kv_stream %s fmt=%d overflow=%d f32=%d q8=%d rows=%d", phase,
                          (int) fmt, ctl[3], (int) eq_f32, (int) eq_q8, (int) eq_rows);
            expect(ctl[3] == 0 && eq_f32 && eq_q8 && eq_rows, msg);
        };

        // Phase 1: mixed dense prefix (pos + 1 <= top_k) and sparse tail + cold positions (with duplicates in sel).
        {
            std::vector<int32_t> qpos = {127, 511, 2400, 4999};
            std::vector<int32_t> sel((size_t) kRows * kTop, 0);
            for (int r = 2; r < kRows; ++r) {
                for (int k = 0; k < kTop; ++k) {
                    const int base = (r == 2) ? (k * 4) : (3800 + k * 2);
                    sel[(size_t) r * kTop + k] = std::min(qpos[(size_t) r], base);
                }
                sel[(size_t) r * kTop + 7] = sel[(size_t) r * kTop + 6];   // exercise duplicate-key handling
            }
            verify_round(qpos, sel, "warm_and_mixed");
        }

        // Phase 2: 5 disjoint eviction rounds (5 * 1024 > 2048 slots) forcing full CLOCK wrap-around.
        for (int round = 0; round < 5; ++round) {
            std::vector<int32_t> qpos = {4996, 4997, 4998, 4999};
            std::vector<int32_t> sel((size_t) kRows * kTop, 0);
            std::mt19937 rng(1200u + (unsigned) round * 37u + (unsigned) fmt);
            std::uniform_int_distribution<int32_t> dist(0, 4995);
            for (int32_t& x : sel) x = dist(rng);
            verify_round(qpos, sel, "clock_evict");
        }

        // Phase 3: alloc_slots + kv_store_dual overwrite (mix of hot cached and evicted positions).
        {
            std::vector<int32_t> ow = {10, 42, 500, 1999, 3980, 4500, 4998, 4999};
            ck(cudaMemcpyAsync(d_ow_pos, ow.data(), ow.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "ow H2D");
            sdsa_kv_stream_alloc_slots(sm, d_ow_pos, (int) ow.size(), d_alloc_slots, st);
            kv_store_dual(d_k_new, d_v_new, kDim, d_ow_pos, (int) ow.size(), host_sc, sm.slots, d_alloc_slots,
                          sm.row_bytes, st);
            std::vector<int32_t> qpos = {4999, 4999};
            std::vector<int32_t> sel((size_t) 2 * kTop, 0);
            for (int k = 0; k < kTop; ++k) {
                sel[k] = k < (int) ow.size() ? ow[(size_t) k] : (k * 7) % 4999;
                sel[kTop + k] = k < (int) ow.size() ? ow[(size_t) k] : (4999 - k);
            }
            verify_round(qpos, sel, "dual_overwrite");
        }

        // Phase 4: prefill invalidate_pos + kv_trim invalidate_from coherence.
        {
            std::vector<int32_t> inv_p = {10, 500, 3980, 4500};
            ck(cudaMemcpyAsync(d_ow_pos, inv_p.data(), inv_p.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st),
               "inv H2D");
            kv_store(d_k, d_v, kDim, d_ow_pos, (int) inv_p.size(), host_sc, st);
            sdsa_kv_stream_invalidate_pos(sm, d_ow_pos, (int) inv_p.size(), st);
            std::vector<int32_t> trim_p = {4501, 4502, 4998, 4999};
            ck(cudaMemcpyAsync(d_ow_pos, trim_p.data(), trim_p.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st),
               "trim H2D");
            kv_store(d_k, d_v, kDim, d_ow_pos, (int) trim_p.size(), host_sc, st);
            sdsa_kv_stream_invalidate_from(sm, 4501, st);

            std::vector<int32_t> qpos = {4999, 4999};
            std::vector<int32_t> sel((size_t) 2 * kTop, 0);
            for (int k = 0; k < kTop; ++k) {
                sel[k] = k < 4 ? inv_p[(size_t) k] : (k < 8 ? trim_p[(size_t) (k - 4)] : (k * 9) % 4999);
                sel[kTop + k] = 4490 + (k % 509);
            }
            verify_round(qpos, sel, "invalidate_coherence");
        }

        for (void* p : {(void*) sm.page_table, (void*) sm.slot_pos, (void*) sm.slot_stamp, (void*) sm.slot_ref,
                        (void*) sm.miss_pos, (void*) sm.miss_slot, (void*) sm.ctl, (void*) sm.slots})
            cudaFree(p);
        cudaFreeHost(h_kv);
    }

    for (void* p : {(void*) d_q, (void*) d_k, (void*) d_v, (void*) d_k_new, (void*) d_v_new, (void*) d_all_pos,
                    (void*) d_ref, (void*) d_got, (void*) d_q8_ref, (void*) d_q8_got, d_scr, (void*) d_qpos,
                    (void*) d_sel, (void*) d_sel_map, (void*) d_alloc_slots, (void*) d_ow_pos})
        cudaFree(p);
    std::printf("sdsa_kv_stream parity: ok (Fp8/Int8/Bf16 bitwise exact)\n");
}
