// src/models/mistral5/kernels/scan_parity.hpp - bitwise prompt state and readout over repeated ring turns.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

inline bool test_scan_bits() {
    constexpr int R = 129;
    Rng rng(87);
    const auto data = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float& x : v) x = (rng.unit() - 0.5f) * scale;
        return dev(v);
    };
    const uint64_t outputs[] = {0x921ecac5861ad011ull, 0x428d7b34e39a056cull, 0xa977fb72d9c8b655ull, 0x06ce4ed0568c1fe6ull};
    const uint64_t states[] = {0xd6cb66eb876d07f5ull, 0x0363adaf6a93edd0ull, 0xbbf3f2d2b58798caull, 0x498f8d4f71a0edbdull};
    bool ok = true;
    for (int n = 1; n <= 4; ++n) {
        GdpShape g;
        g.n = n;
        const int lab = g.heads * (1 + n + g.rec_n()), cols = g.out_cols();
        const size_t count = (size_t) cols * kGdpK;
        float* conv = data((size_t) R * g.conv_cols(), 0.125f);
        float* ab = data((size_t) R * lab, 1.f);
        float* state = data(count, 0.0625f);
        float* split = zeros<float>(count);
        cudaMemcpy(split, state, count * sizeof(float), cudaMemcpyDeviceToDevice);
        float* out = zeros<float>((size_t) R * cols);
        gdp_gram(conv, g.conv_cols(), ab, lab, R, g, nullptr);
        gdp_scan_prompt(conv, g.conv_cols(), ab, lab, state, state, R, g, out, nullptr);
        const auto y = host(out, (size_t) R * cols), s = host(state, count);
        const auto hy = fnv1a64(y.data(), y.size() * sizeof(float)), hs = fnv1a64(s.data(), s.size() * sizeof(float));
        ok &= hy == outputs[n - 1] && hs == states[n - 1];
        // Exercise both sides of the first ring wrap, including a separate destination for the state.
        for (int cut : {7, 8, 9, 63}) {
            cudaMemset(out, 0xff, y.size() * sizeof(float));
            gdp_scan_prompt(conv, g.conv_cols(), ab, lab, split, state, cut, g, out, nullptr);
            gdp_scan_prompt(conv + cut * g.conv_cols(), g.conv_cols(), ab + cut * lab, lab, state, state, R - cut, g,
                            out + cut * cols, nullptr);
            ok &= host(out, y.size()) == y && host(state, count) == s;
        }
        cudaFree(split);
        cudaFree(conv), cudaFree(ab), cudaFree(state), cudaFree(out);
    }
    return ok;
}

// Bitwise parity of folded solo decode (gdp_conv_prep_fold + gdp_scan_fold + gdp_save_rec + strided gdp_commit)
// over a mixed speculative sequence (partial accept, full accept, wide >16 lookup, 1-row inplace, final flush).
inline bool test_gdp_fold_bits() {
    bool ok = true;
    constexpr int kStride = 32;
    const int win_rows[] = {5, 5, 17, 1, 4};
    const int win_kept[] = {3, 5, 11, 1, 2};
    constexpr int kSteps = 5;
    int total_rows = 0;
    for (int r : win_rows) total_rows += r;
    for (int taps : {4, 3}) {
        for (int n_steps : {3, 1}) {
            GdpShape s;
            s.heads = 8;
            s.n = n_steps;
            s.conv = taps;
            const int C = s.conv_cols(), ABW = s.heads * (1 + s.n), OC = s.out_cols();
            const int64_t ld = C + 64;
            const size_t S = (size_t) OC * kGdpK, H_sz = (size_t) (taps - 1) * C;
            const auto proj_h = seeded_uniform((size_t) total_rows * ld, -1.f, 1.f, 301u + (unsigned) taps * 10u + n_steps);
            const auto w_h = seeded_uniform((size_t) C * taps, -0.5f, 0.5f, 302u + (unsigned) taps * 10u + n_steps);
            const auto st0_h = seeded_uniform(H_sz, -1.f, 1.f, 303u + (unsigned) taps * 10u + n_steps);
            const auto ab_h = seeded_uniform((size_t) total_rows * ABW, -2.f, 2.f, 304u + (unsigned) taps * 10u + n_steps);
            const auto al_h = seeded_uniform((size_t) s.heads, -1.f, 1.f, 305u + (unsigned) taps * 10u + n_steps);
            const auto dt_h = seeded_uniform((size_t) s.heads, -1.f, 1.f, 306u + (unsigned) taps * 10u + n_steps);
            const auto S0_h = seeded_uniform(S, -0.2f, 0.2f, 307u + (unsigned) taps * 10u + n_steps);

            float *d_proj = dev(proj_h), *d_w = dev(w_h), *d_al = dev(al_h), *d_dt = dev(dt_h);
            // Reference path buffers
            float *r_gs = dev(S0_h), *r_gs_win = zeros<float>(S), *r_gconv = dev(st0_h);
            float *r_in = zeros<float>((size_t) kStride * C), *r_conv = zeros<float>((size_t) kStride * C);
            float *r_ab = zeros<float>((size_t) kStride * ABW), *r_out = zeros<float>((size_t) kStride * OC);
            // Folded path buffers
            float *f_gs = dev(S0_h), *f_gconv = dev(st0_h);
            float *f_rin = zeros<float>((size_t) kStride * C), *f_rconv = zeros<float>((size_t) kStride * C);
            float *f_rab = zeros<float>((size_t) kStride * ABW);
            float *f_wconv = zeros<float>((size_t) kStride * C), *f_wab = zeros<float>((size_t) kStride * ABW);
            float *f_out = zeros<float>((size_t) kStride * OC);
            int32_t* d_pk = zeros<int32_t>(1);

            int row_off = 0, pending = 0;
            for (int step = 0; step < kSteps; ++step) {
                const int R = win_rows[step], K = win_kept[step];
                // Reference window + immediate settle
                cudaMemcpy(r_ab, ab_h.data() + (size_t) row_off * ABW, (size_t) R * ABW * sizeof(float), cudaMemcpyHostToDevice);
                gdp_conv_prep(d_proj + (size_t) row_off * ld, ld, d_w, r_gconv, R, s, r_conv, r_in, r_ab, ABW, d_al, d_dt, nullptr);
                gdp_scan(r_conv, r_ab, ABW, r_gs, R == 1 ? r_gs : r_gs_win, R, s, r_out, nullptr);
                if (R > 1) gdp_commit(r_conv, r_ab, r_gs, 1, K, s, nullptr, kStride);
                gdp_conv_commit(r_in, C, (int64_t) kStride * C, r_gconv, 1, K, s, nullptr);

                // Folded window (consumes `pending` from previous step)
                cudaMemcpy(d_pk, &pending, sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(f_wab, ab_h.data() + (size_t) row_off * ABW, (size_t) R * ABW * sizeof(float), cudaMemcpyHostToDevice);
                gdp_conv_prep_fold(d_proj + (size_t) row_off * ld, ld, d_w, f_gconv, f_rin, R, d_pk, s, f_wconv, f_wab, ABW,
                                   d_al, d_dt, nullptr);
                gdp_scan_fold(f_wconv, f_wab, ABW, f_rconv, f_rab, f_gs, R, d_pk, s, f_out, nullptr);
                if (R > 1) gdp_save_rec(f_wconv, f_wab, f_rconv, f_rab, R, s, nullptr);

                ok &= host(f_out, (size_t) R * OC) == host(r_out, (size_t) R * OC);
                pending = R == 1 ? 0 : K;
                row_off += R;
            }
            // Flush final pending fold via strided gdp_commit + gdp_conv_commit (as checkpoint/prefill does).
            if (pending > 0) {
                gdp_commit(f_rconv, f_rab, f_gs, 1, pending, s, nullptr, kStride);
                gdp_conv_commit(f_rin, C, (int64_t) kStride * C, f_gconv, 1, pending, s, nullptr);
            }
            ok &= host(f_gs, S) == host(r_gs, S);
            ok &= host(f_gconv, H_sz) == host(r_gconv, H_sz);

            for (float* p : {d_proj, d_w, d_al, d_dt, r_gs, r_gs_win, r_gconv, r_in, r_conv, r_ab, r_out,
                             f_gs, f_gconv, f_rin, f_rconv, f_rab, f_wconv, f_wab, f_out})
                cudaFree(p);
            cudaFree(d_pk);
        }
    }
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
