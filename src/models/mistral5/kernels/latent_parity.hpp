// src/models/mistral5/kernels/latent_parity.hpp - weighted expert rows and latent normalization.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

inline bool test_latent_combine_width(int L, uint64_t frozen_hash) {
    constexpr int R = 5, K = 10;
    constexpr float eps = 1e-5f;
    auto e = seeded_uniform((size_t) R * K * L, -1, 1, 8), wr = seeded_uniform((size_t) R * K, 0, 1, 9), nm = seeded_uniform(L, 0.5f, 1.5f, 10);
    float *d_e = dev(e), *d_wr = dev(wr), *d_nm = dev(nm), *d_lc = zeros<float>((size_t) R * L);
    latent_combine(d_e, d_wr, R, K, L, d_nm, eps, d_lc, nullptr);
    std::vector<double> lc((size_t) R * L);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < L; ++i) {
            double v = 0;
            for (int j = 0; j < K; ++j) v += (double) wr[(size_t) r * K + j] * e[((size_t) r * K + j) * L + i];
            lc[(size_t) r * L + i] = v;
            ss += v * v;
        }
        for (int i = 0; i < L; ++i) lc[(size_t) r * L + i] *= nm[i] / std::sqrt(ss / L + eps);
    }
    const auto combined = host(d_lc, lc.size());
    bool ok = rel_err(combined, lc, 1e-2) < 1e-4;
    report_error(L == 768 ? "latent_combine 768" : "latent_combine 1536", combined, lc);
    if (frozen_hash) ok &= fnv1a64(combined.data(), combined.size() * sizeof(float)) == frozen_hash;
    // A zero-weight slot exercises the general kernel with the same nonzero contributions.
    std::vector<float> padded((size_t) R * (K + 1) * L), weights((size_t) R * (K + 1));
    for (int r = 0; r < R; ++r) {
        std::copy_n(e.data() + (size_t) r * K * L, (size_t) K * L, padded.data() + (size_t) r * (K + 1) * L);
        std::copy_n(wr.data() + (size_t) r * K, K, weights.data() + (size_t) r * (K + 1));
    }
    float *pe = dev(padded), *pw = dev(weights);
    latent_combine(pe, pw, R, K + 1, L, d_nm, eps, d_lc, nullptr);
    ok &= std::memcmp(host(d_lc, lc.size()).data(), combined.data(), combined.size() * sizeof(float)) == 0;
    cudaFree(pe), cudaFree(pw);
    for (int n : {1, 4}) {
        const int off = R - n;
        auto run = [&] {
            latent_combine(d_e + (size_t) off * K * L, d_wr + (size_t) off * K, n, K, L, d_nm, eps, d_lc, nullptr);
        };
        run();
        ok &= std::memcmp(host(d_lc, (size_t) n * L).data(), combined.data() + (size_t) off * L, (size_t) n * L * sizeof(float)) == 0;
        const double us = time_us(run, 1000);
        const double bytes = 4. * (n * (K * L + K + L) + L);
        std::printf("bench latent_combine %d T%d %.3f us %.1f effective GB/s\n", L, n, us, bytes / (us * 1000.));
    }
    cudaFree(d_e), cudaFree(d_wr), cudaFree(d_nm), cudaFree(d_lc);
    return ok;
}

inline bool test_latent_combine() {
    return test_latent_combine_width(768, 0x2c602836f1c6f21cull) && test_latent_combine_width(1536, 0);
}

}  // namespace basalt::models::mistral5::kernel_test
