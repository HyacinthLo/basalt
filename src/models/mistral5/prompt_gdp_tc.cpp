// src/models/mistral5/prompt_gdp_tc.cpp - strip scratch allocation for the chunk-16 tensor-core GDP prompt scan.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/gdp_tc_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::mistral5 {

uint64_t PromptPath::gdp_tc_reserve_bytes(int rows) const {
    const Geometry& g = m_.geo();
    const int chunks = gdp_tc_choose_chunks(rows, g.gdp.n, g.gdp.heads, boundary_ >= 0);
    return chunks ? core::cuda_malloc_bytes(gdp_scan_tc_prompt_strip_bytes(g.gdp, chunks)) : 0;
}

bool PromptPath::alloc_gdp_tc_buf(bool protect, bool loan_ok, uint64_t loan_pool, uint64_t margin, uint64_t& untouched,
                                  std::string& err) {
    loan_pool &= ~uint64_t(255);
    gdp_tc_scr_ = nullptr, gdp_tc_bytes_ = 0, untouched = loan_pool;
    const Geometry& g = m_.geo();
    const int max_chunks = gdp_tc_choose_chunks(rows_, g.gdp.n, g.gdp.heads, boundary_ >= 0);
    if (!max_chunks) return true;
    core::ExpertTier* tier = m_.tier();
    const uint64_t floor_m = (tier ? tier->free_floor() : 0) + margin;
    uint64_t spare = 0;
    size_t free_now = 0, total_now = 0;
    const cudaError_t me = core::gpu_mem_info(&free_now, &total_now);
    if (me != cudaSuccess) {
        if (me != cudaErrorMemoryAllocation) {
            free_all();
            err = std::string("cannot query free memory for gdp scan tc scratch: ") + cudaGetErrorString(me);
            return false;
        }
        (void) cudaGetLastError();
    } else {
        spare = free_now > floor_m ? (uint64_t) free_now - floor_m : 0;
    }
    const auto try_chunks = [&](int chunks) -> int {
        const uint64_t b = gdp_scan_tc_prompt_strip_bytes(g.gdp, chunks);
        if (!b) return 0;
        const uint64_t own = core::cuda_malloc_bytes(b);
        for (int attempt = 0; attempt < 2; ++attempt) {
            const GdpTcPlan tp = plan_gdp_tc(b, own, loan_ok ? loan_pool : 0, spare);
            if (tp.mode == GdpTcMode::None) return 0;
            if (tp.mode == GdpTcMode::Owned) {
                bool p_ok = true;
                void* p = core::device_take(bufs_.owned, b, p_ok);
                if (p_ok && p && ((uintptr_t) p & 15u) == 0) {
                    gdp_tc_scr_ = p, gdp_tc_bytes_ = (size_t) b;
                    basalt::log::info("basalt mistral5", "gdp scan tc scratch: %llu MiB (%d chunks, owned)",
                                      (unsigned long long) (b >> 20), chunks);
                    return 1;
                }
                if (!p_ok) {
                    const cudaError_t last = cudaPeekAtLastError();
                    if (last != cudaSuccess && last != cudaErrorMemoryAllocation) {
                        free_all();
                        err = std::string("cannot allocate gdp scan tc scratch: ") + cudaGetErrorString(last);
                        return -1;
                    }
                    if (last == cudaErrorMemoryAllocation) (void) cudaGetLastError();
                }
                if (spare == 0) return 0;
                spare = 0;   // OOM on spare VRAM: retry tail of the remaining loan prefix
                continue;
            }
            uint8_t* p = bufs_.base ? bufs_.base + tp.loan_offset : nullptr;
            if (p && ((uintptr_t) p & 15u) == 0) {
                gdp_tc_scr_ = p, gdp_tc_bytes_ = (size_t) b;
                untouched = tp.untouched;
                if (!protect) bufs_.left = untouched;
                basalt::log::info("basalt mistral5", "gdp scan tc scratch: %llu MiB (%d chunks, loan)",
                                  (unsigned long long) (b >> 20), chunks);
                return 1;
            }
            return 0;
        }
        return 0;
    };
    int st = try_chunks(max_chunks);
    if (st != 0) return st > 0;
    // Adaptive fallback: step strip chunks down into whatever spare VRAM or eligible loan tail remains.
    const uint64_t own_cap = spare > (2ull << 20) ? spare - (2ull << 20) : 0;
    const int fit_own = gdp_tc_fit_chunks(max_chunks, g.gdp.heads, own_cap);
    const int fit_loan = loan_ok ? gdp_tc_fit_chunks(max_chunks, g.gdp.heads, loan_pool) : 0;
    const int fit = std::max(fit_own, fit_loan);
    if (fit >= kGdpTcMinChunks && fit < max_chunks) {
        st = try_chunks(fit);
        if (st < 0) return false;
    }
    return true;
}

void PromptPath::log_gdp_tc_summary() {
    if (gdp_tc_calls_ == 0 && gdp_tc_fallbacks_ == 0) return;
    basalt::log::info("basalt mistral5", "gdp scan tc: %llu dispatched, %llu fallback",
                      (unsigned long long) gdp_tc_calls_, (unsigned long long) gdp_tc_fallbacks_);
    gdp_tc_calls_ = gdp_tc_fallbacks_ = 0;
}

}  // namespace basalt::models::mistral5
