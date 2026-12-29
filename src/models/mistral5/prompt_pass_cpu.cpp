// src/models/mistral5/prompt_pass_cpu.cpp - asynchronous CPU offload of cold off-card experts during PCIe-bound
// streamed prefill passes (PromptPath::prepare_pass_cpu / start_pass_cpu).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "models/mistral5/queued_copy.hpp"

#include <algorithm>
#include <future>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
double pass_gpu_row_ms(double card_ms, double card_rows, double cold_card_ms, double pass_ms) {
    double row_ms = card_rows > 0.0 ? (card_ms / card_rows) : cold_card_ms;
    if (pass_ms > 0.0 && (row_ms <= 0.0 || pass_ms < row_ms)) row_ms = pass_ms;
    return row_ms;
}
}  // namespace

bool PromptPath::pass_cpu_wants(int rows) const {
    if (routed_ || !staging_ || !acts_ || !cpu_mask_d_ || !cpu_ready_ev_ || !routed_fits()) return false;
    if (rows <= 0 || rows_ <= 0 || rows_ > kRoutedRows || copy_ms_.locked <= 0.0) return false;
    const core::ExpertTier* tier = m_.tier();
    const Geometry& g = m_.geo();
    double jms = job_ms_;
    if (card_rows_ <= 0.0) {
        const bk::cpu::ExpertPool* pool = tier->pool();
        const double ms = pool->ms_multi_gu + pool->ms_multi_down;
        jms = routed_cold_job_ms(ms, pool->multi_bytes, m_.pack().experts[0].blob_bytes, cold_job_ms_);
    }
    const double gpu_row = pass_gpu_row_ms(card_ms_, card_rows_, cold_card_ms_, pass_ms_);
    if (jms <= 0.0 || gpu_row <= 0.0) return false;
    const int pass_rows = std::min(rows, std::max(1, pass_cap()) * rows_);
    const int n_chunks = std::max(1, (pass_rows + rows_ - 1) / rows_);
    std::vector<uint8_t> off((size_t) g.n_expert, 0);
    std::vector<std::pair<int, int>> asc;
    for (int l = 0; l < g.n_moe; ++l) {
        bool locked = true;
        for (int e = 0; e < g.n_expert; ++e) {
            const bool is_off = tier->locate(l, e).dev == nullptr && tier->ram_blob(l, e) != nullptr;
            off[(size_t) e] = is_off ? 1 : 0;
            if (is_off && !tier->pinned_blob(l, e)) locked = false;
        }
        choices_.expected_off_asc(l, off.data(), pass_rows, asc);
        const PassCpuPlan plan = plan_pass_cpu(asc, n_chunks, rows_, g.n_latent, g.n_used, bk::cpu::MAXT,
                                               copy_ms_.of(locked), (double) m_.pack().experts[(size_t) l].blob_bytes,
                                               jms, gpu_row * (double) pass_rows);
        if (plan.experts > 0) return true;
    }
    return false;
}

void PromptPath::prepare_pass_cpu(int call_rows, int pass_chunks, uint64_t untouched, cudaStream_t st) {
    pass_cpu_ = false;
    pass_cpu_rows_ = 0;
    pass_cpu_mask_.clear();
    pass_cpu_n_.clear();
    if (routed_ || !staging_ || !acts_ || !cpu_mask_d_ || !cpu_ready_ev_ || !routed_fits()) return;
    if (call_rows <= 0 || rows_ <= 0 || rows_ > kRoutedRows || pass_chunks <= 0 || copy_ms_.locked <= 0.0) return;
    core::ExpertTier* tier = m_.tier();
    const Geometry& g = m_.geo();
    if (card_rows_ <= 0.0) {
        const bk::cpu::ExpertPool* pool = tier->pool();
        const double ms = pool->ms_multi_gu + pool->ms_multi_down;
        job_ms_ = routed_cold_job_ms(ms, pool->multi_bytes, m_.pack().experts[0].blob_bytes, cold_job_ms_);
    }
    const double gpu_row = pass_gpu_row_ms(card_ms_, card_rows_, cold_card_ms_, pass_ms_);
    if (job_ms_ <= 0.0 || gpu_row <= 0.0) return;

    const int NL = g.n_moe, NE = g.n_expert;
    const int pass_rows = std::min(call_rows, pass_chunks * rows_);
    const int n_chunks = std::max(1, (pass_rows + rows_ - 1) / rows_);
    pass_cpu_mask_.assign((size_t) NL * NE, 0);
    pass_cpu_n_.assign((size_t) NL, 0);

    std::vector<uint8_t> off((size_t) NE, 0);
    std::vector<std::pair<int, int>> asc;
    int total_cpu = 0, total_off = 0;
    for (int l = 0; l < NL; ++l) {
        bool locked = true;
        int n_off = 0;
        for (int e = 0; e < NE; ++e) {
            const bool is_off = tier->locate(l, e).dev == nullptr && !tier->lent_copy(l, e, untouched) &&
                                tier->ram_blob(l, e) != nullptr;
            off[(size_t) e] = is_off ? 1 : 0;
            if (is_off) {
                ++n_off;
                if (!tier->pinned_blob(l, e)) locked = false;
            }
        }
        total_off += n_off;
        choices_.expected_off_asc(l, off.data(), pass_rows, asc);
        const PassCpuPlan plan = plan_pass_cpu(asc, n_chunks, rows_, g.n_latent, g.n_used, bk::cpu::MAXT,
                                               copy_ms_.of(locked), (double) m_.pack().experts[(size_t) l].blob_bytes,
                                               job_ms_, gpu_row * (double) pass_rows);
        for (int k = 0; k < plan.experts; ++k) pass_cpu_mask_[(size_t) l * NE + asc[(size_t) k].second] = 1;
        pass_cpu_n_[(size_t) l] = plan.experts;
        total_cpu += plan.experts;
    }
    if (total_cpu == 0) {
        pass_cpu_mask_.clear();
        pass_cpu_n_.clear();
        return;
    }
    if (cudaMemcpyAsync(cpu_mask_d_, pass_cpu_mask_.data(), pass_cpu_mask_.size(), cudaMemcpyHostToDevice, st) !=
        cudaSuccess) {
        (void) cudaGetLastError();
        pass_cpu_mask_.clear();
        pass_cpu_n_.clear();
        return;
    }
    pass_cpu_ = true;
    pass_cpu_rows_ = call_rows;
    basalt::log::info("basalt mistral5",
                      "prompt path: pass CPU offload, %.0f of %.0f off-card experts/layer on CPU for %d-row pass (%d chunk%s, %.3f ms/copy, %.3f ms/job)",
                      (double) total_cpu / NL, (double) total_off / NL, pass_rows, n_chunks, n_chunks > 1 ? "s" : "",
                      copy_ms_.locked, job_ms_);
}

void PromptPath::start_pass_cpu(int l, const float* lat, const int32_t* ids, int rows, cudaStream_t st) {
    if (routed_ || !pass_cpu_ || l < 0 || l >= (int) pass_cpu_n_.size() || pass_cpu_n_[(size_t) l] <= 0 || !lat || !ids ||
        rows <= 0 || rows > kRoutedRows)
        return;
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, K = g.n_used, n = rows * K;
    core::ExpertTier* tier = m_.tier();
    const uint8_t* const* host = off_host_.data() + (size_t) l * NE;
    const uint8_t* mask = pass_cpu_mask_.data() + (size_t) l * NE;

    // Enqueue full-duplex D2H of routing choices and latent rows on `st` while `lat` is live (before gdp_input aliases
    // w.proj). FIFO ordering on `st` also guarantees any prior chunk's scatter_rows_f32 finished reading cpu_out_/dst_h_.
    queue_copy(ids_h_, ids, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st, "pass CPU choices");
    queue_copy(lat_h_, lat, (size_t) rows * LT * sizeof(float), cudaMemcpyDeviceToHost, st, "pass CPU activations");
    if (cudaEventRecord(cpu_ready_ev_, st) != cudaSuccess)
        throw std::runtime_error("mistral5 prompt: cannot record pass CPU ready event");

    const bk::cpu::NativeFmt* f = late_f_ = &tier->fmt(l);
    bk::cpu::ExpertPool* pool = tier->pool();
    const int dev = m_.device();
    cpu_fut_ = std::async(std::launch::async | std::launch::deferred, [this, dev, f, pool, l, rows, NE, LT, K, n, host, mask] {
        const core::OnDevice od(dev);
        if (!od.ok() || cudaEventSynchronize(cpu_ready_ev_) != cudaSuccess) return -1.0;
        const auto t = std::chrono::steady_clock::now();
        std::fill(chosen_.begin(), chosen_.end(), 0);
        std::fill(quant_.begin(), quant_.begin() + rows, 0);
        pool_turn();
        late_.clear();
        for (int i = 0; i < n; ++i) {
            const int e = ids_h_[i];
            if (e < 0 || e >= NE) continue;
            ++chosen_[(size_t) e];
            if (!mask[e]) continue;
            if (cpu_n_ < kRoutedPoolRows) pool_pair({i, e, host[e]});
            else late_.push_back({i, e, host[e]});
            quant_[(size_t) (i / K)] = 1;
        }
        choices_.saw(l, chosen_, rows);
        units_ = routed_turn_units(jobs_.size(), cpu_n_, bk::cpu::MAXT);
        ++pc_layers_;
        pc_experts_ += (uint64_t) pass_cpu_n_[(size_t) l];
        pc_pairs_ += (uint64_t) cpu_n_ + (uint64_t) late_.size();
        if (cpu_n_ <= 0) return 0.0;
        constexpr int kQChunk = 16;
        struct QuantCtx {
            const bk::cpu::NativeFmt* f;
            const char* quant;
            const float* lat;
            uint8_t* acts;
            size_t stride;
            int rows, lt;
        } qctx{f, quant_.data(), lat_h_, acts_, act_stride_, rows, LT};
        auto qfn = [](void* p, int blk) {
            const auto& q = *static_cast<const QuantCtx*>(p);
            const int end = std::min(q.rows, (blk + 1) * kQChunk);
            for (int r = blk * kQChunk; r < end; ++r)
                if (q.quant[r]) bk::cpu::native_quant_act(*q.f, q.lat + (size_t) r * q.lt, q.acts + (size_t) r * q.stride);
        };
        const int nblk = (rows + kQChunk - 1) / kQChunk;
        if (rows >= 128) pool->parallel_for(nblk, qfn, &qctx);
        else for (int b = 0; b < nblk; ++b) qfn(&qctx, b);
        pool->run_split_multi_native(*f, jobs_.data(), (int) jobs_.size());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    });
    cpu_pending_ = true;
}

void PromptPath::pass_cpu_end() {
    if (cpu_pending_) cpu_fut_.wait(), cpu_pending_ = false;
    if (pc_layers_) {
        basalt::log::info("basalt mistral5",
                          "prompt path: pass CPU offload ran %llu layer-chunks, %.0f cold experts/layer, %.0f pairs/chunk (%.3f ms/job)",
                          (unsigned long long) pc_layers_, (double) pc_experts_ / pc_layers_,
                          (double) pc_pairs_ / pc_layers_, job_ms_);
    }
    pc_layers_ = pc_experts_ = pc_pairs_ = 0;
    pass_cpu_ = false;
    pass_cpu_rows_ = 0;
    pass_cpu_mask_.clear();
    pass_cpu_n_.clear();
}

}  // namespace basalt::models::mistral5
