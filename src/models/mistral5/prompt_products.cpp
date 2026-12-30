#include "models/mistral5/prompt.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/queued_copy.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes) {
    if (!planes) planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    // after the stream, which resets a handle to the default pool this model's start shrinks (blas_own_workspaces)
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const uint16_t* x_hi, const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
                       const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
                       float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, st, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    gemm_xb(lat_down, g.n_latent, E, x_hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, x_hi, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, x_lo, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::quantize_latent(const float* lat, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st, bool lat_ready) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (!lat_ready) quantize_latent(lat, rows, st);
    if (staging_ && routed_) return experts_routed(l, lat, ids, rows, out, st);
    const int32_t* gpu_ids = ids;
    if (staging_ && pass_cpu_ && l < (int) pass_cpu_n_.size() && pass_cpu_n_[(size_t) l] > 0) {
        if (!cpu_pending_) start_pass_cpu(l, lat, ids, rows, st);
        split_peer_ids(ids, cpu_mask_d_ + (size_t) l * NE, ids_d_, nullptr, rows * g.n_used, st);
        gpu_ids = ids_d_;
    }
    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);
    const bool colmajor_dn = m_.tier() && m_.tier()->fmt(l).sparse_down;
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, gpu_ids, rows,
                    (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors);
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_ && l + 1 == g.n_moe && pass_timed_ && cudaEventRecord(pass_ev_[1], st) == cudaSuccess) timed_rows_ = pass_rows_;
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (l + 1 < g.n_moe) {
            std::string err;
            if (!issue(l + 1, rows, st, err)) throw std::runtime_error(err);
        }
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || (heads != 4 && heads != 8) || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k ||
        pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel, heads);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st, heads);
    return true;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

bool PromptPath::issue(int l, int rows, cudaStream_t st, std::string& err) {
    if (l == 0 && !peer_ping_.empty()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_peer_ping_ >= std::chrono::milliseconds(1500)) {
            if (!ping_direct_peers(err)) return false;
            last_peer_ping_ = now;
        }
    }
    const int b = l % banks_;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are on one card, or on each of them with split homes; where a card reaches the main card its homes
    // go card to card (below)
    const size_t n_cards = m_.tier()->peers().size();
    std::vector<char> on_card(n_cards, 0);
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) on_card[(size_t) x.card] = 1;
    const auto direct_of = [&](size_t card) { return !direct_.empty() && direct_[card]; };
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card] || direct_of(card)) continue;
        const core::OnDevice there(m_.tier()->peers()[card]->device());   // back on the main card also when a copy is refused
        cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[card]);
        cudaEventRecord(bounce_.out[card * 2 + b], bounce_.st[card]);
    }
    const auto queue = [&](int half, const Staged& x) {
        batch_dst_.push_back(staging_ + ((size_t) half * stage_n_ + x.k) * slot);
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    };
    if (file_on_) read_files(l);   // they land while the RAM tier's go over the link
    for (Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        if (x.ready) {
            x.ready = false;
        } else if (x.batch) {
            queue(b, x);
        } else if (!x.file || !file_on_) {
            uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
            if (const cudaError_t e = cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
                e != cudaSuccess) {
                (void) cudaGetLastError();
                batch_dst_.clear();
                batch_src_.clear();
                batch_len_.clear();
                // A bounced peer's outgoing copies are not yet ordered behind the main device's copy stream.
                const auto join = [](cudaStream_t stream) {
                    if (cudaStreamSynchronize(stream) == cudaSuccess) return true;
                    (void) cudaGetLastError();
                    return cudaDeviceSynchronize() == cudaSuccess;
                };
                const core::OnDevice on_main(m_.device());
                bool drained = on_main.ok() && join(copy_);
                for (size_t card = 0; drained && card < n_cards; ++card) {
                    if (!on_card[card] || direct_of(card)) continue;
                    const core::OnDevice there(m_.tier()->peers()[card]->device());
                    drained = there.ok() && join(bounce_.st[card]);
                }
                if (!drained) {
                    // Cleanup cannot release staging or lender homes while a copy may still use them.
                    platform::arm_hard_exit_deadline(1, core::kEndEngineDeadlineMs);
                    try {
                        basalt::log::error("basalt mistral5", "cannot drain prompt transfers after a pageable expert copy failed: %s",
                                           core::cuda_error_text(e).c_str());
                        core::end_engine(1);
                    } catch (...) {
                        platform::hard_exit(1);
                    }
                }
                require_queued(e, "pageable expert weights");
            }
        }
    }
    // Both halves are free at the start of a pass. On wide chunks the dense blocks can
    // cover a full layer of transfers. Fill a short first batch from the second layer.
    if (banks_ == 2 && l == 0 && rows >= kHomeChunk && ram_.size() > 1 && m_.tier()->peers().empty()) {
        cudaStreamWaitEvent(copy_, done_[1], 0);
        for (Staged& x : ram_[1]) {
            if (batch_dst_.size() >= (size_t) stage_n_) break;
            if (x.ready || !x.batch) continue;
            queue(1, x);
            x.ready = true;
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card]) continue;
        if (direct_of(card)) {   // one hop: the second card's memory into the staging, on the main card's copy stream
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(x.peer);
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyDeviceToDevice, copy_);
        } else {
            cudaStreamWaitEvent(copy_, bounce_.out[card * 2 + b], 0);
            for (const Staged& x : ram_[(size_t) l]) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(bounce_slot(b, x.bk));
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
        }
    }
    if (file_on_ && !copy_files(l, st, err)) return false;
    cudaEventRecord(copied_[b], copy_);
    return true;
}

void PromptPath::start(cudaStream_t st) {
    first_pending_ = staging_ && m_.geo().n_moe > 0 && !routed_;
    pass_rows_ = 0;
    if (!first_pending_) return;
    cudaEventRecord(done_[0], st);   // the previous pass has finished reading both buffers
    cudaEventRecord(done_[1], st);
    timed_rows_ = 0;
    pass_timed_ = pass_ev_[1] && cudaEventRecord(pass_ev_[0], st) == cudaSuccess;
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

}  // namespace basalt::models::mistral5
