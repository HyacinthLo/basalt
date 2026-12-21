// src/prefill/moe_iq_v2.cu - Host entry points for shared INT8 Tensor-Core fused IQ MoE prefill.
#include "moe_iq_v2_dev.cuh"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <mutex>

namespace basalt::prefill::iq {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill moe_iq_v2: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

struct DevInfo {
    bool done = false;
    bool ok = false;
    int sms = 0;
    int occ = 1;
};

std::mutex g_mu;
DevInfo g_dev[32];

template <int WT, bool GU, bool BF16_OUT = false> bool setup_one(int& occ) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, v2_iq_kernel<WT, GU, BF16_OUT>) != cudaSuccess || fa.ptxVersion < 80) return false;
    if (cudaFuncSetAttribute(v2_iq_kernel<WT, GU, BF16_OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             V2Cfg<WT>::SMEM) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, v2_iq_kernel<WT, GU, BF16_OUT>, V2_THREADS,
                                                      V2Cfg<WT>::SMEM) != cudaSuccess ||
        o < 1)
        return false;
    occ = std::min(occ, o);
    return true;
}

const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev & 31];
    if (d.done) return d;
    d.done = true;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
    if (major < 8 || d.sms <= 0) return d;
    int occ = 1 << 20;
    d.ok = setup_one<T_Q2_K, true>(occ) && setup_one<T_IQ1_S, true>(occ) && setup_one<T_IQ2_XXS, true>(occ) &&
           setup_one<T_IQ2_XS, true>(occ) && setup_one<T_IQ2_S, true>(occ) && setup_one<T_IQ3_XXS, true>(occ) &&
           setup_one<T_IQ3_S, true>(occ) &&
           setup_one<T_Q2_K, false, false>(occ) && setup_one<T_IQ1_S, false, false>(occ) &&
           setup_one<T_IQ2_XXS, false, false>(occ) && setup_one<T_IQ2_XS, false, false>(occ) &&
           setup_one<T_IQ2_S, false, false>(occ) && setup_one<T_IQ3_XXS, false, false>(occ) &&
           setup_one<T_IQ3_S, false, false>(occ) &&
           setup_one<T_Q2_K, false, true>(occ) && setup_one<T_IQ1_S, false, true>(occ) &&
           setup_one<T_IQ2_XXS, false, true>(occ) && setup_one<T_IQ2_XS, false, true>(occ) &&
           setup_one<T_IQ2_S, false, true>(occ) && setup_one<T_IQ3_XXS, false, true>(occ) &&
           setup_one<T_IQ3_S, false, true>(occ);
    d.occ = d.ok ? occ : 1;
    cudaGetLastError();
    return d;
}

bool gu_covered(int t) {
    return t == T_Q2_K || t == T_IQ1_S || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S;
}
bool d_covered(int t) {
    return t == T_Q2_K || t == T_IQ1_S || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S;
}

template <int WT, bool GU, bool BF16_OUT = false>
void launch_v2(unsigned grid, const Geom& g, int n_expert, const unsigned long long* blobs, const Tables& tb,
               const void* act, const int32_t* src, void* out, void* dm, const int32_t* base_off, int* ctr,
               cudaStream_t s) {
    v2_iq_kernel<WT, GU, BF16_OUT><<<grid, V2_THREADS, V2Cfg<WT>::SMEM, s>>>(
        g, n_expert, blobs, tb, (const uint8_t*) act, src, (uint8_t*) out, dm, base_off, ctr);
}

template <bool BF16_OUT>
void run_experts_v2(const Geom& g, int n_expert, int64_t n_pairs, const unsigned long long* blobs, void* scratch,
                    const void* xa, const int32_t* src, void* ha, void* dm, const int32_t* base_off, void* stream) {
    if (n_pairs <= 0 || n_expert <= 0) return;
    const DevInfo& d = dev_info();
    if (!d.ok || !gu_covered(g.gu_type) || !d_covered(g.d_type)) {
        basalt::log::error("basalt", "prefill moe_iq_v2: unsupported formats %d / %d", g.gu_type, g.d_type);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(scratch, n_expert);
    int* ctr = item_counters(scratch, n_pairs, n_expert);
    ck(cudaMemsetAsync(ctr, 0, 2 * sizeof(int), s), "v2 counters");
    const int64_t tiles = (n_pairs + kTileRows - 1) / kTileRows + n_expert;
    const unsigned max_grid = (unsigned) std::max(1, d.sms * d.occ);
    const unsigned gr_gu = (unsigned) std::min<int64_t>(tiles * ((2 * g.n_ff) / V2_WR), max_grid);
    const unsigned gr_dn = (unsigned) std::min<int64_t>(tiles * (g.n_embd / V2_WR), max_grid);

    switch (g.gu_type) {
        case T_Q2_K: launch_v2<T_Q2_K, true>(gr_gu, g, n_expert, blobs, tb, xa, src, ha, nullptr, nullptr, ctr, s); break;
        case T_IQ1_S: launch_v2<T_IQ1_S, true>(gr_gu, g, n_expert, blobs, tb, xa, src, ha, nullptr, nullptr, ctr, s); break;
        case T_IQ2_XXS: launch_v2<T_IQ2_XXS, true>(gr_gu, g, n_expert, blobs, tb, xa, src, ha, nullptr, nullptr, ctr, s); break;
        case T_IQ2_XS: launch_v2<T_IQ2_XS, true>(gr_gu, g, n_expert, blobs, tb, xa, src, ha, nullptr, nullptr, ctr, s); break;
        case T_IQ2_S: launch_v2<T_IQ2_S, true>(gr_gu, g, n_expert, blobs, tb, xa, src, ha, nullptr, nullptr, ctr, s); break;
        case T_IQ3_XXS: launch_v2<T_IQ3_XXS, true>(gr_gu, g, n_expert, blobs, tb, xa, src, ha, nullptr, nullptr, ctr, s); break;
        default: launch_v2<T_IQ3_S, true>(gr_gu, g, n_expert, blobs, tb, xa, src, ha, nullptr, nullptr, ctr, s); break;
    }
    switch (g.d_type) {
        case T_Q2_K: launch_v2<T_Q2_K, false, BF16_OUT>(gr_dn, g, n_expert, blobs, tb, ha, src, nullptr, dm, base_off, ctr + 1, s); break;
        case T_IQ1_S: launch_v2<T_IQ1_S, false, BF16_OUT>(gr_dn, g, n_expert, blobs, tb, ha, src, nullptr, dm, base_off, ctr + 1, s); break;
        case T_IQ2_XXS: launch_v2<T_IQ2_XXS, false, BF16_OUT>(gr_dn, g, n_expert, blobs, tb, ha, src, nullptr, dm, base_off, ctr + 1, s); break;
        case T_IQ2_XS: launch_v2<T_IQ2_XS, false, BF16_OUT>(gr_dn, g, n_expert, blobs, tb, ha, src, nullptr, dm, base_off, ctr + 1, s); break;
        case T_IQ2_S: launch_v2<T_IQ2_S, false, BF16_OUT>(gr_dn, g, n_expert, blobs, tb, ha, src, nullptr, dm, base_off, ctr + 1, s); break;
        case T_IQ3_XXS: launch_v2<T_IQ3_XXS, false, BF16_OUT>(gr_dn, g, n_expert, blobs, tb, ha, src, nullptr, dm, base_off, ctr + 1, s); break;
        default: launch_v2<T_IQ3_S, false, BF16_OUT>(gr_dn, g, n_expert, blobs, tb, ha, src, nullptr, dm, base_off, ctr + 1, s); break;
    }
    ck(cudaGetLastError(), "experts_v2");
}

}  // namespace

bool supported(int gu_type, int d_type, int n_embd, int n_ff) {
    if (n_embd <= 0 || n_ff <= 0 || (n_embd % 256) != 0 || (n_ff % 256) != 0) return false;
    return gu_covered(gu_type) && d_covered(d_type) && dev_info().ok;
}

size_t act_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols / 64) * AB; }

size_t group_bytes(int64_t n_pairs, int n_expert) {
    const size_t tiles = (size_t) (n_pairs + kTileRows - 1) / kTileRows + (size_t) n_expert;
    const size_t end = (tiles_at(n_expert) + tiles * sizeof(int2) + 15) / 16 * 16;
    return end + 64;
}

const int32_t* group_total_ptr(const void* scratch, int n_expert) {
    const int32_t* p = (const int32_t*) scratch;
    return p + n_expert + n_expert;  // tb.off[n_expert]
}

void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    quant_act_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "quantize_act");
}

void group(const int32_t* ids, int64_t n_pairs, int k, int n_expert, const unsigned long long* blobs, void* scratch,
           int32_t* slot, int32_t* src, const int32_t* base_off, void* stream) {
    if (n_pairs <= 0 || n_expert <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(scratch, n_expert);
    ck(cudaMemsetAsync(tb.cnt, 0, (size_t) n_expert * sizeof(int32_t), s), "group memset");
    const unsigned cg = std::min(blocks(n_pairs, 256 * 8), 256u);
    count_blobs_kernel<<<cg, 256, (size_t) n_expert * sizeof(int32_t), s>>>(ids, n_pairs, n_expert, blobs, tb.cnt);
    int scan_th = 32;
    while (scan_th < n_expert) scan_th <<= 1;
    scan_tiles_kernel<<<1, scan_th, 0, s>>>(tb, n_expert);
    place_blobs_kernel<<<blocks(n_pairs, 256), 256, 0, s>>>(ids, n_pairs, k, n_expert, blobs, tb, slot, src, base_off);
    ck(cudaGetLastError(), "group");
}

void group_from_bounds(const int32_t* bounds, int n_expert, void* scratch, void* stream) {
    if (n_expert <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(scratch, n_expert);
    int scan_th = 32;
    while (scan_th < n_expert) scan_th <<= 1;
    scan_bounds_kernel<<<1, scan_th, 0, s>>>(bounds, tb, n_expert);
    ck(cudaGetLastError(), "group_from_bounds");
}

void experts_v2(const Geom& g, int n_expert, int64_t n_pairs, const unsigned long long* blobs, void* scratch,
                const void* xa, const int32_t* src, void* ha, float* dm, const int32_t* base_off, void* stream) {
    run_experts_v2<false>(g, n_expert, n_pairs, blobs, scratch, xa, src, ha, dm, base_off, stream);
}

void experts_v2_bf16(const Geom& g, int n_expert, int64_t n_pairs, const unsigned long long* blobs, void* scratch,
                     const void* xa, const int32_t* src, void* ha, uint16_t* dm_bf16, const int32_t* base_off,
                     void* stream) {
    run_experts_v2<true>(g, n_expert, n_pairs, blobs, scratch, xa, src, ha, dm_bf16, base_off, stream);
}

}  // namespace basalt::prefill::iq
