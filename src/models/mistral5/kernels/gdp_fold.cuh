// src/models/mistral5/kernels/gdp_fold.cuh - vectorized 4-tap decode conv+prep, folded previous-window commit-in-scan,
// and compact k/v+ab record save kernels (included inside ops.cu's private namespace after gdp_scan.cuh).
#pragma once

// Vectorized 4-tap decode conv+prep: 1 warp (32 lanes) per 128-column vector, iterating over all `rows` in registers
// so weights and conv history are read once per window. Zero __syncthreads() and zero SMEM bank conflicts via padded
// 132-float transpose (keeping conv_prep_row / gdp_prep's exact bitwise lane reduction order).
// When Fold == true:
//   - reads *prev_kept: if > 0, advances conv history `state` in place from `rec_in` before processing the new window
//   - for rows > 1: overwrites rec_in[0..rows-1] with new raw inputs (same thread reads then writes its c4 -> race-free)
//   - for rows == 1: advances `state` by row 0 in place (skipping any subsequent gdp_conv_commit)
// When Fold == false:
//   - leaves `state` untouched and copies raw inputs to `rec_in` (if non-null) for every row.
template <bool Fold>
__global__ void __launch_bounds__(32)
gdp_conv_prep_v4_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w, float* state,
                        float* rec_in, int cols, int rows, const int32_t* __restrict__ prev_kept,
                        float* __restrict__ out, float* __restrict__ ab, int64_t ld_ab,
                        const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads, int n,
                        float decay_lb) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int lane = threadIdx.x;
    const int vec = (int) blockIdx.x;
    const int nvec = cols / kGdpK;
    if (vec == nvec) {
        for (int r = 0; r < rows; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = lane; i < heads * (1 + n); i += 32) {
                const float x = abr[i];
                abr[i] = i < heads ? expf(fmaxf(-expf(a_log[i]) * softplusf(x + dt_bias[i]), decay_lb))
                                   : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int c0 = vec * kGdpK + lane * 4;
    const int c4 = c0 >> 2;
    const int cols4 = cols >> 2, ld4 = (int) (ld >> 2);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* proj4 = reinterpret_cast<const float4*>(proj);
    float4* state4 = reinterpret_cast<float4*>(state);
    float4* rec4 = reinterpret_cast<float4*>(rec_in);
    float4* out4 = reinterpret_cast<float4*>(out);

    float4 wt[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wt[i] = w4[c0 + i];

    float4 xs[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) xs[j] = state4[(size_t) j * cols4 + c4];

    if constexpr (Fold) {
        const int pk = prev_kept ? *prev_kept : 0;
        if (pk > 0) {
            // Compile-time selection avoids any runtime array indexing into xs[] (zero local spills).
            const float4 n0 = pk >= 3 ? rec4[(size_t) (pk - 3) * cols4 + c4] : (pk == 2 ? xs[2] : xs[1]);
            const float4 n1 = pk >= 2 ? rec4[(size_t) (pk - 2) * cols4 + c4] : xs[2];
            const float4 n2 = rec4[(size_t) (pk - 1) * cols4 + c4];
            xs[0] = n0;
            xs[1] = n1;
            xs[2] = n2;
            if (rows > 1) {
                state4[(size_t) 0 * cols4 + c4] = xs[0];
                state4[(size_t) 1 * cols4 + c4] = xs[1];
                state4[(size_t) 2 * cols4 + c4] = xs[2];
            }
        }
    }

    __shared__ float v[132];
    const bool norm = vec < heads * (1 + n);
    for (int r = 0; r < rows; ++r) {
        const float4 cur = proj4[(size_t) r * ld4 + c4];
        if constexpr (Fold) {
            if (rows > 1 && rec4) rec4[(size_t) r * cols4 + c4] = cur;
        } else {
            if (rec4) rec4[(size_t) r * cols4 + c4] = cur;
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        acc[0] += wt[0].x * xs[0].x; acc[0] += wt[0].y * xs[1].x; acc[0] += wt[0].z * xs[2].x; acc[0] += wt[0].w * cur.x;
        acc[1] += wt[1].x * xs[0].y; acc[1] += wt[1].y * xs[1].y; acc[1] += wt[1].z * xs[2].y; acc[1] += wt[1].w * cur.y;
        acc[2] += wt[2].x * xs[0].z; acc[2] += wt[2].y * xs[1].z; acc[2] += wt[2].z * xs[2].z; acc[2] += wt[2].w * cur.z;
        acc[3] += wt[3].x * xs[0].w; acc[3] += wt[3].y * xs[1].w; acc[3] += wt[3].z * xs[2].w; acc[3] += wt[3].w * cur.w;
        xs[0] = xs[1];
        xs[1] = xs[2];
        xs[2] = cur;
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = acc[i] / (1.0f + expf(-acc[i]));
        if (norm) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = lane * 4 + i;
                v[idx + (idx >> 5)] = y[i];
            }
            __syncwarp();
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float val = v[lane + 33 * i];
                ss += val * val;
            }
            ss = warp_sum(ss);
            const float inv = __shfl_sync(0xffffffffu, lane == 0 ? 1.0f / sqrtf(ss + 1e-6f) : 0.f, 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) y[i] *= inv;
        }
        out4[(size_t) r * cols4 + c4] = make_float4(y[0], y[1], y[2], y[3]);
    }
    if constexpr (Fold) {
        if (rows == 1) {
            state4[(size_t) 0 * cols4 + c4] = xs[0];
            state4[(size_t) 1 * cols4 + c4] = xs[1];
            state4[(size_t) 2 * cols4 + c4] = xs[2];
        }
    }
}

// General compile-time-TAPS folded conv+prep fallback (taps in 2..9 or unaligned pointers; zero local-memory spills).
template <int TAPS>
__global__ void __launch_bounds__(kGdpK)
gdp_conv_prep_fold_gen_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w, float* state,
                              float* rec_in, int cols, int rows, const int32_t* __restrict__ prev_kept,
                              float* __restrict__ out, float* __restrict__ ab, int64_t ld_ab,
                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads, int n,
                              float decay_lb) {
    constexpr int H = TAPS - 1;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int t = threadIdx.x;
    const int vec = (int) blockIdx.x;
    const int nvec = cols / kGdpK;
    if (vec == nvec) {
        for (int r = 0; r < rows; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = t; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? expf(fmaxf(-expf(a_log[i]) * softplusf(x + dt_bias[i]), decay_lb))
                                   : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float wt[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) wt[j] = w[(size_t) c * TAPS + j];

    float xs[H];
    const int pk = prev_kept ? *prev_kept : 0;
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const int src = pk - H + i;
        xs[i] = src >= 0 ? rec_in[(size_t) src * cols + c] : state[(size_t) (H + src) * cols + c];
    }
    if (pk > 0 && rows > 1) {
#pragma unroll
        for (int i = 0; i < H; ++i) state[(size_t) i * cols + c] = xs[i];
    }

    __shared__ float v[kGdpK];
    __shared__ float inv_s;
    const bool norm = vec < heads * (1 + n);
    for (int r = 0; r < rows; ++r) {
        const float cur = proj[(size_t) r * ld + c];
        if (rows > 1 && rec_in) rec_in[(size_t) r * cols + c] = cur;
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < H; ++j) acc += wt[j] * xs[j];
        acc += wt[H] * cur;
#pragma unroll
        for (int j = 0; j + 1 < H; ++j) xs[j] = xs[j + 1];
        xs[H - 1] = cur;
        float y = acc / (1.0f + expf(-acc));
        if (norm) {
            v[t] = y;
            __syncthreads();
            if (t < 32) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
                ss = warp_sum(ss);
                if (t == 0) inv_s = 1.0f / sqrtf(ss + 1e-6f);
            }
            __syncthreads();
            y *= inv_s;
        }
        out[(size_t) r * cols + c] = y;
    }
    if (rows == 1) {
#pragma unroll
        for (int i = 0; i < H; ++i) state[(size_t) i * cols + c] = xs[i];
    }
}

// Folded decode scan: replays *prev_kept rows from (rec_conv, rec_ab) into `state` in registers (without computing q.s),
// writes committed `state` when rows > 1, then scans the current window (conv, ab) writing `out` (and never writing gs_win).
// When rows == 1, writes the final post-window `state` once.
template <int N, int Warps = kScanWarps>
__global__ void __launch_bounds__(Warps * 32)
gdp_scan_fold_kernel(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                     const float* __restrict__ rec_conv, const float* __restrict__ rec_ab, float* state, int rows,
                     const int32_t* __restrict__ prev_kept, int heads, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * Warps + (threadIdx.x >> 5);
    if (gw >= heads * kGdpV) return;
    const int h = gw / kGdpV, v = gw % kGdpV;
    float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = srow[lane + 32 * i];
    const int pk = prev_kept ? *prev_kept : 0;
    if (pk > 0) {
        scan_step_rows<N, false>(s, rec_conv, rec_ab, ld_ab, pk, heads, h, v, lane, nullptr);
        if (rows > 1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) srow[lane + 32 * i] = s[i];
        }
    }
    scan_step_rows<N, true>(s, conv, ab, ld_ab, rows, heads, h, v, lane, out);
    if (rows == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) srow[lane + 32 * i] = s[i];
    }
}

// Persist the current window's (k, v) conv rows (skipping q, which commit/replay never reads) and prepared ab rows
// into the session's per-layer record buffers for the next window's folded commit.
__global__ void __launch_bounds__(256)
gdp_save_rec_kernel(const float* __restrict__ src_conv, const float* __restrict__ src_ab,
                    float* __restrict__ dst_conv, float* __restrict__ dst_ab, int q4, int kv4, int cols4, int abw) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = (int) blockIdx.y;
    const int idx = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (idx < kv4) {
        const size_t off = (size_t) r * (size_t) cols4 + (size_t) q4 + (size_t) idx;
        reinterpret_cast<float4*>(dst_conv)[off] = reinterpret_cast<const float4*>(src_conv)[off];
    }
    if (blockIdx.x == 0) {
        const float* sa = src_ab + (size_t) r * abw;
        float* da = dst_ab + (size_t) r * abw;
        for (int i = (int) threadIdx.x; i < abw; i += 256) da[i] = sa[i];
    }
}
