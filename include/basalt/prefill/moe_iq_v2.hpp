// include/basalt/prefill/moe_iq_v2.hpp - Shared INT8 Tensor-Core fused MoE prefill kernels for 256-value IQ/Q2_K formats
// (Q2_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) at arbitrary 256-aligned (n_embd, n_ff).
//
// Activations are quantized once per token (80 bytes per 64 values: 64 int8 codes + {d0, d1, sum0, sum1}).
// Routing pairs are grouped on the GPU directly against a device expert-blob pointer table (0 = skipped), eliminating
// host syncs and staging copies. Gate/up decodes raw GGUF bytes via cp.async + shared-memory codebooks directly into
// mma.sync.aligned.m16n8k32/k16.s8 fragments with fused clamped SwiGLU + int8 H quantization in the epilogue; down
// consumes H directly into FP32 per-slot outputs.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::iq {

/// Routed rows per work-item tile.
constexpr int kTileRows = 128;

/// Geometry of one uniform MoE layer for `experts_v2`.
struct Geom {
    int gu_type = -1;       ///< ggml type id of gate & up
    int d_type = -1;        ///< ggml type id of down
    int n_embd = 0;         ///< hidden dimension (multiple of 256)
    int n_ff = 0;           ///< expert intermediate dimension (multiple of 256)
    size_t gu_row = 0;      ///< bytes per gate/up row
    size_t d_row = 0;       ///< bytes per down row
    size_t up_off = 0;      ///< byte offset of up matrix inside an expert blob
    size_t down_off = 0;    ///< byte offset of down matrix inside an expert blob
    float clamp = 0.0f;     ///< > 0: cap gate at +clamp and clamp up to [-clamp, +clamp]
};

/// True when the current CUDA device has INT8 MMA and supports `gu_type` / `d_type` at (n_embd, n_ff).
bool supported(int gu_type, int d_type, int n_embd, int n_ff);

/// Bytes of `rows` activation rows of `cols` values (multiple of 64) in natural int8 form (80 B / 64 values).
size_t act_bytes(int64_t rows, int64_t cols);

/// Bytes of the GPU grouping scratch for `n_pairs` routed pairs over `n_expert` experts.
size_t group_bytes(int64_t n_pairs, int n_expert);

/// Device pointer to the total grouped row count written by `group` (for chaining a second slice's `base_off`).
const int32_t* group_total_ptr(const void* scratch, int n_expert);

/// Quantizes `x` [rows][cols] FP32 into `xa` (`act_bytes(rows, cols)`).
void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);

/// Groups routed pairs `ids` [n_pairs = tokens * k] whose `blobs[e] != 0` into `scratch` (`group_bytes`).
/// For each matched pair `i`: writes `slot[i] = base + p` and `src[p] = i / k`, where `base = base_off ? *base_off : 0`.
/// Unmatched pairs (where `blobs[e] == 0`) are not written to `slot`, allowing multiple disjoint slices to populate `slot`.
void group(const int32_t* ids, int64_t n_pairs, int k, int n_expert, const unsigned long long* blobs, void* scratch,
           int32_t* slot, int32_t* src, const int32_t* base_off, void* stream);

/// Builds tile tables in `scratch` from pre-grouped expert row bounds `bounds` [n_expert + 1] (device).
/// Empty experts (`bounds[e + 1] == bounds[e]`) emit zero tiles and their `blobs[e]` entries are never dereferenced.
void group_from_bounds(const int32_t* bounds, int n_expert, void* scratch, void* stream);

/// Runs fused gate/up + clamped SwiGLU + int8 H quantization into `ha` (`act_bytes(n_pairs, g.n_ff)`), then down
/// into `dm` starting at row `(base_off ? *base_off : 0)` with stride `g.n_embd` floats.
void experts_v2(const Geom& g, int n_expert, int64_t n_pairs, const unsigned long long* blobs, void* scratch,
                const void* xa, const int32_t* src, void* ha, float* dm, const int32_t* base_off, void* stream);

/// Same as `experts_v2`, writing down-projection rows as BF16 (`uint16_t`) into `dm_bf16` (halves DRAM traffic).
void experts_v2_bf16(const Geom& g, int n_expert, int64_t n_pairs, const unsigned long long* blobs, void* scratch,
                     const void* xa, const int32_t* src, void* ha, uint16_t* dm_bf16, const int32_t* base_off,
                     void* stream);

}  // namespace basalt::prefill::iq
