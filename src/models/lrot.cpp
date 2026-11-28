#include "models.h"
#include "llama-impl.h"

#include <cstdlib>

// learned cache transform: x [d, n_h, n_tokens] times a matrix. M is {d, d}, one for the layer, or {d, d, n_g}, one per
// KV head; the n_h heads then come as n_g groups of n_h / n_g, in order
ggml_tensor * llama_lrot_mul(ggml_context * ctx0, ggml_tensor * M, ggml_tensor * x, int64_t d, int64_t n_h, int64_t n_tokens) {
    x = llm_cont(ctx0, x);   // no copy when x is contiguous already (as lokl.6's transform)
    if (ggml_n_dims(M) < 3) {
        return ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, M, ggml_reshape_2d(ctx0, x, d, n_h * n_tokens)), d, n_h, n_tokens);
    }
    const int64_t n_g = M->ne[2];
    const int64_t r   = n_h / n_g;
    x = ggml_reshape_4d(ctx0, x, d, r, n_g, n_tokens);
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 1, 3, 2));  // {d, r, n_tokens, n_g}
    x = ggml_mul_mat(ctx0, M, ggml_reshape_3d(ctx0, x, d, r * n_tokens, n_g));
    x = ggml_reshape_4d(ctx0, x, d, r, n_tokens, n_g);
    x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 1, 3, 2));  // {d, r, n_g, n_tokens}
    return ggml_reshape_3d(ctx0, x, d, n_h, n_tokens);
}

// Shaped rounding of a q4_1 / q5_1 cache. x {d, n_g, n_tokens} holds the vectors the cache is about to round in blocks
// of 32 (a minimum and a step per block). Plain rounding takes every number to its nearest level, so the error is
// equally large in every direction. ggml_round_shaped rounds the numbers of a vector in order and, before each one,
// takes off it a share of the earlier numbers' rounding errors, given by the head's matrix T {d, d, n_g} (computed
// offline from what the queries, or the output, are sensitive to), which leaves the error where it matters least.
// The result lies on each block's levels, so the stock writer stores those very levels: the cache format and every
// reader are unchanged.
ggml_tensor * llama_lrot_shape(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * T, ggml_type type) {
    if (T == nullptr || (type != GGML_TYPE_Q4_1 && type != GGML_TYPE_Q5_1)) {
        return x;
    }
    static const bool off = getenv("LLAMA_KV_SHAPE_OFF") != nullptr && atoi(getenv("LLAMA_KV_SHAPE_OFF")) != 0;
    if (off) {  // measurements: the same maps with plain rounding
        return x;
    }
    // measurements: LLAMA_KV_SHAPE_RANGE=1 lets each block choose its minimum and step among narrowed ranges (see
    // ggml_round_shaped_ranges); the weights of that choice are the shaping matrix's diagonal
    static const bool ranges = getenv("LLAMA_KV_SHAPE_RANGE") != nullptr && atoi(getenv("LLAMA_KV_SHAPE_RANGE")) != 0;
    return (ranges ? ggml_round_shaped_ranges : ggml_round_shaped)(ctx0, llm_cont(ctx0, x), T, type == GGML_TYPE_Q4_1 ? 16 : 32);
}

