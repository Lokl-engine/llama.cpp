#include "round-shaped.cuh"

// GGML_OP_ROUND_SHAPED (see ggml_round_shaped). One thread block per vector, one thread per number: a block of 32
// numbers is exactly one warp, so its minimum, step and the places of its smallest and largest number come from warp
// shuffles. The vector's blocks are then done one after another. A warp first loads the coefficients it needs inside
// its block (row i of the matrix is read by the 32 lanes side by side), then rounds its 32 numbers in order: at step
// k lane k's rounding error goes to the lanes after it by a shuffle. When a block is done its 32 errors are in shared
// memory and every thread of a later block adds its share of them to what it will take off before its turn.
// One barrier a block.
// With `ranges` (ggml_round_shaped_ranges) the warp rounds its block 16 times, each with a narrowed range
// [mn + a R, mx - b R] (a, b each 0, 0.03, 0.06 or 0.1 of the range R), and keeps the one whose weighted squared
// errors sum lowest (weights: the matrix's diagonal, which plain shaped rounding does not read).
static __device__ __forceinline__ float round_shaped_cut(const int i) {
    return i == 0 ? 0.0f : (i == 1 ? 0.03f : (i == 2 ? 0.06f : 0.1f));
}

// Two instances: plain shaped rounding, and the range choice. Both are bounded to 1024 threads a block (a vector of
// up to 1024 numbers), so the compiler keeps each within the registers a full block may use; the range choice's
// extra state would otherwise not launch at 512 threads and more.
template <bool ranges>
static __global__ void __launch_bounds__(1024) round_shaped_f32(
        const float * __restrict__ x, const float * __restrict__ t, float * __restrict__ y,
        const int d, const int n_g, const int levels) {
    const int64_t row  = blockIdx.x;
    const int     c    = threadIdx.x;
    const int     lane = c % 32;
    const int     blk  = c / 32;
    const int     nb   = d / 32;

    __shared__ float s_e[1024];

    float w = x[row*d + c];

    // the block's smallest and largest number and where they are (the first one on a tie, as the CPU code)
    float lo_v = w;
    float hi_v = w;
    int   lo_i = lane;
    int   hi_i = lane;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float lo_o  = ggml_cuda_shfl_xor(lo_v, offset, 32);
        const int   lo_oi = ggml_cuda_shfl_xor(lo_i, offset, 32);
        const float hi_o  = ggml_cuda_shfl_xor(hi_v, offset, 32);
        const int   hi_oi = ggml_cuda_shfl_xor(hi_i, offset, 32);
        if (lo_o < lo_v || (lo_o == lo_v && lo_oi < lo_i)) {
            lo_v = lo_o;
            lo_i = lo_oi;
        }
        if (hi_o > hi_v || (hi_o == hi_v && hi_oi < hi_i)) {
            hi_v = hi_o;
            hi_i = hi_oi;
        }
    }
    const float lmax   = (float) (levels - 1);
    const int   n_cand = ranges ? 16 : 1;

    // column c of the group's matrix: tc[i*d] is the coefficient of number i's error
    const float * tc = t + (int64_t) (row % n_g)*d*d + c;

    float acc = 0.0f;

    for (int b = 0; b < nb; b++) {
        if (blk == b) {
            // the coefficients inside the block, loaded before the chain of 32 steps starts
            float cin[32];
#pragma unroll
            for (int k = 0; k < 32; k++) {
                cin[k] = tc[(int64_t) (b*32 + k)*d];
            }

            w -= acc;
            const float wt = ranges ? tc[(int64_t) c*d] : 0.0f;   // this number's weight: the diagonal
            float best = INFINITY;
            float q_best = 0.0f;
            float e_best = 0.0f;
            for (int cand = 0; cand < n_cand; cand++) {
                const float R   = hi_v - lo_v;
                const float mn  = lo_v + round_shaped_cut(cand / 4)*R;
                const float st  = ((hi_v - round_shaped_cut(cand % 4)*R) - mn) / (levels - 1);
                const float ist = st > 0.0f ? 1.0f / st : 0.0f;
                float wc   = w;
                float q_me = 0.0f;
                float e_me = 0.0f;
#pragma unroll
                for (int k = 0; k < 32; k++) {
                    float q = wc;
                    if (st > 0.0f) {
                        float lv = roundf((wc - mn)*ist);
                        lv = fminf(fmaxf(lv, 0.0f), lmax);
                        lv = lane == lo_i ? 0.0f : lv;
                        lv = lane == hi_i ? lmax : lv;
                        q  = mn + lv*st;
                    }
                    const float e = __shfl_sync(0xffffffff, wc - q, k); // the error of lane k, whose turn it is
                    if (lane == k) {
                        q_me = q;
                        e_me = e;
                    }
                    wc = lane > k ? wc - e*cin[k] : wc;
                }
                const float cost = ranges ? warp_reduce_sum(e_me*e_me*wt) : 0.0f;
                if (cand == 0 || cost < best) {   // the same answer in every lane
                    best   = cost;
                    q_best = q_me;
                    e_best = e_me;
                }
            }
            y[row*d + c] = q_best;
            s_e[c]       = e_best;
        }
        __syncthreads();
        if (blk > b) {
#pragma unroll
            for (int k = 0; k < 32; k++) {
                acc += s_e[b*32 + k]*tc[(int64_t) (b*32 + k)*d];
            }
        }
    }
}

void ggml_cuda_op_round_shaped(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst));

    const int     levels = ggml_get_op_params_i32(dst, 0);
    const int     ranges = ggml_get_op_params_i32(dst, 1);
    const int64_t d      = src0->ne[0];
    const int64_t n_g    = src0->ne[1];
    const int64_t rows   = ggml_nelements(src0) / d;

    GGML_ASSERT(d % 32 == 0 && d <= 1024);
    GGML_ASSERT(src1->ne[0] == d && src1->ne[1] == d && src1->ne[2] == n_g);

    if (rows == 0) {
        return;
    }

    const dim3 block_nums(rows, 1, 1);
    const dim3 block_dims(d, 1, 1);
    if (ranges) {
        round_shaped_f32<true><<<block_nums, block_dims, 0, ctx.stream()>>>(
            (const float *) src0->data, (const float *) src1->data, (float *) dst->data, d, n_g, levels);
    } else {
        round_shaped_f32<false><<<block_nums, block_dims, 0, ctx.stream()>>>(
            (const float *) src0->data, (const float *) src1->data, (float *) dst->data, d, n_g, levels);
    }
    CUDA_CHECK(cudaGetLastError());
}
