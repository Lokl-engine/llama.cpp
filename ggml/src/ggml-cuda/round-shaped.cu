#include "round-shaped.cuh"

// GGML_OP_ROUND_SHAPED (see ggml_round_shaped). One thread block per vector, one thread per number: a block of 32
// numbers is exactly one warp, so its minimum, step and the places of its smallest and largest number come from warp
// shuffles. The vector's blocks are then done one after another. A warp first loads the coefficients it needs inside
// its block (row i of the matrix is read by the 32 lanes side by side), then rounds its 32 numbers in order: at step
// k lane k's rounding error goes to the lanes after it by a shuffle. When a block is done its 32 errors are in shared
// memory and every thread of a later block adds its share of them to what it will take off before its turn.
// One barrier a block.
static __global__ void round_shaped_f32(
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
    const float mn   = lo_v;
    const float st   = (hi_v - lo_v) / (levels - 1);
    const float ist  = st > 0.0f ? 1.0f / st : 0.0f;
    const float lmax = (float) (levels - 1);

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
#pragma unroll
            for (int k = 0; k < 32; k++) {
                float q = w;
                if (st > 0.0f) {
                    float lv = roundf((w - mn)*ist);
                    lv = fminf(fmaxf(lv, 0.0f), lmax);
                    lv = lane == lo_i ? 0.0f : lv;
                    lv = lane == hi_i ? lmax : lv;
                    q  = mn + lv*st;
                }
                const float e = __shfl_sync(0xffffffff, w - q, k); // the error of lane k, whose turn it is
                if (lane == k) {
                    y[row*d + c] = q;
                    s_e[c]       = e;
                }
                w = lane > k ? w - e*cin[k] : w;
            }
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
    round_shaped_f32<<<block_nums, block_dims, 0, ctx.stream()>>>(
        (const float *) src0->data, (const float *) src1->data, (float *) dst->data, d, n_g, levels);
    CUDA_CHECK(cudaGetLastError());
}
