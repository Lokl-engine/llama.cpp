#include "round-shaped.cuh"

// GGML_OP_ROUND_SHAPED (see ggml_round_shaped). One thread block per vector, one thread per number: a block of 32
// numbers is exactly one warp, so its minimum, step and the places of its smallest and largest number come from warp
// shuffles. Then the vector's d numbers are rounded one after another: thread i rounds its number and publishes the
// error, every thread after it takes its share of that error (row i of the group's matrix) before its own turn.
// The published error alternates between two slots: the slot of step i is written again only at step i + 2, by a
// thread that has passed the barrier of step i + 1, which every reader of step i reaches only after reading.
static __global__ void round_shaped_f32(
        const float * __restrict__ x, const float * __restrict__ t, float * __restrict__ y,
        const int d, const int n_g, const int levels) {
    const int64_t row = blockIdx.x;
    const int     c   = threadIdx.x;
    const int     k   = c % 32;

    __shared__ float s_e[2];

    float w = x[row*d + c];

    // the block's smallest and largest number and where they are (the first one on a tie, as the CPU code)
    float lo_v = w;
    float hi_v = w;
    int   lo_i = k;
    int   hi_i = k;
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
    const float mn = lo_v;
    const float st = (hi_v - lo_v) / (levels - 1);

    const float * tg = t + (int64_t) (row % n_g)*d*d;

    for (int i = 0; i < d; i++) {
        if (c == i) {
            float q = w;
            if (st > 0.0f) {
                float lv = roundf((w - mn) / st);
                lv = lv < 0.0f ? 0.0f : (lv > (float) (levels - 1) ? (float) (levels - 1) : lv);
                if (k == lo_i) {
                    lv = 0.0f;
                }
                if (k == hi_i) {
                    lv = (float) (levels - 1);
                }
                q = mn + lv*st;
            }
            y[row*d + c] = q;
            s_e[i & 1] = w - q;
        }
        __syncthreads();
        if (c > i) {
            w -= s_e[i & 1]*tg[(int64_t) i*d + c];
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
