#include "common.h"
#include "dequantize.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool FC_flash_attn_ext_tensor_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 0)]];
constant bool FC_flash_attn_ext_tensor_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 1)]];
constant bool FC_flash_attn_ext_tensor_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 2)]];
constant bool FC_flash_attn_ext_tensor_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 3)]];

// ref: https://arxiv.org/pdf/2307.08691.pdf
template<
    typename T,                                 // Q, K, V and P types
    typename T4,
    short DK,                                   // K head size
    short DV,                                   // V head size
    short Q   = OP_FLASH_ATTN_EXT_TENSOR_NQPSG, // queries per threadgroup
    short C   = OP_FLASH_ATTN_EXT_TENSOR_NCPSG, // cache items per threadgroup
    short NSG = OP_FLASH_ATTN_EXT_TENSOR_NSG>   // number of simd groups
kernel void kernel_flash_attn_ext_tensor(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * blk,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short NQ = Q/NSG;
    constexpr short NC = C/NW; // columns per thread

    static_assert(DK % 4 == 0,  "DK must be divisible by 4");
    static_assert(Q % NSG == 0, "Q must be divisible by NSG");
    static_assert(C % NW == 0,  "C must be divisible by NW");

    const int iq3 = tgpig[2];
    const int iq2 = tgpig[1];
    const int iq1 = tgpig[0]*Q;

    const short tiitg = sgitg*NW + tiisg;

    threadgroup T     * sq = (threadgroup T     *) shmem;       // [Q, DK] queries
    threadgroup float * ss = (threadgroup float *) (sq + Q*DK); // [Q, C]  scores
    threadgroup T     * sp = (threadgroup T     *) (ss + Q*C);  // [Q, C]  probabilities
    threadgroup float * sr = (threadgroup float *) (sp + Q*C);  // [Q]     per-row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + Q);    // [1]     last iteration (ic0 + 1) that rescaled O

    q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

    {
        const int ikv2 = iq2/(args.ne02/args.ne_12_2);
        const int ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // with softcap the scale is small (scale/softcap), so it is applied to the scores to keep the precision of Q
    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;

    // load the queries, with the scale folded in
    for (int i = tiitg; i < Q*DK/4; i += NT) {
        const int j = i/(DK/4);

        float4 q4 = 0.0f;
        if (iq1 + j < args.ne01) {
            q4 = ((device const float4 *) (q + j*args.nb01))[i%(DK/4)];
        }

        ((threadgroup T4 *) sq)[i] = (T4) (q4*qscale);
    }

    device const half * pm[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        pm[jj] = (device const half *) (mask + (iq1 + j)*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }

    {
        const int nblk1 = (args.ne01 + Q - 1)/Q;
        const int nblk0 = (args.ne11 + C - 1)/C;

        blk += (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + iq1/Q)*nblk0;
    }

    float M[NQ];
    float S[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX/2;
        S[jj] = 0.0f;
    }

    float slope = 1.0f;

    // ALiBi
    if (FC_flash_attn_ext_tensor_has_bias) {
        const short h = iq2;

        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

        slope = pow(base, exph);
    }

    const int sk = args.ns10;
    const int sv = args.ns20;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor((device T *) v, dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

    // the O matrix from the paper
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    if (tiitg == 0) {
        sf[0] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the host guarantees ne11 % C == 0
    for (int ic0 = 0, ic = 0; ic < args.ne11; ++ic0, ic += C) {
        char blk_cur = 1;

        if (FC_flash_attn_ext_tensor_has_mask) {
            blk_cur = blk[ic0];

            if (blk_cur == 0) {
                continue;
            }
        }

        // Q*K^T
        {
            auto tk = tensor((device T *) (k + (uint64_t) ic*args.nb11), dextents<int32_t, 2>(DK, C), array<int, 2>({1, sk}));

            mm_qk.run(tq, tk, ts);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj*NSG + sgitg;

            float s[NC];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[j*C + ii*NW + tiisg];
            }

            if (FC_flash_attn_ext_tensor_has_scap) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] = args.logit_softcap*precise::tanh(s[ii]*args.scale);
                }
            }

            if (FC_flash_attn_ext_tensor_has_mask && blk_cur != 2 && iq1 + j < args.ne31) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] += slope*(float) pm[jj][ic + ii*NW + tiisg];
                }
            }

            float m = M[jj];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                m = max(m, s[ii]);
            }

            m = simd_max(m);

            // lazy rescaling: move the running max only when it grows by more than 8 (e^8 fits in half)
            float ms = 1.0f;

            if (m > M[jj] + 8.0f) {
                ms    = exp(M[jj] - m);
                M[jj] = m;

                if (tiisg == 0) {
                    sf[0] = ic0 + 1;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                // the sum uses the same rounded values as P*V
                const T p = (T) exp(s[ii] - M[jj]);

                sp[j*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            S[jj] = S[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[j] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        {
            auto tv = tensor((device T *) (v + (uint64_t) ic*args.nb21), dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

            mm_pv.run(tp, tv, co);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        // the sink only adds to the denominator - its rescale of O is folded into the final scale
        float ms = 1.0f;

        if (FC_flash_attn_ext_tensor_has_sinks) {
            const float s = ((device const float *) sinks)[iq2];
            const float m = max(M[jj], s);

            ms = exp(M[jj] - m);

            S[jj] = S[jj]*ms + exp(s - m);
        }

        if (tiisg == 0) {
            sr[j] = S[jj] == 0.0f ? 0.0f : ms/S[jj];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    }

    // store to global memory - rows past ne01 are clipped by the tensor extents
    device float * pdst = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + iq2 + (uint64_t) iq1*args.ne1)*DV;

    auto td = tensor(pdst, dextents<int32_t, 2>(DV, args.ne01 - iq1), array<int, 2>({1, args.ne1*DV}));

    co.store(td);
}

typedef decltype(kernel_flash_attn_ext_tensor<half, half4, 64, 64>) flash_attn_ext_tensor_t;

template [[host_name("kernel_flash_attn_ext_tensor_f16_dk64_dv64"  )]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk128_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk192_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk256_dv256")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk512_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk576_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk128_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk192_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk256_dv256")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk512_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk576_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;


// the same attention over a quantized K/V cache, read directly: no F16 copy of the cache is made before the op
//
// each block of C cache rows is dequantized into threadgroup memory right before it is used, in slices of
// OP_FLASH_ATTN_EXT_TENSOR_Q_SLICE bytes (the whole block of K or V does not fit next to the queries):
//   Q*K^T: K in slices of DKC head elements, the scores accumulate over the slices in a cooperative tensor
//   P*V:   V in slices of CV rows (and of DV/2 head elements for DV = 512: O is then held in two parts)
// the scores of the block share the slice buffer. the dequantized values are the ones of the F16 copy
// (kernel_flash_attn_ext_kv_f16: float, rounded to half), the online softmax is the one above
template<
    typename block_t,
    short    QK,                                // elements per block
    void   (*deq_t4x4)(device const block_t *, short, thread float4x4 &),
    short DK,                                   // K head size
    short DV,                                   // V head size
    short Q   = OP_FLASH_ATTN_EXT_TENSOR_NQPSG, // queries per threadgroup
    short C   = OP_FLASH_ATTN_EXT_TENSOR_NCPSG, // cache items per threadgroup
    short NSG = OP_FLASH_ATTN_EXT_TENSOR_NSG>   // number of simd groups
kernel void kernel_flash_attn_ext_tensor_q(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * blk,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    typedef half  T;
    typedef half4 T4;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short NQ = Q/NSG;
    constexpr short NC = C/NW; // columns per thread

    constexpr short SB  = OP_FLASH_ATTN_EXT_TENSOR_Q_SLICE; // bytes of the slice buffer
    constexpr short DKC = SB/(2*C);                          // K head elements per slice
    constexpr short CV  = MAX(16, SB/(2*DV));                // V rows per slice (the matmul needs a multiple of 16)
    constexpr short DVC = SB/(2*CV);                         // V head elements per slice
    constexpr short NDV = DV/DVC;                            // V slices per block of rows and O parts (1 or 2)

    constexpr short NL  = QK/16; // dequantized pieces of 16 values per block

    static_assert(DK % 4 == 0,      "DK must be divisible by 4");
    static_assert(Q % NSG == 0,     "Q must be divisible by NSG");
    static_assert(C % NW == 0,      "C must be divisible by NW");
    static_assert(DK % DKC == 0,    "DK must be divisible by the K slice");
    static_assert(DKC % QK == 0,    "the K slice must hold whole blocks");
    static_assert(DV % QK == 0,     "DV must hold whole blocks");
    static_assert(C % CV == 0,      "C must be divisible by the V slice");
    static_assert(CV % 16 == 0,     "the V slice must hold a multiple of 16 rows");
    static_assert(DKC % 16 == 0,    "the K slice must hold a multiple of 16 head elements");
    static_assert(NDV == 1 || NDV == 2, "O is held in one or two parts");
    static_assert(DVC % QK == 0,    "the V slice must hold whole blocks");
    static_assert(Q*C*4 <= SB,      "the scores must fit in the slice buffer");

    const int iq3 = tgpig[2];
    const int iq2 = tgpig[1];
    const int iq1 = tgpig[0]*Q;

    const short tiitg = sgitg*NW + tiisg;

    threadgroup T     * sq = (threadgroup T     *) shmem;       // [Q, DK] queries
    threadgroup T     * sp = (threadgroup T     *) (sq + Q*DK); // [Q, C]  probabilities
    threadgroup float * sr = (threadgroup float *) (sp + Q*C);  // [Q]     per-row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + Q);    // [1]     last iteration (ic0 + 1) that rescaled O
    threadgroup char  * sb = (threadgroup char  *) (sf + 4);    // [SB]    K slice, scores or V slice

    threadgroup T     * sbh = (threadgroup T     *) sb;
    threadgroup float * ss  = (threadgroup float *) sb;         // [Q, C]  scores

    q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

    {
        const int ikv2 = iq2/(args.ne02/args.ne_12_2);
        const int ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // with softcap the scale is small (scale/softcap), so it is applied to the scores to keep the precision of Q
    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;

    // load the queries, with the scale folded in
    for (int i = tiitg; i < Q*DK/4; i += NT) {
        const int j = i/(DK/4);

        float4 q4 = 0.0f;
        if (iq1 + j < args.ne01) {
            q4 = ((device const float4 *) (q + j*args.nb01))[i%(DK/4)];
        }

        ((threadgroup T4 *) sq)[i] = (T4) (q4*qscale);
    }

    device const half * pm[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        pm[jj] = (device const half *) (mask + (iq1 + j)*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }

    {
        const int nblk1 = (args.ne01 + Q - 1)/Q;
        const int nblk0 = (args.ne11 + C - 1)/C;

        blk += (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + iq1/Q)*nblk0;
    }

    float M[NQ];
    float S[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX/2;
        S[jj] = 0.0f;
    }

    float slope = 1.0f;

    // ALiBi
    if (FC_flash_attn_ext_tensor_has_bias) {
        const short h = iq2;

        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

        slope = pow(base, exph);
    }

    // [DKC, Q] slice of the queries, [DKC, C] slice of K (transposed), [C, Q] scores
    auto tq0 = tensor(sq,  dextents<int32_t, 2>(DKC, Q), array<int, 2>({1, DK}));
    auto tk0 = tensor(sbh, dextents<int32_t, 2>(DKC, C), array<int, 2>({1, DKC}));
    auto ts  = tensor(ss,  dextents<int32_t, 2>(C,   Q));

    // [CV, Q] slice of the probabilities, [DVC, CV] slice of V
    auto tp0 = tensor(sp,  dextents<int32_t, 2>(CV,  Q),  array<int, 2>({1, C}));
    auto tv0 = tensor(sbh, dextents<int32_t, 2>(DVC, CV), array<int, 2>({1, DVC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DKC, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DVC, CV, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    // the scores of a block of rows
    auto cs = mm_qk.template get_destination_cooperative_tensor<decltype(tq0), decltype(tk0), float>();

    // the O matrix from the paper, head elements [0, DVC) in co0 and [DVC, 2*DVC) in co1 (NDV == 2 only)
    auto co0 = mm_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv0), float>();
    auto co1 = mm_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv0), float>();

    FOR_UNROLL (short i = 0; i < co0.get_capacity(); ++i) {
        if (co0.is_valid_element(i)) {
            co0[i] = 0.0f;
        }
    }

    if (NDV == 2) {
        FOR_UNROLL (short i = 0; i < co1.get_capacity(); ++i) {
            if (co1.is_valid_element(i)) {
                co1[i] = 0.0f;
            }
        }
    }

    if (tiitg == 0) {
        sf[0] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the host guarantees ne11 % C == 0
    for (int ic0 = 0, ic = 0; ic < args.ne11; ++ic0, ic += C) {
        char blk_cur = 1;

        if (FC_flash_attn_ext_tensor_has_mask) {
            blk_cur = blk[ic0];

            if (blk_cur == 0) {
                continue;
            }
        }

        // Q*K^T, accumulated over the slices of K
        FOR_UNROLL (short i = 0; i < cs.get_capacity(); ++i) {
            if (cs.is_valid_element(i)) {
                cs[i] = 0.0f;
            }
        }

        device const char * pk = k + (uint64_t) ic*args.nb11;

        for (short d0 = 0; d0 < DK; d0 += DKC) {
            // the previous users of the slice buffer are done
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // [C, DKC]: one piece of 16 values per thread and step
            for (short i = tiitg; i < C*(DKC/16); i += NT) {
                const short r  = i/(DKC/16);
                const short e0 = (i%(DKC/16))*16; // element in the slice

                device const block_t * pb = (device const block_t *) (pk + r*args.nb11) + (d0 + e0)/QK;

                float4x4 reg;
                deq_t4x4(pb, (e0%QK)/16, reg);

                threadgroup T4 * dst = (threadgroup T4 *) (sbh + r*DKC + e0);
                dst[0] = (T4) reg[0];
                dst[1] = (T4) reg[1];
                dst[2] = (T4) reg[2];
                dst[3] = (T4) reg[3];
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tq = tensor(sq + d0, dextents<int32_t, 2>(DKC, Q), array<int, 2>({1, DK}));

            mm_qk.run(tq, tk0, cs);
        }

        // the scores go where the last slice of K was
        threadgroup_barrier(mem_flags::mem_threadgroup);

        cs.store(ts);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj*NSG + sgitg;

            float s[NC];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[j*C + ii*NW + tiisg];
            }

            if (FC_flash_attn_ext_tensor_has_scap) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] = args.logit_softcap*precise::tanh(s[ii]*args.scale);
                }
            }

            if (FC_flash_attn_ext_tensor_has_mask && blk_cur != 2 && iq1 + j < args.ne31) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] += slope*(float) pm[jj][ic + ii*NW + tiisg];
                }
            }

            float m = M[jj];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                m = max(m, s[ii]);
            }

            m = simd_max(m);

            // lazy rescaling: move the running max only when it grows by more than 8 (e^8 fits in half)
            float ms = 1.0f;

            if (m > M[jj] + 8.0f) {
                ms    = exp(M[jj] - m);
                M[jj] = m;

                if (tiisg == 0) {
                    sf[0] = ic0 + 1;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                // the sum uses the same rounded values as P*V
                const T p = (T) exp(s[ii] - M[jj]);

                sp[j*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            S[jj] = S[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[j] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < co0.get_capacity(); ++i) {
                if (co0.is_valid_element(i)) {
                    co0[i] *= sr[co0.get_multidimensional_index(i)[1]];
                }
            }

            if (NDV == 2) {
                FOR_UNROLL (short i = 0; i < co1.get_capacity(); ++i) {
                    if (co1.is_valid_element(i)) {
                        co1[i] *= sr[co1.get_multidimensional_index(i)[1]];
                    }
                }
            }
        }

        device const char * pv = v + (uint64_t) ic*args.nb21;

        for (short c0 = 0; c0 < C; c0 += CV) {
            auto tp = tensor(sp + c0, dextents<int32_t, 2>(CV, Q), array<int, 2>({1, C}));

            FOR_UNROLL (short n = 0; n < NDV; ++n) {
                // the scores (first slice) or the previous slice of V are no longer read
                if (c0 > 0 || n > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // [CV, DVC]: one piece of 16 values per thread and step
                for (short i = tiitg; i < CV*(DVC/16); i += NT) {
                    const short r  = i/(DVC/16);
                    const short e0 = n*DVC + (i%(DVC/16))*16; // head element

                    device const block_t * pb = (device const block_t *) (pv + (c0 + r)*args.nb21) + e0/QK;

                    float4x4 reg;
                    deq_t4x4(pb, (e0%QK)/16, reg);

                    threadgroup T4 * dst = (threadgroup T4 *) (sbh + r*DVC + (e0 - n*DVC));
                    dst[0] = (T4) reg[0];
                    dst[1] = (T4) reg[1];
                    dst[2] = (T4) reg[2];
                    dst[3] = (T4) reg[3];
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (n == 0) {
                    mm_pv.run(tp, tv0, co0);
                } else {
                    mm_pv.run(tp, tv0, co1);
                }
            }
        }
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        // the sink only adds to the denominator - its rescale of O is folded into the final scale
        float ms = 1.0f;

        if (FC_flash_attn_ext_tensor_has_sinks) {
            const float s = ((device const float *) sinks)[iq2];
            const float m = max(M[jj], s);

            ms = exp(M[jj] - m);

            S[jj] = S[jj]*ms + exp(s - m);
        }

        if (tiisg == 0) {
            sr[j] = S[jj] == 0.0f ? 0.0f : ms/S[jj];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < co0.get_capacity(); ++i) {
        if (co0.is_valid_element(i)) {
            co0[i] *= sr[co0.get_multidimensional_index(i)[1]];
        }
    }

    // store to global memory - rows past ne01 are clipped by the tensor extents
    device float * pdst = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + iq2 + (uint64_t) iq1*args.ne1)*DV;

    {
        auto td = tensor(pdst, dextents<int32_t, 2>(DVC, args.ne01 - iq1), array<int, 2>({1, args.ne1*DV}));

        co0.store(td);
    }

    if (NDV == 2) {
        FOR_UNROLL (short i = 0; i < co1.get_capacity(); ++i) {
            if (co1.is_valid_element(i)) {
                co1[i] *= sr[co1.get_multidimensional_index(i)[1]];
            }
        }

        auto td = tensor(pdst + DVC, dextents<int32_t, 2>(DVC, args.ne01 - iq1), array<int, 2>({1, args.ne1*DV}));

        co1.store(td);
    }
}

// instantiated types and head sizes !! sync with ggml_metal_op_flash_attn_ext_use_tensor_q !!
typedef decltype(kernel_flash_attn_ext_tensor_q<block_q4_1, 32, dequantize_q4_1, 128, 128>) flash_attn_ext_tensor_q_t;

template [[host_name("kernel_flash_attn_ext_tensor_q4_1_dk128_dv128")]] kernel flash_attn_ext_tensor_q_t kernel_flash_attn_ext_tensor_q<block_q4_1, 32, dequantize_q4_1, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_q4_1_dk256_dv256")]] kernel flash_attn_ext_tensor_q_t kernel_flash_attn_ext_tensor_q<block_q4_1, 32, dequantize_q4_1, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_q4_1_dk512_dv512")]] kernel flash_attn_ext_tensor_q_t kernel_flash_attn_ext_tensor_q<block_q4_1, 32, dequantize_q4_1, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

template [[host_name("kernel_flash_attn_ext_tensor_q8_0_dk128_dv128")]] kernel flash_attn_ext_tensor_q_t kernel_flash_attn_ext_tensor_q<block_q8_0, 32, dequantize_q8_0, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_q8_0_dk256_dv256")]] kernel flash_attn_ext_tensor_q_t kernel_flash_attn_ext_tensor_q<block_q8_0, 32, dequantize_q8_0, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_q8_0_dk512_dv512")]] kernel flash_attn_ext_tensor_q_t kernel_flash_attn_ext_tensor_q<block_q8_0, 32, dequantize_q8_0, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

#endif // GGML_METAL_HAS_TENSOR
