namespace kernels{

    template<typename T, tensor::ACTIVATION ACT, bool ROPE>
    void Buffer::fused_bias_transform_store(cptensor dst, const uint64_t offset_row, const uint64_t offset_column, const uint64_t buffer_usage){
        /*        
        desc: fused-kernel for the data, to:
            1. optiontally, add a bias B
            2. optiontally, transform the vectors via an activation or RoPE
            3. store the result at dst Y
                - \exists 2 offsets to Y & B: {offset_row, offset_column}

        context: it is used to conclude GEMM.

            let, n = GEMM_NROWS_BLOCK

            Y[i:i+n][:] = X[i:i+n][:] \cdot A[i:i+n][:] + B[i:i+n][:]

        detail:

            each thread: 
                - was allocated a sub-matrix X[r:r+n][:]
                - will stream A[:][:], in tiles of A[c:c+n][:]

            pseudocode:
                for r in range(r, r+n, GEMM_RM):
                    //what was done
                    data[:GEMM_RM][:n]= X[r:r+GEMM_RM][:] \cdot  A[c:c+n][:]

                    //what we do here
                    data[:GEMM_RM][:n] += B[r:r+GEMM_RM][c:c+n]

                    apply a non-linear transformation on data[:GEMM_RM][:n]

                    B[r:r+GEMM_RM][c:c+n]= data[:GEMM_RM][:n]
        */

        // error checks: either we apply an activation, or RoPE
        static_assert(ACT == tensor::ACTIVATION::NONE || !ROPE);

        // init
        const uint64_t
            N= static_cast<uint64_t>(dst->shape[0]),          // inner dimension of Y & B
            n= min<uint64_t>(buffer_usage, GEMM_NROWS_BLOCK); // data exists till data[i][:n] \forall i \in [0, GEMM_RM)

        /*
        the following is an essential runtime error-check on N.
        
        instead of [the multiple calls] made here, it is performed once [at the beginning] in the kernel kernels::gemm.

        constexpr bool flag= is_same_v<DTYPE_DST, float>;
        constexpr uint64_t modulo= flag ? 64 : 32;
        DEBUG_ERROR_CHECK(
            (N % 16 * sizeof(DTYPE_DST)) % modulo == 0,
            format(
                "kernels:: the tensors (bias & output) use {}-intrinsics to load-&-store data, "
                "which mandate that the (input) memory-address(es) be aligned with {} "
                "=> For GEMM: {} | stride (b/w consecutive rows of the matrix). "
                "The user's choice of N violates the constraint on the stride.",
                flag ? "AVX512" : "AVX256",
                modulo,
                modulo,
                flag ? "float" : "float16_t"
            )
        );
        */

        /*
        we operate on,
            B[r:r+GEMM_RM][c:c+n]
            Y[r:r+GEMM_RM][c:c+n]

        where,
            r= offset_row
            c= offset_column
        */
        const uint64_t offset = offset_row * N + offset_column;
        T       * __restrict Y= static_cast<T *>(dst->address) + offset;

        const bool broadcast= dst->src[2] != nullptr && dst->src[2]->shape[1] == 1 && dst->src[1]->shape[1] > 1;
        T const * __restrict B= dst->src[2] == nullptr ?
            nullptr : static_cast<T const *>(dst->src[2]->address) +
                (broadcast ? offset_column : offset);
        const uint64_t stride_B= broadcast ? 0 : N;

        for(int r= 0; r < GEMM_RM; ++r)
            for(int c= 0; c < n; c+=16){
                // load vector
                __m512 v= _mm512_load_ps( &data[r][c] );

                // conditionally add bias
                if (B != nullptr)
                    v= _mm512_add_ps(v, load_16xf32<T>(B + r * stride_B + c));

                // apply activation
                const __m512 result= apply<__m512, ACT>(v);

                // consitionally store
                if constexpr (ROPE)
                    _mm512_store_ps(&data[r][c]  , result);
                else
                    store_16xf32<T>(Y + r * N + c, result);
            }

        /*
        the following is an essential runtime error-check on N.
        instead of [the multiple calls] made here, it is performed once [at the beginning] in the kernel kernels::gemm.
        DEBUG_ERROR_CHECK(!ROPE || N % 64 == 0, "kernels:: support for RoPE is limited to Qwen2.5 0.5B where DIM_HEAD == 64. The user's choice of N violates this constraint.");
        */
        if constexpr (ROPE)
            for(int r= 0; r < GEMM_RM; ++r){
                
                // g_constants->n_context == # of tokens in the context-window
                const uint64_t position= g_constants->n_context + offset_row + r;
                Nxf32<4> x;

                constexpr uint32_t DIM_HEAD= 64;
                // for qwen2.5 0.5B, each output-vector has dimension DIM_HEAD == 64
                for(int h= 0; h < n; h+=DIM_HEAD){

                    // read the vector
                    #pragma GCC unroll 4
                    for(int i= 0; i < 4; ++i)
                        x[i]= _mm512_load_ps(&data[r][h + i * DIM_HEAD / 4]);

                    // perform RoPE
                    Nxf32<4> y= rope_64xf32_neox(x, position);

                    // store
                    #pragma GCC unroll 4
                    for(int i= 0; i < 4; ++i)
                        _mm512_store_ps(Y + r * N + h + i * DIM_HEAD / 4 , y[i]);
                }
            }
    }

    template<typename T>
    void embed_token(cptensor dst){ // verified
        /*
        desc: copy embeddings from the matrix-of-[learnt-]embeddings into the arena

        tradeoff:
            1. simpler interface, but \exists transient, duplicate embeddings in the arena,
                occupying <= context-length * dimension-of-embedding (which is 28 MiB for Qwen2.5 0.5B)
            
                v/s
            
            2. no-duplicate embeddings in the arena, but \exists a variable no. of viewing-tensors [into the matrix], i.e., 
                a layer of indirection [during runtime] within each kernel

            choice: i chose (1) over (2)
        */

        static_assert(is_same_v<T, float> || is_same_v<T, float16_t>, "unsupported template-type parameter");

        T              * __restrict _dst     = static_cast<T        *>(dst->address);
        uint32_t const * __restrict token_ids= static_cast<uint32_t *>(dst->src[0]->address);
        T const        * __restrict src      = static_cast<T const  *>(dst->src[1]->address);

        const uint64_t dim_embed= static_cast<uint64_t>(dst->shape[0]);
        const uint64_t n_tokens = static_cast<uint64_t>(dst->shape[1]);

        for(uint64_t i= 0; i < n_tokens; ++i)
            memcpy(
                _dst + dim_embed * i,
                src  + dim_embed * static_cast<uint64_t>(token_ids[i]),
                dim_embed * sizeof(T)
            );
    }

    template<typename T>
    void rms_norm(cptensor dst){
        /*
        desc :  normalizes the first-dimension (i.e., 0th) of a tensor with its root-mean-squared + sqrt(\epsilon)

        assumption: 16 | n_cols
        effect of violation: e.g.,
            let,
                n_cols= 10
                n_rows= 2

                => \exists 20 contiguous-elements in 80 contiguous-bytes + (128 - 80) padding-bytes 

                an iteration reads 16 elements, thus elements [0, 15] are read. consequently, the computed sum [in 'acc'] is incorrect. 

        refer: https://docs.pytorch.org/docs/2.14/generated/torch.nn.RMSNorm.html
        */

        static_assert(is_same_v<T, float> || is_same_v<T, float16_t>, "unsupported template-type parameter");

        T       * Y= static_cast<T       *>(dst->address);
        T const * X= static_cast<T const *>(dst->src[0]->address);

        const uint32_t n_cols= dst->shape[0];
        const uint32_t n_rows= dst->shape[1];

        // 1. distribute rows amongst the threads
        row_block block_rows;
        while( ( block_rows= atomic::counter.get_range(THRESHOLD_ROWS, n_rows) ).has_value() ){
            
            auto [row_start, row_end]= *block_rows;

            for(uint32_t j= row_start; j < row_end; ++j){

                // 2. rms
                

                // a. ascertain addresses
                T       * __restrict y= Y + j * n_cols;
                T const * __restrict x= X + j * n_cols;


                // b. sum of squares
                __m512 acc= _mm512_setzero_ps();
                for(uint32_t i= 0; i < n_cols; i+=16){
                    
                    // load
                    const __m512 vx= load_16xf32<T>(x+i);
                    
                    // accumulate
                    acc= _mm512_fmadd_ps(vx, vx, acc);
                }

                // c. mean, then sqrt
                const float mean= _mm512_reduce_add_ps(acc) / n_cols;
                const float rms = sqrt(mean + g_constants->layer_norm_rms_epsilon);

                // 3. normalize
                const __m512 vden= _mm512_set1_ps(rms);
                for(uint32_t i= 0; i < n_cols; i+=16)
                    // load, normalize, then store
                    store_16xf32<T>(
                        y+i,
                        _mm512_div_ps(load_16xf32<T>(x+i), vden)
                    );
            }
        }
    }

    template<tensor::OP OP, typename T1, typename T2>
    void binary_op(cptensor dst){
        /*
        desc : A= B <OP> C where A, B, C \in R^{M*N} & M, N \in Z^{++}
        
        by design, dtype(A) == dtype(C)
        */

        static_assert(   OP == tensor::OP::ADD || OP == tensor::OP::MUL);
        static_assert(is_same_v<T1, float16_t> || is_same_v<T1, float>);
        static_assert(is_same_v<T2, float16_t> || is_same_v<T2, float>);

        // common to all threads
        T2       * __restrict a= static_cast<T2       *>(dst->address);
        T1 const * __restrict b= static_cast<T1 const *>(dst->src[0]->address);
        T2 const * __restrict c= static_cast<T2 const *>(dst->src[1]->address);

        // src[1] \in LLM & src[0] is an intermediate-tensor
        const bool broadcast = dst->src[1]->shape[1] == 1 && dst->src[0]->shape[1] > 1;
        const uint32_t n_cols= dst->shape[0];

        /*
        specific to each thread

        distribute workload
        1. know whether the threadpool is available 
        */
        const bool flag = proxy::parallellize<OP>(dst);
        /*
        2. compute the size of each sub-array
            - common::pad(x, 16) ensures that 16 | x
        */
        const uint32_t n    = dst->get_ne();
        /*
        data may be f16, i.e., 2 bytes.
        rounding upto 32, ensure that the threads do not engage in false-sharing of cache-lines [== 64 bytes] 
        */
        const uint32_t tile = !flag ? n : common::pad( (n + N_THREADS - 1) / N_THREADS, 32);
        const uint32_t start= tile * threadID.get(); 
        const uint32_t end  = min(n, start + tile);

        for(uint32_t i= start; i < end; i+=16){
            
            const uint32_t j = broadcast ? i % n_cols : i;

            const __m512
                vb= load_16xf32<T1>(b + i),
                vc= load_16xf32<T2>(c + j);

            if constexpr (OP == tensor::OP::ADD)
                store_16xf32<T2>(a + i, _mm512_add_ps(vb, vc));
            else
                store_16xf32<T2>(a + i, _mm512_mul_ps(vb, vc));
        }

    }

    template<typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, tensor::ACTIVATION ACT, bool ROPE>
    void gemv(cptensor dst){
        /*
        desc:
            1. GEMV, i.e.,
            
                y = A \cdot x + b

                where,
                    y \in dst         \in R^M     => dst->shape         = {M, 1, 1, 1}
                    x \in dst->src[0] \in R^N     => dst->src[0]->shape = {N, 1, 1, 1}
                    A \in dst->src[1] \in R^{M*N} => dst->src[1]->shape = {N, M, 1, 1}
                    b \in dst->src[2] \in R^M     => dst->src[2]->shape = {M, 1, 1, 1}

            2. Either, apply the activation ACT on y, or apply RoPE
        */

        // error-check
        static_assert(GEMV_NROWS_ILP == 8, "kernels:: this kernel was designed for GEMV_NROWS_ILP == 8");
        static_assert(GEMV_NROWS_TILE % GEMV_NROWS_ILP == 0);
        static_assert(GEMV_NROWS_TILE == 64, "kernels:: this kernel was designed to apply RoPE with the function 'rope_64xf32_neox', which expects GEMV_NROWS_TILE == DIM_HEAD == 64");
        static_assert(GEMV_NROWS % GEMV_NROWS_TILE == 0, "kernels:: this kernel was designed for GEMV_NROWS_TILE | GEMV_NROWS");

        // type-check
        static_assert(is_same_v<DTYPE_X  , float>   || is_same_v<DTYPE_X  , float16_t>, "unsupported template-type parameter passed as SRC");
        static_assert(is_same_v<DTYPE_A  , float>   || is_same_v<DTYPE_A  , float16_t>, "unsupported template-type parameter passed as SRC");
        static_assert(is_same_v<DTYPE_DST, DTYPE_X> || is_same_v<DTYPE_DST, DTYPE_A>,   "unsupported template-type parameter passed as DTYPE_DST");

        // error check: after the affine-transform, either we apply an activation, or RoPE
        static_assert(ACT == tensor::ACTIVATION::NONE || !ROPE);

        // lacks support
        DEBUG_ERROR_CHECK(dst->src[2] == nullptr || dst->src[2]->shape[1] == 1 || dst->src[2]->shape[1] == dst->shape[1], "kernels::gemm:: support is limited for biad add. either B.shape[1] == Y.shape[1] or B.shape[1] == 1.");

        // 
        DTYPE_DST       * __restrict y= static_cast<DTYPE_DST      *>(dst->address);
        DTYPE_X   const * __restrict x= static_cast<DTYPE_X  const *>(dst->src[0]->address);
        DTYPE_A   const * __restrict A= static_cast<DTYPE_A  const *>(dst->src[1]->address);
        DTYPE_DST const * __restrict b= dst->src[2] == nullptr ? nullptr : static_cast<DTYPE_DST const *>(dst->src[2]->address);

        const uint32_t
            M= dst->src[1]->shape[1], // == dim(y) == n_rows(A)
            N= dst->src[1]->shape[0]; // == dim(x)

        DEBUG_ERROR_CHECK(         N % 16 == 0, format("kernels:: 'micro_gemv' uses AVX512 on float32_t, hence requires that 16 | dim_x. input: dim_x = {}", N));
        DEBUG_ERROR_CHECK(!ROPE || N % 64 == 0,        "kernels:: support for RoPE is limited to Qwen2.5 0.5B where DIM_HEAD == 64.");

        // 1. distribute GEMV_NROWS rows of A amongst the threads
        row_block block_rows;
        while( ( block_rows= atomic::counter.get_range(GEMV_NROWS, M) ).has_value() ){
            
            auto [row_start, row_end]= *block_rows;
            
            /*
            M % 64 \in [0, 64)

            let, k= floor(M / 64) * 64 (<= M)

            we handle: 
                - A[:k] in #section-1
                - A[k:] in #section-2

            detail:
                RoPE is applied to: query & key embeddings
                for the model qwen2.5 0.5B, 64 | M
                thus, RoPE is omitted from #section-2
            */
            const uint64_t tail_start= row_end - row_end % GEMV_NROWS_TILE;

            /*
            #section-1

            1.a. iterate over the sub-matrix A[row_start:tail_start] in steps of 64
            - note that: 64 | tail_start
            */
            for(uint64_t offset_A= row_start; offset_A < tail_start; offset_A+=GEMV_NROWS_TILE){
                
                // 1.b. iterate over the sub-matrix A[i:i+64] in steps of 8
                
                // 2. perform gemv on 8 [consecutive-] rows of A; output shall be 8 * (8 f32 numbers)
                __m256 output[GEMV_NROWS_TILE/GEMV_NROWS_ILP];

                for(uint32_t offset_tile= 0; offset_tile < GEMV_NROWS_TILE; offset_tile+= GEMV_NROWS_ILP){

                    const uint64_t offset_row= offset_A + offset_tile;

                    // 2.a. ascertain [base-pointers to] rows which constitute the sub-matrix A[offset_row:offset_row+8]
                    DTYPE_A const * A_submatrix[GEMV_NROWS_ILP]; 
                    for(uint32_t row= 0; row < GEMV_NROWS_ILP; ++row)
                        A_submatrix[row]= A + (offset_row + row) * N;
                    
                    // 2.b. compute gemv
                    output[offset_tile / GEMV_NROWS_ILP]= micro_gemv<DTYPE_X, DTYPE_A, DTYPE_DST, ACT>(x, A_submatrix, b == nullptr ? nullptr : b + offset_row, N);
                }

                // output: gemv has generated 64 f32 numbers
                // pack 8 __m256 registers into 4 __m512 registers
                Nxf32<4> vy;
                vy[0]= pack_2x256ps_into_1x512ps(output[0], output[1]);
                vy[1]= pack_2x256ps_into_1x512ps(output[2], output[3]);
                vy[2]= pack_2x256ps_into_1x512ps(output[4], output[5]);
                vy[3]= pack_2x256ps_into_1x512ps(output[6], output[7]);
                
                // apply RoPE on 64 f32 numbers
                if constexpr (ROPE)
                    vy= rope_64xf32_neox(vy, g_constants->n_context);
                
                // 3. store the 64 numbers
                #pragma GCC unroll 4
                for(int i= 0; i < 4; ++i)
                    store_16xf32<DTYPE_DST>(y + offset_A + i * 16, vy[i]);
            }

            /*
            #section-2
            scenario: no. of columns of {y, b} == no. of rows of A \in (0, 64)
            

            strictly speaking, this boolean-check is unncessary.
            Q. Why?
            A. if it is false, then the [upcoming] for-loop will also evaluate it as false [before the first iteration begins]
            */
            if (tail_start < row_end){
                
                /*
                1. we generate upto 63 elements. with f32 numbers, we write to atmost 4 cache-lines

                2. 'micro_gemv' geneartes 8 numbers.
                we can run it twice, to generate 16 numbers. 16 f32 \in 1 cache line.
                thus, we reduce the no. of writes by half.
                
                - since all data was padded to occupy a cache-line entirely, we neevr write out-of-bounds
                */

                constexpr uint32_t COUNT = 2;
                constexpr uint32_t STRIDE= COUNT * GEMV_NROWS_ILP;

                __m256 output[COUNT];

                for(uint64_t offset_A= tail_start; offset_A < row_end; offset_A+= STRIDE){
                    
                    // compute
                    for(uint32_t i= 0; i < COUNT; ++i){
                    
                        const uint64_t offset_row= offset_A + i * GEMV_NROWS_ILP;

                        DTYPE_A const * A_submatrix[GEMV_NROWS_ILP]; 

                        // insight: clamp the offset to (M-1) => i never read beyond A
                        for(uint32_t row= 0; row < GEMV_NROWS_ILP; ++row)
                            A_submatrix[row]= A + min<uint64_t>(M-1, offset_row + row) * N;
                        
                        //(b + offset_row + 7) is never out-of-bounds
                        output[i]= micro_gemv<DTYPE_X, DTYPE_A, DTYPE_DST, ACT>(x, A_submatrix, b == nullptr ? nullptr : b + offset_row, N);
                    }

                    // pack
                    __m512 vy= pack_2x256ps_into_1x512ps(output[0], output[1]);
                    
                    // store the 16 numbers
                    store_16xf32<DTYPE_DST>(y + offset_A , vy);
                }
            }
        }
    }

    template<typename DTYPE_X, typename DTYPE_A, typename DTYPE_B, tensor::ACTIVATION ACT>
    __m256 micro_gemv(
        DTYPE_X const * __restrict x,
        DTYPE_A const * __restrict A_submatrix[GEMV_NROWS_ILP],
        DTYPE_B const * __restrict b,
        const uint64_t dim_x)
    {
        /*
        desc: utility function for function 'gemv'

        1. Computes the inner-product b/w x & 8 (consecutive-)rows of A
        2. adds the bias b, if b != nullptr
        3. either applies an activation ACT, or RoPE
        4. returns 8 consecutive-elements of the output-vector 'y'
        */

        static_assert(GEMV_NROWS_ILP == 8, "__m256 hsum_ps(Nxf32<GEMV_NROWS_ILP>) requires that GEMV_NROWS_ILP == 8");
    
        // 0. 8 accumulators; reserves 8 ZMM registers
        Nxf32<GEMV_NROWS_ILP> acc;
        acc.reset();

        // 1. fma: computes 8 running inner-products
        //#pragma GCC unroll 4
        for(uint64_t i= 0; i < dim_x; i+=16){
            const __m512 vx= load_16xf32<DTYPE_X>(x+i);

            #pragma GCC unroll 8
            for(uint32_t r= 0; r < GEMV_NROWS_ILP; ++r){
                const __m512 va= load_16xf32<DTYPE_A>(A_submatrix[r] + i);
                acc[r]= _mm512_fmadd_ps(va, vx, acc[r]);
            }
        }

        // reduction; to 8 inner products
        __m256 ax= hsum_ps(acc);

        // add bias
        if (nullptr != b)
            ax= _mm256_add_ps(ax, load_8xf32<DTYPE_B>(b));

        // apply an activation function
        return apply<__m256, ACT>(ax);
    }

  // GEMM
  template<typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, tensor::ACTIVATION ACT, bool ROPE>
  void gemm(cptensor dst){
    /*
    desc: GEMM, i.e.,
      Y= X \dot A^T + B
      
      where,
        X \in R^{M*K} => dst->src[0]->shape = {K, M, 1, 1}
        A \in R^{N*K} => dst->src[1]->shape = {K, N, 1, 1}
        B \in R^{M*N} => dst->src[2]->shape = {N, M, 1, 1}
        Y \in R^{M*N} => dst->shape         = {N, M, 1, 1}
        
        M, N, K \in Z^{++}
    */

    // type-check
    static_assert(is_same_v<DTYPE_X  , float>   || is_same_v<DTYPE_X  , float16_t>, "unsupported template-type parameter passed as SRC");
    static_assert(is_same_v<DTYPE_A  , float>   || is_same_v<DTYPE_A  , float16_t>, "unsupported template-type parameter passed as SRC");
    static_assert(is_same_v<DTYPE_DST, DTYPE_X> || is_same_v<DTYPE_DST, DTYPE_A>,   "unsupported template-type parameter passed as DTYPE_DST");
    static_assert(sizeof(DTYPE_DST) * 16 % (is_same_v<DTYPE_DST, float> ? 64 : 32) == 0, "refer #3 in docs/lessons.md");

    // lacks support
    DEBUG_ERROR_CHECK(dst->src[2] == nullptr || dst->src[2]->shape[1] == 1 || dst->src[2]->shape[1] == dst->shape[1], "kernels::gemm:: support is limited for biad add. either B.shape[1] == Y.shape[1] or B.shape[1] == 1.");

    const uint64_t
      M= dst->shape[1],
      N= dst->shape[0],
      K= dst->src[0]->shape[0];

    // essential run-time checks
    // on N
    constexpr bool flag= is_same_v<DTYPE_DST, float>;
    constexpr uint64_t modulo= flag ? 64 : 32;
    DEBUG_ERROR_CHECK(
        (N % 16 * sizeof(DTYPE_DST)) % modulo == 0,
        format(
            "kernels:: the tensors (bias & output) use {}-intrinsics to load-&-store data, "
            "which mandate that the (input) memory-address(es) be aligned with {} "
            "=> For GEMM: {} | stride (b/w consecutive rows of the matrix). "
            "The user's choice of N violates the constraint on the stride.",
            flag ? "AVX512" : "AVX256",
            modulo,
            modulo,
            flag ? "float" : "float16_t"
        )
    );
    DEBUG_ERROR_CHECK(!ROPE || N % 64 == 0, "kernels:: support for RoPE is limited to Qwen2.5 0.5B where DIM_HEAD == 64. The user's choice of N violates this constraint.");
    // on K
    DEBUG_ERROR_CHECK(K % 32 == 0, "kernels:: micro_gemm expects K % 32 == 0.");

    /*
    1.a. distribute sub-matrices X[start_M_block:end_M_block] amongst the threads
      - expectation: when sizeof( X[start_M_block:end_M_block] ) < sizeof(Li cache) / 2,
        temporal-locality shall keep it resident in the Li cache; where i \in [1, 3]
    */
    row_block block_rows;
    while( ( block_rows= atomic::counter.get_range(GEMM_NROWS_BLOCK, M) ).has_value() ){
      auto [start_M_block, end_M_block]= *block_rows;
      
      /*
      1.b. select a sub-matrix A[start_N_block:end_N_block]
        - expectation: when sizeof( A[start_N_block:end_N_block] ) < sizeof(Li cache) / 2,
        temporal-locality shall keep it resident in the Li cache; where i \in [1, 3]
      */
      for(uint64_t N_block= 0; N_block < N; N_block += GEMM_NROWS_BLOCK){

        const uint64_t
            start_N_block= N_block,
              end_N_block= min<uint64_t>(N, N_block + GEMM_NROWS_BLOCK), // clamp
            buffer_usage = (end_N_block % GEMM_NROWS_BLOCK == 0) ? GEMM_NROWS_BLOCK : end_N_block % GEMM_NROWS_BLOCK;

        /*
        now we stream rows from the 2 sub-matrices, resident in the Li cache
        2. compute GEMM.
          each row in
            - X[start_M_block:end_M_block] is read RN times
            - A[start_N_block:end_N_block] is read RM times

        detail: all 2-or-higher-dimensional tensors were padded with extra rows,
        so   , common::GEMM_R | N
        where, common::GEMM_R = 4 && kernels::GEMM_RN= common::GEMM_R

        consequently, we neither read [from X or A] nor write [to Y] out-of-bounds
        */
        for(uint64_t start_m= start_M_block; start_m < end_M_block; start_m+=GEMM_RM){
            for(uint64_t start_n= start_N_block; start_n < end_N_block; start_n+=GEMM_RN)
                micro_gemm<DTYPE_X, DTYPE_A, GEMM_RM, GEMM_RN>(dst, start_m, start_n, K);

            buffer_gemm.fused_bias_transform_store<DTYPE_DST, ACT, ROPE>(dst, start_m, start_N_block, buffer_usage);
        }
      }
    }
  }
  
  template<typename DTYPE_X, typename DTYPE_A, uint32_t RM, uint32_t RN>
  void micro_gemm(cptensor dst, const uint64_t start_X, const uint64_t start_A, const uint64_t K){

    static_assert(RM == 4 && RN == 4);
    static_assert(RM <= GEMM_RM && RN <= GEMM_RN);

    /*
    desc: GEMM, i.e.,
      Y= X * A^T + B
      
      where,
        X \in R^{M*K} => dst->src[0]->shape = {K, M, 1, 1}
        A \in R^{N*K} => dst->src[1]->shape = {K, N, 1, 1}
        B \in R^{M*N} => dst->src[2]->shape = {N, M, 1, 1}
        Y \in R^{M*N} => dst->shape         = {N, M, 1, 1}
        
        M, N, K \in Z^{++}
    */
   
    // type-check
    static_assert(is_same_v<DTYPE_X, float> || is_same_v<DTYPE_X, float16_t>, "unsupported template-type parameter");
    static_assert(is_same_v<DTYPE_A, float> || is_same_v<DTYPE_A, float16_t>, "unsupported template-type parameter");

    const uint64_t
        offset_A= start_A * K,
        offset_X= start_X * K;

    DTYPE_X const * __restrict X= static_cast<DTYPE_X const *>(dst->src[0]->address) + offset_X;
    DTYPE_A const * __restrict A= static_cast<DTYPE_A const *>(dst->src[1]->address) + offset_A;

    // 0. instantiate RM*RN accumulators
    __m512 acc[RM][RN];
    #pragma GCC unroll 16
    for(uint32_t i= 0; i < RM; ++i)
        for(uint32_t j= 0; j < RN; ++j)
            acc[i][j]= _mm512_setzero_ps();

    // enables the compiler to optimize the outer-for loop
    //[[assume(K % 32 == 0)]];

    // 1. fma
    for(uint64_t k= 0; k < K; k+=32){

        // read 32 floats from RN rows of A; reserves 2 * RN ZMMs
        __m512 va_lo[RN], va_hi[RN];
        #pragma GCC unroll 4
        for(uint32_t i= 0 ; i < RN; ++i){
            va_lo[i]= load_16xf32<DTYPE_A>(A + k      + i * K);
            va_hi[i]= load_16xf32<DTYPE_A>(A + k + 16 + i * K);
        }

        // compute RM*RN running-inner-products
        //#pragma GCC unroll 4
        for(uint32_t i= 0 ; i < RM; ++i){
            // read 32 floats from X; reserves 2 ZMMs
            const __m512
                vx_lo= load_16xf32<DTYPE_X>(X + k      + i * K),
                vx_hi= load_16xf32<DTYPE_X>(X + k + 16 + i * K);
            #pragma GCC unroll 4
            for(uint32_t j= 0; j < RN; ++j)
                acc[i][j]= _mm512_fmadd_ps(vx_lo, va_lo[j], _mm512_fmadd_ps(vx_hi, va_hi[j], acc[i][j]));
        }
    }

    /*
    2.  a. reduce: to RM*RN f32 inner products
            - RN values exist in contiguous-memory
        b. add the bias, if it exists
        c. optional reduction in precision; map: f32 -> f16
        d. store
    */
   #pragma GCC unroll 4
   for(uint32_t r= 0; r < RM; ++r){
        __m128 result= hsum_ps(acc[r][0], acc[r][1], acc[r][2], acc[r][3]); // since RN == 4
        _mm_store_ps(&buffer_gemm[r][start_A % GEMM_NROWS_BLOCK], result);
    }
  }
}

namespace kernels::flash{

    // class definitions
    template<uint32_t N_GROUP, uint32_t DIM_HEAD, uint32_t N_KBLOCK> // N_KBLOCK = K[i:i+N_KBLOCK][DIM_HEAD] = no. of inner-products
    struct Buffer{
        /*
        template arguments:
            N_GROUP : [read as "size of the group".] No. of query-heads per {key, value}-head
            DIM_HEAD: dimension of a {q, k, v} head
            N_KBLOCK: read as "No. of key-embeddings which comprise a block". block aka tile i.e., a sub-matrix

        desc: All running-variables \in group are computed parallely, to minimize I/O,
            since 1 key-head attends to N_GROUP query-heads

        info: 
        Q. Why did i create arrays within an instance, rather store vectors (where each vector contains a pointer to [memory on] the heap)?
        Ans. To reduce the # of jumps from 2 to 1.
        */

        static_assert(N_GROUP <= 8);

        alignas(common::MEMORY_ALIGNMENT) float
            numerator[N_GROUP][N_KBLOCK], // stores, first [<= N_KBLOCK] inner-products ip, then [<= N_KBLOCK] exp^{ip} 
                 rmax[N_GROUP],
                 rden[N_GROUP],
                rovec[N_GROUP][DIM_HEAD], // stores the un-normalized output-vector [per group]
            inner_products[8]; // enables the usage of the optimized-kernel 'hsum_ps()' for <= 8 horizontal-reductions, used in 'gqa_gemv' step 1.b.ii.

        Buffer(){
            reset();
        }

        void reset(){
            // desc: reset buffers to 0 or -\infty

            // set to {0x00}
            memset(rden,  0x00, N_GROUP * sizeof(float));
            memset(rovec, 0x00, N_GROUP * DIM_HEAD * sizeof(float));
            
            // set to {NEG_INFINITY}
            fill_n(rmax, N_GROUP, NEG_INFINITY);
            reset_numerator();
        }

        void reset_numerator(){
            // desc: set numerators to -\infty
            float* p = &numerator[0][0];
            fill_n(p, N_GROUP * N_KBLOCK, NEG_INFINITY);
        }

        float max(const uint32_t i){
            // desc: returns the max element in the row i

            DEBUG_ERROR_CHECK(i < N_GROUP, "kernels::flash::Buffer::max() i >= N_GROUP");
            const float *ptr= &numerator[i][0];
            return *max_element(ptr, ptr + N_KBLOCK);
        }

        [[nodiscard]] float exp(const uint32_t head){
            /*
            desc.: map: numerator -> exp(numerator)

            returns: \sum_{i=0}^{N_KBLOCK-1} exp(numerator[i])
            - to update 'rden'
            
            dependency: it is assumed that
            - rmax has been updated [from previous-rmax] to current-rmax
            - unused elements in the buffer numerator[i][:] contain -\infty so that exp() == 0
            */
            DEBUG_ERROR_CHECK(head < N_GROUP, format("kernels::flash::Buffer::exp() h >= N_GROUP. (head, N_GROUP): {} {}", head, N_GROUP));

            static_assert(N_KBLOCK % 16 == 0, "method Buffer::exp(...) uses AVX512, thus operates with 16 f32 numbers.");
            static_assert(N_KBLOCK % 64 == 0, "method Buffer::exp(...) optimized for 64 | N_KBLOCK.");

            // init
            float * __restrict ptr = &numerator[head][0];
            // 1 rmax
            const __m512 vrmax= _mm512_set1_ps(rmax[head]);
            // 2 accumulators
            Nxf32<2> vacc;
            vacc.reset();
            // 4 lanes of 16 f32 numbers are procesed; thus 1 + 2 + 4 ZMMs
            Nxf32<4> vnum;

            // since i transform the entire buffer numerator[i][:], i must ensure that unused elements contain -\infty so that exp() == 0
            for(uint32_t t= 0; t < N_KBLOCK; t+=64){
                
                // load, exp(), store
                #pragma GCC unroll 4
                for(uint32_t i= 0; i < 4; ++i){
                    // map: num -> exp(num - rmax); expected peak-usage in 'exp_ps()' is ~ 4 ZMMs
                    vnum[i]= exp_ps( _mm512_sub_ps(_mm512_load_ps(ptr + t + i * 16), vrmax) );
                    // store
                    _mm512_store_ps(ptr + t + i * 16, vnum[i] );
                }
                
                // accumulate, to update rden[i]
                #pragma GCC unroll 2
                for(int i= 0; i < 2; ++i)
                    vacc[i]= _mm512_add_ps(vacc[i], _mm512_add_ps(vnum[i], vnum[i+2]));
            }

            return _mm512_reduce_add_ps(_mm512_add_ps(vacc[0], vacc[1]));
        }

        void normalize_store(float * dst, const uint32_t group_id){

            /*
            desc:
                1. concludes the running-softmax, with:
                    ovec= rovec / rden
                2. stores the ovec at the address: dst + group_id * N_GROUP * DIM_HEAD
            */

            //DEBUG_ERROR_CHECK(group_id < N_HEADS_KV, "kernels::flash::Buffer::normalize_store() group_id >= N_HEADS_KV");
            DEBUG_ERROR_CHECK(group_id < 2, "kernels::flash::Buffer::group_id >= 2. Support is limited to N_HEADS_KV == 2");

            static_assert(DIM_HEAD == 64, "kernels::flash::Buffer: normalize_store(...) is optimized for DIM_HEAD == 64");
            static_assert( N_GROUP <= 8,  "kernels::flash::Buffer: normalize_store(...) is optimized for N_GROUP <= 8");

            // init
            float * dst_group= dst + group_id * N_GROUP * DIM_HEAD;

            // read rden; reserves <= 8 ZMMs
            __m512 vmul[N_GROUP];
            #pragma GCC unroll 8
            for(int g= 0; g < N_GROUP; ++g){
                DEBUG_ERROR_CHECK(rden[g] > 0.0f, "kernels::flash::Buffer::rden[g] <= 0.0f");
                vmul[g]= _mm512_set1_ps(1.0f/rden[g]);
            }

            // rovec[d:d+32] / rden
            for(int d= 0; d < DIM_HEAD; d+=32){
                
                // reserves <= 16 ZMMs; total 24 ZMMs reserved
                #pragma GCC unroll 8
                for(int g= 0; g < N_GROUP; ++g){

                    // init
                    float const * __restrict _rovec_ = &rovec[g][d];
                    float       * __restrict _dst_   = dst_group + d + DIM_HEAD * g;

                    // load
                    const __m512 rovec_lo= _mm512_load_ps(_rovec_);
                    const __m512 rovec_hi= _mm512_load_ps(_rovec_+16);

                    // normalize & store
                    _mm512_store_ps(_dst_   , _mm512_mul_ps(rovec_lo, vmul[g]));
                    _mm512_store_ps(_dst_+16, _mm512_mul_ps(rovec_hi, vmul[g]));
                }
            }
        }

        void sync(const Buffer<N_GROUP, DIM_HEAD, N_KBLOCK>& other){
            /*
            desc.: synchronizes self (i.e., "this" object) with [the] other [object]
                
            updates:
                - rmax[N_GROUP]
                - rden[N_GROUP]
                - rovec[N_GROUP][DIM_HEAD]

            note: it does not normalize rovec with rden (i.e., rovec /= rden)
            */

            for(uint32_t g= 0; g < N_GROUP; ++g){

                const float _rmax_= std::max(rmax[g], other.rmax[g]);
                
                /*
                sentinel: _rmax_ == NEG_INFINITY => both are NEG_INFINITY
                and, NEG_INFINITY - NEG_INFINITY == NaN
                */
                const float m= _rmax_ != NEG_INFINITY ? _rmax_ : 0.0f;
                const float a= std::exp(      rmax[g] - m);
                const float b= std::exp(other.rmax[g] - m);

                rmax[g]= _rmax_;

                rden[g]= a * rden[g] + b * other.rden[g];

                // reserves 2 ZMMs
                const __m512
                    va= _mm512_set1_ps(a),
                    vb= _mm512_set1_ps(b);

                // reserves 8 ZMMs
                #pragma GCC unroll 4
                for(uint32_t d= 0; d < DIM_HEAD; d+=16){

                    float       * __restrict ptr_1=       &rovec[g][d];
                    float const * __restrict ptr_2= &other.rovec[g][d];

                    const __m512
                        vself  = _mm512_load_ps(ptr_1),
                        vother = _mm512_load_ps(ptr_2);

                    _mm512_store_ps(ptr_1, _mm512_fmadd_ps(va, vself, _mm512_mul_ps(vb, vother)));
                }
            }
        }
    };

    template<uint32_t N_GROUP, uint32_t DIM_HEAD, uint32_t N_KBLOCK, uint32_t N_BUFFERS>
    struct Buffers{
        /*
        info: 
        Q. Why did i create arrays within an instance, rather store vectors (where each vector contains a pointer to [memory on] the heap)?
        Ans. To reduce the # of jumps from 2 to 1.
        */
        array<Buffer<N_GROUP, DIM_HEAD, N_KBLOCK>, N_BUFFERS> buffers;

        void reset(){
            for(int i= 0; i < N_BUFFERS; ++i)
                buffers[i].reset();
        }

        void reset_numerator(){
            for(int i= 0; i < N_BUFFERS; ++i)
                buffers[i].reset_numerator();
        }

        Buffer<N_GROUP, DIM_HEAD, N_KBLOCK>& operator[](uint32_t i) noexcept {
            return buffers[i];
        }

        const Buffer<N_GROUP, DIM_HEAD, N_KBLOCK>& operator[](uint32_t i) const noexcept {
            return buffers[i];
        }

        template<uint64_t STRIDE>
        void normalize_store(float * dst, const uint32_t group_id, const uint32_t n_buffers){
            for(uint32_t i= 0; i < n_buffers; ++i)
                buffers[i].normalize_store(dst + i * STRIDE, group_id);
        }
    };

    // global-variables; optimized for Qwen2.5 0.5B
    // threads shall synchronize their [partial-]results when using 'buffers_gemv' 
    inline              Buffers<QWEN2P5_N_GROUP, QWEN2P5_DIM_HEAD, GEMV_NROWS   , common::N_THREADS> buffers_gemv;
    // "thread_local" because the threads shall perform independent-work on 'buffers_gemm'
    inline thread_local Buffers<QWEN2P5_N_GROUP, QWEN2P5_DIM_HEAD, GEMM_NROWS_KV, GEMM_NROWS_Q     > buffers_gemm;

    // GEMV
    template<uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void gqa_gemv(cptensor dst){

        // assertions
        static_assert(DIM_HEAD % 16 == 0, "require 16 | DIM_HEAD, as AVX512 is used");
        static_assert(N_HEADS_Q > N_HEADS_KV && N_HEADS_Q % N_HEADS_KV == 0, "your configuration \\notin {GQA, MLA}.");

        constexpr uint32_t N_GROUP= N_HEADS_Q/N_HEADS_KV;
        static_assert(N_GROUP <= MAX_N_GROUP, "# of query-heads per key-head > MAX_N_GROUP. This kernel is designed for N_GROUP <= MAX_N_GROUP.");

        //static_assert(common::N_THREADS >= 2 * N_HEADS_KV, "This kernel is designed for >= 2 threads per KV head");
        static_assert(atomic::N_ATOMIC_COUNTERS >= N_HEADS_KV, "\n1. For Qwen2.5 0.5B: N_HEADS_KV == 2 => K= {K_1, K_2}.\n 2. \\exists >= 1 threads per K_i\nThus, we need 1 atomic-counter per K_i");
    

        constexpr float SCALE= 1.0f / __builtin_sqrt(DIM_HEAD);
        const __m256   vscale= _mm256_set1_ps(SCALE);

        // error check
        DEBUG_ERROR_CHECK(dst->src[1]->shape[1] == dst->src[2]->shape[1], "kernels::flash:: K->shape[1] != V->shape[1]");
        const uint32_t n_context= g_constants->n_context + dst->src[1]->shape[1]; // 2nd variable == 1

        /*
        init: bind each thread to a group ID
        how: use the thread's ID to assign it a group ID,
        where, a group ID \in [0, N_HEADS_KV)
        */
        const uint32_t thread_id= threadID.get();
        const uint32_t  group_id= thread_id % N_HEADS_KV;

        float const * __restrict q= static_cast<float const *>(dst->src[0]->address) + group_id * DIM_HEAD * N_GROUP;
        float const * __restrict K= static_cast<float const *>(dst->src[1]->address) + group_id * DIM_HEAD;
        float const * __restrict V= static_cast<float const *>(dst->src[2]->address) + group_id * DIM_HEAD;

        constexpr uint64_t STRIDE= N_HEADS_KV * DIM_HEAD;

        /*
        0. distribute sub-matrices [of K_g & V_g] amongst the threads
        where g == group_id
        */
        row_block block_rows;
        while( ( block_rows= atomic::counters.get_range(group_id, GEMV_NROWS, n_context) ).has_value() ){
            
            auto [row_start, row_end]= *block_rows;

            auto& buffer= buffers_gemv[thread_id];
            
            // 0. reset: buffer.numerator[N_GROUP][GEMV_NROWS] to {NEG_INFINITY}, so that exp(numerator[i][j])= 0.0f
            buffer.reset_numerator();
            
            // 1. compute inner-products b/w the key-heads K_g[:t] with N_GROUP query-heads q_g[t]
            
            // iterate over K_g[row_start:row_end]
            for(uint64_t t= row_start; t < row_end; ++t){
                
                float const * __restrict kh= K + t * STRIDE;

                // a. init
                Nxf32<8> vacc;
                vacc.reset();

                // b.i. compute inner-products
                //#pragma GCC unroll 2
                for(uint32_t d= 0; d < DIM_HEAD; d+=16){
                    // read key-head: each key-head is [read once &] used N_GROUP times
                    __m512 vk= _mm512_load_ps(kh+d);

                    #pragma GCC unroll 8
                    for(uint32_t g= 0; g < N_GROUP; ++g){
                        // read query-head
                        float const * __restrict qh= q + g * DIM_HEAD;
                        __m512 vq= _mm512_load_ps(qh + d);
                        // fma
                        vacc[g]= _mm512_fmadd_ps(vk, vq, vacc[g]);
                    }
                }

                // b.ii. optimized 8 horizontal-reductions, results in N_GROUP inner-products b/w 1 key-head & N_GROUP query-heads
                __m256 ip= hsum_ps(vacc);
                // scale the inner-products by 1/sqrt(DIM_HEAD)
                ip= _mm256_mul_ps(ip, vscale);
                _mm256_store_ps( &buffer.inner_products[0], ip);

                // c. store; strided write; the threads have separate buffers
                #pragma GCC unroll 8
                for(uint32_t g= 0; g < N_GROUP; ++g)
                    buffer.numerator[g][t % GEMV_NROWS]= buffer.inner_products[g];
            }
            
            /*
            2. update the running-variables: rden, rmax, rovec
            - rovec undergoes attenuation here, but not addition, i.e., this is a partial-update [for rovec]
            */
            for(uint32_t g= 0; g < N_GROUP; ++g){

                // a. compute the new-rmax: from {prev-rmax, buffer's rmax}
                const float _rmax_= max(buffer.rmax[g], buffer.max(g));
                
                /*
                sentinel: _rmax_ == NEG_INFINITY => previous-rmax == buffer's rmax == NEG_INFINITY
                => exp() == 0 => nothing-to-update
                */
                if (_rmax_ == NEG_INFINITY){
                    buffer.rden[g]= 0.0f;
                    // equivalent to applying buffer.exp(g); function 'update_rovec' expects e^{inner_products}
                    memset(&buffer.numerator[g][0], 0x00, sizeof(buffer.numerator[0]));
                    memset(&buffer.rovec[g][0]    , 0x00, sizeof(buffer.rovec[0]));
                    continue;
                }

                // b. multiplier, to attenuate rden & rovec
                const float mul= std::exp(buffer.rmax[g] - _rmax_);
                
                // c. store new-rmax
                buffer.rmax[g] = _rmax_;

                // b.i. attenuate rden
                buffer.rden[g]*= mul;
                
                // b.ii. attenuate rovec
                const __m512 vmul= _mm512_set1_ps(mul);
                float * __restrict rovec= &buffer.rovec[g][0];
                #pragma GCC unroll 4
                for(uint32_t d= 0; d < DIM_HEAD; d+=16)
                    _mm512_store_ps(
                        rovec + d,
                        _mm512_mul_ps(
                            _mm512_load_ps(rovec + d),
                            vmul)
                        );
                
                // d & e. map: numerators -> exp(numerators), then update rden
                buffer.rden[g]+= buffer.exp(g);
            }

            // 3. update rovec
            // iterate over V_g[row_start:row_end]
            for(uint64_t t= row_start; t < row_end; ++t){
                // read value-head: each value-head is [read once &] used N_GROUP times
                float const * __restrict vh= V + t * STRIDE;
                
                // add to rovec
                for(uint32_t g= 0; g < N_GROUP; ++g){
                    // strided read: tradeoff: i read V[t] only 1 once, thus reducing memory-traffic
                    const float   mul= buffer.numerator[g][t % GEMV_NROWS];
                    const __m512 vmul= _mm512_set1_ps(mul);

                    float * __restrict rovec= &buffer.rovec[g][0];
                    #pragma GCC unroll 4 // uses 8 ZMMs
                    for(uint32_t d= 0; d < DIM_HEAD; d+=16)
                        _mm512_store_ps(
                            rovec+d,
                            _mm512_fmadd_ps(
                                vmul,
                                _mm512_load_ps(vh + d),
                                _mm512_load_ps(rovec+d)
                            )
                        );
                }
            }
        }

        // 4. wait for all threads to finish their work
        atomic::barrier();

        /*
        5. 1 thread (per group ID) will perform the reduction
        - here, the thread with the smallest thread ID is chosen
        */
        if (thread_id == group_id){

            // synchronize the data in the buffers
            auto& acc= buffers_gemv[thread_id];
            // if there are >= 2 threads for this group ID, accumulate the results in 'acc'
            for(uint32_t i= thread_id + N_HEADS_KV; i < common::N_THREADS; i+=N_HEADS_KV)
                acc.sync(buffers_gemv[i]);
            
            // conclude gqa
            acc.normalize_store(static_cast<float *>(dst->address), group_id);
        }
    }

    // GEMM
    template<uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void gqa_gemm(cptensor dst){

        // assertions
        static_assert(DIM_HEAD % 16 == 0, "require 16 | DIM_HEAD, as AVX512 is used");
        static_assert(N_HEADS_Q > N_HEADS_KV && N_HEADS_Q % N_HEADS_KV == 0, "your configuration \\notin {GQA, MLA}.");

        constexpr uint32_t N_GROUP= N_HEADS_Q/N_HEADS_KV;
        static_assert(N_GROUP <= MAX_N_GROUP, "# of query-heads per key-head > MAX_N_GROUP. This kernel is designed for N_GROUP <= MAX_N_GROUP.");

        // error checks
        DEBUG_ERROR_CHECK(dst->src[0]->shape[1] == dst->src[1]->shape[1], "kernels::flash:: Q->shape[1] != K->shape[1]");
        DEBUG_ERROR_CHECK(dst->src[1]->shape[1] == dst->src[2]->shape[1], "kernels::flash:: K->shape[1] != V->shape[1]");

        // init
        const uint32_t thread_id= threadID.get();
        const uint32_t  group_id= thread_id % N_HEADS_KV;

        const uint64_t nrows_Q= static_cast<uint64_t>(dst->src[0]->shape[1]);

        // 0. distribute sub-matrices of Q amongst the threads; thus the threads' work is independent
        row_block block_rows;
        while( ( block_rows= atomic::counters.get_range(group_id, GEMM_NROWS_Q, nrows_Q) ).has_value() ){
            
            auto [start_Q_block, end_Q_block]= *block_rows;

            //DEBUG_LOG(format("thread_id: start_Q_block, end_Q_block: {}, {}, {}", thread_id, start_Q_block, end_Q_block));

            // this thread may use [1, GEMM_NROWS_Q] buffers. 
            const uint32_t n_buffers_used= end_Q_block % GEMM_NROWS_Q == 0 ? GEMM_NROWS_Q : end_Q_block % GEMM_NROWS_Q;

            // this thread resets its buffers 
            buffers_gemm.reset();

            //
            const uint64_t end_KVCache= end_Q_block + g_constants->n_context;
            //DEBUG_LOG(format("gqa_gmm: {} {}", end_Q_block, g_constants->n_context));

            // process sub-matrices (\in K & V) of size GEMM_NROWS_KV
            for(uint64_t start_KV_block= 0; start_KV_block < end_KVCache; start_KV_block += GEMM_NROWS_KV){

                // do not over-reach
                const uint64_t end_KV_block= min<uint64_t>(end_KVCache, start_KV_block + GEMM_NROWS_KV);

                // reset: all numerator-arrays to {NEG_INFINITY}, so that exp(numerator[i][j])= 0.0f
                buffers_gemm.reset_numerator();

                // Q[start_Q_block:end_Q_block] \cdot K[:end_KV_block]
                for(uint64_t q_start= start_Q_block; q_start < end_Q_block; q_start+=GEMM_RM){

                    // ensures causality; Q[:i] cannot attend to K[i:]; 2nd argument = n_context + q_end
                    const uint64_t k_end= min<uint64_t>(end_KV_block, g_constants->n_context + q_start + GEMM_RM);

                    // compute RM*RN inner-products
                    for(uint64_t k_start= start_KV_block; k_start < k_end; k_start+=GEMM_RN)
                        gemm_with_causal_mask<DIM_HEAD, N_HEADS_Q, N_HEADS_KV, GEMM_RM, GEMM_RN>(dst, group_id, q_start, k_start);
                }

                // update running variables
                update_rvariables<DIM_HEAD, N_GROUP>(n_buffers_used);

                // update rovec
                update_rovec<DIM_HEAD, N_HEADS_Q, N_HEADS_KV>(dst, group_id, start_Q_block, start_KV_block, end_Q_block, end_KV_block);
            }
            
            // conclude gqa, and store the output-vector
            constexpr uint64_t STRIDE_Q= N_HEADS_Q * DIM_HEAD;
            buffers_gemm.normalize_store<STRIDE_Q>(static_cast<float *>(dst->address) + start_Q_block * STRIDE_Q, group_id, n_buffers_used);
        }
    }

    template<uint32_t DIM_HEAD, uint32_t  N_HEADS_Q, uint32_t N_HEADS_KV, uint32_t RM, uint32_t RN>
    void gemm_with_causal_mask(cptensor dst, const uint32_t group_id, const uint64_t start_Q, const uint64_t start_K){
        // desc: computes RM*RN inner products; use start_Q & start_K to ensure causality b/w Q & K

        // assertions            
        static_assert(RM + RN + RM * RN <= 32, "required: RM + RN + RM * RN <= 32");
        static_assert(RM == 4 && RN == 4, "support is limited to this configuration");
        static_assert(DIM_HEAD % 16 == 0, "require 16 | DIM_HEAD, as AVX512 is used");
        static_assert(N_HEADS_Q > N_HEADS_KV && N_HEADS_Q % N_HEADS_KV == 0, "your configuration \\notin {GQA, MLA}.");

        // error-check
        //DEBUG_LOG(format("start_Q, start_K, n_context: {}, {}, {}", start_Q, start_K, g_constants->n_context));
        //DEBUG_ERROR_CHECK(start_K <= g_constants->n_context + start_Q + RM, "kernels::flash::gemm_with_causal_mask: input violates causality: start_K > n_context + start_Q + RM");
        DEBUG_ERROR_CHECK(start_K < g_constants->n_context + start_Q + RM, "kernels::flash::gemm_with_causal_mask: input violates causality.");
        
        // 0. init

        // a. compute addresses of Q_{group_id}[start_Q] & K_{group_id}[start_K] 
        constexpr uint32_t N_GROUP= N_HEADS_Q / N_HEADS_KV;

        constexpr uint64_t STRIDE_Q= static_cast<uint64_t>(DIM_HEAD) * N_HEADS_Q;
        constexpr uint64_t STRIDE_K= static_cast<uint64_t>(DIM_HEAD) * N_HEADS_KV;

        float const *            Q= static_cast<float const *>(dst->src[0]->address) + start_Q * STRIDE_Q + group_id * N_GROUP * DIM_HEAD;
        float const * __restrict K= static_cast<float const *>(dst->src[1]->address) + start_K * STRIDE_K + group_id           * DIM_HEAD;

        /*
        old: pre g_constants->n_context
        
        // b. if diagonal == true, create a causal mask
        const bool diagonal= start_K == g_constants->n_context + start_Q;
        const array<__mmask8, 4> MASK=
            diagonal ?
            array<__mmask8, 4>{0xE, 0xC, 0x8, 0x0}:
            array<__mmask8, 4>{0x0, 0x0, 0x0, 0x0};
        */
        
        /*
        new: post g_constants->n_context
        
        b.
            i. 4 | start_Q && n_context \in Z^{++}, thus the sum (start_Q + n_context) \in Z^{++}, i.e., the offset is not necessarily a multiple of 4
            
            ii. thus, we must compute the [causal-] mask per lane. lane k may attend to lane q iff start_K + k <= n_context + start_Q + q

        Shift table:
        | n_unmasked_lanes | 0xF << n | & 0xF| Allowed lanes |
        | 0                | 0xF      | 0xF  | none          |
        | 1	               | 0x1E     | 0xE  | 0             |
        | 2	               | 0x3C     | 0xC  | 0, 1          |
        | 3	               | 0x78     | 0x8  | 0, 1, 2       |
        | 4	               | 0xF0     | 0x0  | 0, 1, 2, 3    |
        */
        const int64_t offset_qk= static_cast<int64_t>(g_constants->n_context) + static_cast<int64_t>(start_Q) - static_cast<int64_t>(start_K);
        array<__mmask8, 4> MASK;
        for(int r= 0; r < 4; ++r){
            const int64_t n_unmasked_lanes= clamp<int64_t>(offset_qk + r + 1, 0, 4);
            MASK[r]= static_cast<__mmask8>((0xF << n_unmasked_lanes) & 0xF);
        }
        
        // c. initialize constants
        constexpr float SCALE     = 1.0f / __builtin_sqrt(DIM_HEAD);
        const __m128 vscale       = _mm_set1_ps(SCALE);
        const __m128 neg_infinity = _mm_set1_ps(NEG_INFINITY);
        const uint64_t col_k      = start_K % GEMM_NROWS_KV;
        
        // 1. compute RM*RN inner-products per query_head \in group_id
        for(int query_head= 0; query_head < N_GROUP; ++query_head){

            // a. compute the address of the query_head
            float const * __restrict Qg= Q + query_head * DIM_HEAD;

            // b. instantiate RM*RN accumulators
            __m512 acc[RM][RN];

            #pragma GCC unroll 4
            for(int i= 0; i < RM; ++i)
                #pragma GCC unroll 4
                for(int j= 0; j < RN; ++j)
                    acc[i][j]= _mm512_setzero_ps();

            // c. compute RM*RN inner-products
            for(uint64_t d= 0; d < DIM_HEAD; d+=16){

                // i. read RN lanes [of 16 f32 numbers] from RN rows of A
                __m512 kh[RN];
                #pragma GCC unroll 4
                for(uint64_t i= 0 ; i < RN; ++i)
                    kh[i]= _mm512_load_ps(K + d + i * STRIDE_K);

                // ii. fma
                #pragma GCC unroll 4
                for(uint64_t i= 0 ; i < RM; ++i){
                    const __m512 qh= _mm512_load_ps(Qg + d + i * STRIDE_Q);
                    #pragma GCC unroll 4
                    for(uint64_t j= 0; j < RN; ++j)
                        acc[i][j]= _mm512_fmadd_ps(qh, kh[j], acc[i][j]);
                }
            }

            /*
            3.  a. reduce: to RM*RN f32 inner-products
                b. store in the buffer
                - RN values exist in contiguous-memory
            */
            #pragma GCC unroll 4
            for(uint64_t r= 0; r < RM; ++r){
                // SIMD horizontal-reduction
                __m128 inner_products= hsum_ps(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                // mask to ensure causality
                inner_products= _mm_mask_blend_ps(MASK[r], inner_products, neg_infinity);
                // store
                float * __restrict ptr= &buffers_gemm[ (start_Q + r) % GEMM_NROWS_Q ].numerator[query_head][col_k];
                _mm_store_ps(ptr, _mm_mul_ps(inner_products, vscale));
            }
        }
    }

    template<uint32_t DIM_HEAD, uint32_t N_GROUP>
    void update_rvariables(const uint32_t n_buffers_used){
        /*
        desc: update the running-variables: rden, rmax, rovec
        - rovec undergoes attenuation here, but not addition, i.e., this is a partial-update [for rovec]
        */
        static_assert(DIM_HEAD % 16 == 0, "require 16 | DIM_HEAD, as AVX512 is used");

        for(int q= 0; q < n_buffers_used; ++q){
            auto& buffer= buffers_gemm[q];
            for(uint32_t g= 0; g < N_GROUP; ++g){

                // 1. compute the new-rmax: prev-rmax v/s buffer's rmax
                const float _rmax_= max(buffer.rmax[g], buffer.max(g));

                /*
                sentinel: _rmax_ == NEG_INFINITY => previous-rmax == buffer's rmax == NEG_INFINITY 
                => exp() == 0 => nothing-to-update
                */
                if (_rmax_ == NEG_INFINITY){
                    //buffer.rden[g]= 0.0f;
                    // equivalent to applying buffer.exp(g); function 'update_rovec' expects e^{inner_products}
                    memset(&buffer.numerator[g][0], 0x00, sizeof(buffer.numerator[0]));
                    //memset(&buffer.rovec[g][0]    , 0x00, sizeof(buffer.rovec[0]));
                    continue;
                }

                // 2. attenuate rden & rovec
                const float mul= std::exp(buffer.rmax[g] - _rmax_);

                // 3. update rmax
                buffer.rmax[g] = _rmax_;

                // 2.a. rden
                buffer.rden[g]*= mul;

                // 2.b. rovec
                const __m512 vmul= _mm512_set1_ps(mul);
                float * __restrict rovec= &buffer.rovec[g][0];
                #pragma GCC unroll 4
                for(uint32_t d= 0; d < DIM_HEAD; d+=16)
                    _mm512_store_ps(rovec + d, _mm512_mul_ps(vmul, _mm512_load_ps(rovec + d)));
                
                // 4. map: numerators -> exp(numerators) & update rden
                buffer.rden[g]+= buffer.exp(g);
            }
        }
    }

    template<uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void update_rovec(cptensor dst, const uint32_t group_id, const uint64_t start_Q, const uint64_t start_V, const uint64_t end_Q, const uint64_t end_V){

        // desc.: 
        static_assert(DIM_HEAD % 16 == 0, "require 16 | DIM_HEAD, as AVX512 is used");
        static_assert(DIM_HEAD == 64, "this kernel is designed for DIM_HEAD == 64");
        
        constexpr uint32_t N_GROUP= N_HEADS_Q/N_HEADS_KV;
        static_assert(N_GROUP <= 8, "this kernel was designed for N_GROUP <= 8. Violation could increase latency.");

        /*
        GEMM_NROWS_KV == 256;
        => 256 rows * 64 columns * 4 bytes per f32 = 2^{16} bytes = 64 KiB
        this cannot stay resident in the L1 cache

        Let us iterate over GEMM_NROWS_KV rows in blocks of size 64
        as 64 rows * 64 columns * 4 bytes per f32 = 2^{14} bytes = 16 KiB
        which can reside in the L1 cache
        */
        constexpr uint64_t TILE= 64;
        static_assert(GEMM_NROWS_KV % TILE == 0);

        // 0. init
        constexpr uint64_t STRIDE_V= DIM_HEAD * N_HEADS_KV;
        // compute offset to base-address of V_{group_id}[start_V:end_QV]
        float const * V= static_cast<float *>(dst->src[2]->address) + start_V * STRIDE_V + group_id * DIM_HEAD;

        // end_V_block \in (0, GEMM_NROWS_KV]
        const uint64_t end_V_block= min<uint64_t>(end_V - start_V, GEMM_NROWS_KV);
        // end_Q_block \in (0, GEMM_NROWS_Q]
        const uint64_t end_Q_block= min<uint64_t>(end_Q - start_Q, GEMM_NROWS_Q);
        
        // used to enforce causality b/w Q & V; offset_qv \in Z
        const int64_t offset_qv= static_cast<int64_t>(start_Q) + static_cast<int64_t>(g_constants->n_context) - static_cast<int64_t>(start_V);

        // iterate over V_{group_id}[start_V:end_V]
        for(uint64_t start_tile_V= 0; start_tile_V < end_V_block; start_tile_V+=TILE){
            //
            const uint64_t end_tile_V = min<uint64_t>(end_V_block, start_tile_V + TILE);
            
            /*
            causality b/w Q & V requires:
                start_Q + q >= start_V + start_tile_V
                => q >= start_V + start_tile_V - start_Q
                R.H.S = start_tile_V - offset_qv
            */
            const uint64_t start_q= max<int64_t>(0, static_cast<int64_t>(start_tile_V) - offset_qv);

            for(uint64_t q= start_q; q < end_Q_block; ++q){
                auto& buffer= buffers_gemm[q];
                /*
                1. Causality b/w Q & V requires:
                    start_Q + q >= start_V + start_tile_V
                    => v <= (start_Q - start_V) + q
                    => v <= offset_qv + q
                    => v <  offset_qv + q + 1

                2. bound-check:
                given: q \in Z^+

                start_tile_V = range(0, 256, 64)

                a. offset_qv > 0
                => end_causal_V= min(+, +)

                b. offset_qv < 0

                  offset_qv + start_q
                = offset_qv + max(0, start_tile_V - offset_qv)

                since, start_tile_V \in Z^+

                = offset_qv + start_tile_V - offset_qv
                = start_tile_V
                */
                const uint64_t end_causal_V= min<uint64_t>(offset_qv + static_cast<int64_t>(q) + 1, end_tile_V);
                    
                // 1. update rovec
                for(int d= 0; d < DIM_HEAD; d+=32){
                    
                    // a. read rovec[g][d:d+32]
                    // reserves 14 ZMMs
                    __m512 acc[N_GROUP][2];
                    #pragma GCC unroll 8
                    for(int g= 0; g < N_GROUP; ++g){
                        float const * __restrict rovec = &buffer.rovec[g][d];
                        acc[g][0]= _mm512_load_ps(rovec);
                        acc[g][1]= _mm512_load_ps(rovec+16);
                    }

                    // b. update rovec
                    for(uint64_t v= start_tile_V; v < end_causal_V; ++v){
                        // b. read value-head
                        float const * __restrict vh = V + d + v * STRIDE_V;
                        // reserves 2 ZMMs
                        const __m512 vh0= _mm512_load_ps(vh);
                        const __m512 vh1= _mm512_load_ps(vh+16);

                        // reserves 7 ZMMs; total = 23 <= 32
                        #pragma GCC unroll 8
                        for(int g= 0; g < N_GROUP; ++g){
                            const __m512 vmul= _mm512_set1_ps(buffer.numerator[g][v]);
                            acc[g][0]= _mm512_fmadd_ps(vmul, vh0, acc[g][0]);
                            acc[g][1]= _mm512_fmadd_ps(vmul, vh1, acc[g][1]);
                        }
                    }

                    // c. store rovec
                    #pragma GCC unroll 8
                    for(int g= 0; g < N_GROUP; ++g){
                        float * __restrict rovec = &buffer.rovec[g][d];

                        _mm512_store_ps(rovec   , acc[g][0]);
                        _mm512_store_ps(rovec+16, acc[g][1]);
                    }
                }
            }
        }
    }
}

namespace kernels::proxy{

    template<tensor::OP OP>
    bool parallellize(cptensor dst){
        static_assert(
            OP == tensor::OP::ADD ||
            OP == tensor::OP::MUL ||
            OP == tensor::OP::RMSNORM
        );

        if constexpr (OP == tensor::OP::RMSNORM)
            return dst->shape[1] >= THRESHOLD_ROWS;
        else
            return dst->get_ne() >= THRESHOLD_ELEMENTS;
    }

    template<tensor::OP OP, typename T1, typename T2>
    void adaptive_kernel(cptensor dst){

        // assertions
        static_assert(
            OP == tensor::OP::ADD ||
            OP == tensor::OP::MUL ||
            OP == tensor::OP::RMSNORM
        );
        static_assert(is_same_v<T1, float> || is_same_v<T1, float16_t>);
        static_assert(is_same_v<T2, float> || is_same_v<T2, float16_t>);

        // should we awaken the threads
        const bool flag= parallellize<OP>(dst);
        
        if (threadID.get() == 0){
            // Thanks Claude! each kernel must ensure that it gets a reset counter
            atomic::counter.reset();
            // awaken the threads
            if (flag)
                atomic::barrier();
        }

        // select & launch the kernel
        if constexpr (OP == tensor::OP::RMSNORM)
            rms_norm<T1>(dst);
        else
            binary_op<OP, T1, T2>(dst);

        // rest the threads
        if (threadID.get() == 0 && flag)
            atomic::barrier();
    }

    template<bool GEMM, typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, tensor::ACTIVATION ACT, bool ROPE>
    void util_mat_mul(cptensor dst, const uint64_t offset_bytes= 0){
        
        // main: initialization
        if (threadID.get() == 0){
            atomic::counter.reset();

            // for the KVCache, publish the shifted address
            dst->address= static_cast<void *>( static_cast<uint8_t *>(dst->address) + offset_bytes );

            // awaken the threads
            atomic::barrier();
        }

        // launch kernel
        if constexpr (GEMM)
            kernels::gemm<DTYPE_X, DTYPE_A, DTYPE_DST, ACT, ROPE>(dst);
        else
            kernels::gemv<DTYPE_X, DTYPE_A, DTYPE_DST, ACT, ROPE>(dst);

        // awaken the threads
        if (threadID.get() == 0){
            atomic::barrier();
            // for the KVCache, restore the address
            dst->address= static_cast<void *>( static_cast<uint8_t *>(dst->address) - offset_bytes );
        }
    }

    template<bool GEMM, typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, tensor::ACTIVATION ACT, bool ROPE>
    void mat_mul(cptensor dst){
        util_mat_mul<GEMM, DTYPE_X, DTYPE_A, DTYPE_DST, ACT, ROPE>(dst, 0);
    }

    template<bool GEMM, typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, bool ROPE>
    void generate_kv(cptensor dst){ // < integrate with mat_mul? i can add the template-parameter to mat_mul <bool KB>
        // desc: advance the pointer to the address [in the K/VCache], where the new-vector shall be stored

        // advance the pointer [in the KVCache]
        //uint8_t* base= static_cast<uint8_t *>(dst->address);
        const uint64_t offset_bytes= g_constants->n_context * dst->shape[0] * sizeof(float); // assumption: the precision of a kv vector is float32_t
        //dst->address= static_cast<void *>(base + offset);

        // mat_mul
        util_mat_mul<GEMM, DTYPE_X, DTYPE_A, DTYPE_DST, tensor::ACTIVATION::NONE, ROPE>(dst, offset_bytes);

        // restore the pointer to the begining
        //dst->address= static_cast<void *>(base);
    }

    template<bool GEMM, uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void gqa(cptensor dst){
        if constexpr (GEMM)
            proxy::gemm_gqa<DIM_HEAD, N_HEADS_Q, N_HEADS_KV>(dst);
        else
            proxy::gemv_gqa<DIM_HEAD, N_HEADS_Q, N_HEADS_KV>(dst);
    }

    template<uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void gemv_gqa(cptensor dst){

        // main: initialization
        if (threadID.get() == 0){
            atomic::counters.reset();
            flash::buffers_gemv.reset();
            // launch the threads
            atomic::barrier();
        }

        // GQA for GEMV
        kernels::flash::gqa_gemv<DIM_HEAD, N_HEADS_Q, N_HEADS_KV>(dst);
        
        // main: rest the threads
        if (threadID.get() == 0)
            atomic::barrier();
    }

    template<uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void gemm_gqa(cptensor dst){

        // main: initialization
        if (threadID.get() == 0){
            atomic::counters.reset();
            // init: launch the threads
            atomic::barrier();
        }

        // GQA for GEMV
        kernels::flash::gqa_gemm<DIM_HEAD, N_HEADS_Q, N_HEADS_KV>(dst);
        
        // main: rest the threads
        if (threadID.get() == 0)
            atomic::barrier();
    }
}