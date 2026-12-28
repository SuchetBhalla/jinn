/*
This program contains kernels which would be beneficial "inline"
such as: activation functions, load-or-store data 
*/

namespace kernels{

    inline __attribute__((always_inline))
  __m512 load_16xf16(float16_t const * src){
    // desc: read 16 f16 numbers [i.e., a block of 256 bits] from src, convert to f32, return the block.

    // read 256 bits
    __m256i f16= _mm256_load_si256(reinterpret_cast<__m256i const *>(src));
    // convert f16 -> f32
    return _mm512_cvtph_ps(f16);
  }

  inline __attribute__((always_inline))
  __m256 load_8xf16(float16_t const * src){
    // desc: read 8 f16 numbers [i.e., a block of 128 bits] from src, convert to f32, return the block.

    // read 128 bits
    __m128i f16= _mm_load_si128(reinterpret_cast<__m128i const *>(src));
    // convert f16 -> f32
    return _mm256_cvtph_ps(f16);
  }

  inline __attribute__((always_inline))
  void store_16xf32_as_f16(void* dst, __m512 f32){
    // desc: convert 16 f32 numbers into 16 f16 numbers (i.e., 512 -> 256 bits) & store
    __m256i f16= _mm512_cvtps_ph(f32, (_MM_FROUND_TO_NEAREST_INT |_MM_FROUND_NO_EXC));
    _mm256_store_si256(static_cast<__m256i *>(dst), f16);
  }

  inline __attribute__((always_inline))
  void store_8xf32_as_f16(void* dst, __m256 f32){
    // desc: convert 8 f32 numbers into 8 f16 numbers (i.e., 256 -> 128 bits) & store
    __m128i f16= _mm256_cvtps_ph(f32, _MM_FROUND_TO_NEAREST_INT);
    _mm_store_si128(static_cast<__m128i *>(dst), f16);
  }

  // b.
  inline __attribute__((always_inline))
  __m512 pack_2x256ps_into_1x512ps(__m256 lo, __m256 hi){
    return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
  }

    // activation functions
  inline __attribute__((always_inline))
  __m256 exp_ps(__m256 x){
    /*
    desc: computes e^x.

    refer: /docs/activations
    */

    /*
    u= x * \log_2{e} 
    since, e^x == 2^{x * \log_2{e}}
    */
    __m256 u = _mm256_mul_ps(x, _mm256_set1_ps(F32_LOG2E));

    /*
    1. create a mask to detect: x[i] < THRESHOLD \forall i \in [0, 7]
    
    eventually set exp(x[i]) == 0.0f, where mask[i] == 1

    2. selecting a threshold:
    denormals are numbers < 2^{-126}

    e^x < 2^{-126}

    x * log_2(e) < -126
    => x < -126 * log_e(2)
      == np.float32(-87.33655)
      == np.float64(-87.3365447505531)
    */
    __mmask8 mask_1= _mm256_cmp_ps_mask(u, _mm256_set1_ps(-126.0f), _CMP_NGE_UQ);
    u= _mm256_mask_mov_ps(u, mask_1, _mm256_setzero_ps());

    /*
    clamp v (\in R) to [-127.0, 128.0] 
      - this ensures int(v) \in [-127, 128]
    */
    __m256 v = _mm256_min_ps(u, _mm256_set1_ps(127.0f));

    /*
    integer part: 2^int(v)
    int(v) =  floor(v), when v > 0
               ceil(v), otherwise
    */
    __m256i i= _mm256_cvttps_epi32(v);
    // 2^{i + 127}
    __m256 part_1= _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(i, _mm256_set1_epi32(127)), 23));

    // fractional part: 2^{v-int(v)}
    __m256 f= _mm256_sub_ps(v, _mm256_cvtepi32_ps(i));

    /*
    bool mask = f < 0;
    float f1  = mask ? f + 1 : f;
    thus f1 \in (0, 1); though f \in (-1, +1)
    
    Q. Why?
    Ans. because I [used Sollya which] computed the polynomial-coefficients for the domain [0, 1]
    */
    __mmask8 mask_2= _mm256_cmp_ps_mask(f, _mm256_setzero_ps(), _CMP_LT_OQ);
    __m256       f1= _mm256_mask_add_ps(f, mask_2, f, _mm256_set1_ps(1.0f)); 

    // using Horner's method
    __m256 part_2=
      _mm256_fmadd_ps(f1,
        _mm256_fmadd_ps(f1,
          _mm256_fmadd_ps(f1,
            _mm256_fmadd_ps(f1,
              _mm256_fmadd_ps(f1,
                _mm256_fmadd_ps(f1,
                  _mm256_set1_ps(F32_EXP_C5), _mm256_set1_ps(F32_EXP_C4)),
                _mm256_set1_ps(F32_EXP_C3)),
              _mm256_set1_ps(F32_EXP_C2)),
            _mm256_set1_ps(F32_EXP_C1)),
          _mm256_set1_ps(F32_EXP_C0)),
      _mm256_set1_ps(1.0f));

      // 2^i * 2^f_new
      __m256 exp= _mm256_mul_ps(part_1, part_2);

      // e^x = 2^i * 2^f
      exp= _mm256_mask_mul_ps(exp, mask_2, exp, _mm256_set1_ps(0.5f));
      
      // set: exp[i] = 0.0f, where mask_1[i] == 0 \forall i \in [0, 7]
      return _mm256_mask_mov_ps(exp, mask_1, _mm256_setzero_ps());
  }

  inline __attribute__((always_inline))
  __m512 exp_ps(__m512 x){
    /*
    desc: computes e^x.

    refer: /docs/activations
    */

    /*
    u= x * \log_2{e} 
    since, e^x == 2^{x * \log_2{e}}
    */
    __m512 u = _mm512_mul_ps(x, _mm512_set1_ps(F32_LOG2E));

    /*
    1. create a mask to detect: x[i] < THRESHOLD \forall i \in [0, 7]
    
    eventually set exp(x[i]) == 0.0f, where mask[i] == 1

    2. selecting a threshold:
    denormals are numbers < 2^{-126}

    e^x < 2^{-126}

    x * log_2(e) < -126
    => x < -126 * log_e(2)
      == np.float32(-87.33655)
      == np.float64(-87.3365447505531)
    */
    __mmask16 mask_1= _mm512_cmp_ps_mask(u, _mm512_set1_ps(-126.0f), _CMP_NGE_UQ);
    u= _mm512_mask_mov_ps(u, mask_1, _mm512_setzero_ps());

    /*
    clamp v (\in R) to [-127, 128] 
      - this ensures int(v) \in [-127, 128]
    */
    __m512 v = _mm512_min_ps(u, _mm512_set1_ps(127.0f));

    /*
    integer part: 2^int(v)
    int(v) =  floor(v), when v > 0
               ceil(v), otherwise
    */
    __m512i i= _mm512_cvttps_epi32(v);

    // 2^{i + 127}
    __m512 part_1= _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(i, _mm512_set1_epi32(127)), 23));

    // fractional part: 2^{v-int(v)}
    __m512 f= _mm512_sub_ps(v, _mm512_cvtepi32_ps(i));

    /*
    bool mask = f < 0;
    float f1  = mask ? f + 1 : f;
    thus f1 \in (0, 1); though f \in (-1, +1)
    
    Q. Why?
    Ans. because I [used Sollya which] computed the polynomial-coefficients for the domain [0, 1]
    */
    __mmask16 mask_2= _mm512_cmp_ps_mask(f, _mm512_setzero_ps(), _CMP_LT_OQ);
    __m512      f1= _mm512_mask_add_ps(f, mask_2, f, _mm512_set1_ps(1.0f));

    // using Horner's method
    __m512 part_2=
      _mm512_fmadd_ps(f1,
        _mm512_fmadd_ps(f1,
          _mm512_fmadd_ps(f1,
            _mm512_fmadd_ps(f1,
              _mm512_fmadd_ps(f1,
                _mm512_fmadd_ps(f1,
                  _mm512_set1_ps(F32_EXP_C5), _mm512_set1_ps(F32_EXP_C4)),
                _mm512_set1_ps(F32_EXP_C3)),
              _mm512_set1_ps(F32_EXP_C2)),
            _mm512_set1_ps(F32_EXP_C1)),
          _mm512_set1_ps(F32_EXP_C0)),
      _mm512_set1_ps(1.0f));

      // 2^i * 2^f_new
      __m512 exp= _mm512_mul_ps(part_1, part_2);

      // e^x = 2^i * 2^f
      exp= _mm512_mask_mul_ps(exp, mask_2, exp, _mm512_set1_ps(0.5f));

      // set: exp[i] = 0.0f, where mask_1[i] == 0 \forall i \in [0, 7]
      return _mm512_mask_mov_ps(exp, mask_1, _mm512_setzero_ps());
  }

  inline __attribute__((always_inline))
  __m256 sigmoid_ps(__m256 x){
    // desc: 1/(1 + e^{-x})

    // -x; flipping the sign-bit to negate x
    __m256i sign = _mm256_set1_epi32(static_cast<int>(0x80000000));
    __m256  neg_x= _mm256_castsi256_ps(_mm256_xor_si256(sign, _mm256_castps_si256(x)));
    // 1 + e^{-x}
    __m256 den= _mm256_add_ps(_mm256_set1_ps(1.0f), exp_ps(neg_x));
    return _mm256_div_ps(_mm256_set1_ps(1.0f), den); //_mm256_rcp14_ps(den);
  }

  inline __attribute__((always_inline))
  __m512 sigmoid_ps(__m512 x){
    // desc: 1/(1 + e^{-x})

    // -x; flipping the sign-bit to negate x
    __m512i sign = _mm512_set1_epi32(static_cast<int>(0x80000000));
    __m512  neg_x= _mm512_castsi512_ps(_mm512_xor_si512(sign, _mm512_castps_si512(x)));
    // 1 + e^{-x}
    __m512 den= _mm512_add_ps(_mm512_set1_ps(1.0f), exp_ps(neg_x));
    return _mm512_div_ps(_mm512_set1_ps(1.0f), den); //_mm512_rcp14_ps(den);
  }

  inline __attribute__((always_inline))
  __m256 silu_ps(__m256 x){
    /*
    desc: Sigmoid Linear Unit
    refer: https://docs.pytorch.org/docs/2.14/generated/torch.nn.SiLU.html
    */
    return _mm256_mul_ps(x, sigmoid_ps(x));
  }

  inline __attribute__((always_inline))
  __m512 silu_ps(__m512 x){
    /*
    desc: Sigmoid Linear Unit
    refer: https://docs.pytorch.org/docs/2.14/generated/torch.nn.SiLU.html
    */
    return _mm512_mul_ps(x, sigmoid_ps(x));
  }
}