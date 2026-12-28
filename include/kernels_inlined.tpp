/*
This program contains kernels which would be beneficial "inline"
such as: activation functions, load-or-store data
*/
namespace kernels{

    template<typename T>
    inline __attribute__((always_inline))
    __m256 load_8xf32(T const * src){
        // desc: load 8 32 or 16 bit floats from src, as 32 bit floats
        if constexpr (is_same_v<T, float16_t>)
            return load_8xf16(src);
        else if constexpr (is_same_v<T, float>)
            return _mm256_load_ps(src);
        else
            static_assert(sizeof(T) == 0, "unsupported template-type parameter");
    }

    template<typename T>
    inline __attribute__((always_inline))
    __m512 load_16xf32(T const * __restrict src){
        // desc: load 16 {f32, f16} numbers from src, as f32
        if constexpr (is_same_v<T, float16_t>)
            return load_16xf16(src);
        else if constexpr (is_same_v<T, float>)
            return _mm512_load_ps(src);
        else
            static_assert(sizeof(T) == 0, "unsupported template-type parameter");
    }

    template<typename T>
    inline __attribute__((always_inline))
    void store_16xf32(void* dst, __m512 f32){
        // desc: store 16 f32 numbers as {f32, f16} at dst
         if constexpr (is_same_v<T, float16_t>)
            store_16xf32_as_f16(dst, f32);
        else if constexpr (is_same_v<T, float>)
            _mm512_store_ps(dst, f32);
        else
            static_assert(sizeof(T) == 0, "unsupported template-type parameter");
    }

    template<typename VECTOR_REGISTER_F32, tensor::ACTIVATION ACT>
    inline __attribute__((always_inline))
    VECTOR_REGISTER_F32 apply(VECTOR_REGISTER_F32 v){

        static_assert(64 == sizeof(VECTOR_REGISTER_F32) || 32 == sizeof(VECTOR_REGISTER_F32), "required VECTOR_REGISTER_F32 \\in {__m512, __m256}");

        if constexpr (tensor::ACTIVATION::NONE == ACT)
            return v;
        else if constexpr (tensor::ACTIVATION::SiLU == ACT)
            return silu_ps(v);
        else
            static_assert(sizeof(ACT) == 0, "unsupported activation");
    }
}