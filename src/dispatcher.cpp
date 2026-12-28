#include "dispatcher.hpp"

namespace dispatcher{

    // aliases
    constexpr auto f16= tensor::DTYPE::F16;
    constexpr auto f32= tensor::DTYPE::F32;

    constexpr auto gemv= MatMulVariant::GEMV;
    constexpr auto gemm= MatMulVariant::GEMM;

    constexpr auto no_activation= tensor::ACTIVATION::NONE;
    constexpr auto SiLU  = tensor::ACTIVATION::SiLU;

    constexpr auto KorV= ResidentInKVCache::TRUE;

    // constructor
    MatMulVariant::MatMulVariant(VALUE v) : value(v) {}

    // maps
    // 1. unary operations
    static const map<UnaryOp, kernels::Kernel> map_unary_kernels= {
        // RMSNorm
        {{tensor::OP::RMSNORM, f16}, kernels::proxy::adaptive_kernel<tensor::OP::RMSNORM, float16_t>},
    };

    // 2. binary operations
    static const map<BinaryOp, kernels::Kernel> map_binary_kernels= {
        // add
        {{tensor::OP::ADD, f16, f16}, kernels::proxy::adaptive_kernel< tensor::OP::ADD, float16_t, float16_t>},
        {{tensor::OP::ADD, f16, f32}, kernels::proxy::adaptive_kernel< tensor::OP::ADD, float16_t>},
        {{tensor::OP::ADD, f32, f32}, kernels::proxy::adaptive_kernel< tensor::OP::ADD, float>},

        // mul
        {{tensor::OP::MUL, f16, f16}, kernels::proxy::adaptive_kernel< tensor::OP::MUL, float16_t, float16_t>},
        {{tensor::OP::MUL, f16, f32}, kernels::proxy::adaptive_kernel< tensor::OP::MUL, float16_t>},
        {{tensor::OP::MUL, f32, f32}, kernels::proxy::adaptive_kernel< tensor::OP::MUL, float>},

        // embed, i.e., map: Z^+ -> R^d where d \in Z^{++}
        {{tensor::OP::EMBED_TOKEN, tensor::DTYPE::U32, f16}, kernels::embed_token<float16_t>},

        /*
        mat_mul
        
        template arguments: (bool GEMM, typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, tensor::ACTIVATION ACT= tensor::ACTIVATION::NONE, bool ROPE= false)
        */
        // - gemv
        {{tensor::OP::MAT_MUL, f32, f16, gemv},       kernels::proxy::mat_mul<false, float, float16_t, float>},
        {{tensor::OP::MAT_MUL, f32, f16, gemv, SiLU}, kernels::proxy::mat_mul<false, float, float16_t, float, SiLU>},
        // - gemm
        {{tensor::OP::MAT_MUL, f32, f16, gemm},       kernels::proxy::mat_mul<true , float, float16_t, float>},
        {{tensor::OP::MAT_MUL, f32, f16, gemm, SiLU}, kernels::proxy::mat_mul<true , float, float16_t, float, SiLU>},
    };

    // 3. ternary operations
    static const map<TernaryOp, kernels::Kernel> map_ternary_kernels= {
        /*
        fused_mat_mul
        
        template arguments: (bool GEMM, typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, tensor::ACTIVATION ACT= tensor::ACTIVATION::NONE, bool ROPE= false)
        */
        // - gemv
        {{tensor::OP::FMMA,  f32, f16, f16, gemv}, kernels::proxy::mat_mul<false, float, float16_t, float16_t>},
        {{tensor::OP::FMMA,  f32, f16, f32, gemv}, kernels::proxy::mat_mul<false, float, float16_t, float>},
        {{tensor::OP::FMMAR, f32, f16, f32, gemv}, kernels::proxy::mat_mul<false, float, float16_t, float    , no_activation, true>}, // q_rope
        // - gemm
        {{tensor::OP::FMMA,  f32, f16, f16, gemm}, kernels::proxy::mat_mul<true , float, float16_t, float16_t>},
        {{tensor::OP::FMMA,  f32, f16, f32, gemm}, kernels::proxy::mat_mul<true , float, float16_t, float    >},
        {{tensor::OP::FMMAR, f32, f16, f32, gemm}, kernels::proxy::mat_mul<true , float, float16_t, float    , no_activation, true>}, // Q_rope
        
        /*
        gqa

        template arguments: (bool GEMM, uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV)
        */
        {{tensor::OP::FLASH_GQA,  f32, f32, f32, gemv}, kernels::proxy::gqa<false, 64, 14, 2>},
        {{tensor::OP::FLASH_GQA,  f32, f32, f32, gemm}, kernels::proxy::gqa<true , 64, 14, 2>},

        /*
        fused_mat_mul for KV
        
        template arguments: (bool GEMM, typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, bool ROPE)
        */
        // - gemv
        {{tensor::OP::FMMAR,  f32, f16, f32, gemv, no_activation, KorV}, kernels::proxy::generate_kv<false, float, float16_t, float, true>},  // k_rope
        {{tensor::OP::FMMA ,  f32, f16, f32, gemv, no_activation, KorV}, kernels::proxy::generate_kv<false, float, float16_t, float, false>}, // v
        // - gemm
        {{tensor::OP::FMMAR,  f32, f16, f32, gemm, no_activation, KorV}, kernels::proxy::generate_kv<true , float, float16_t, float, true>},  // K_rope
        {{tensor::OP::FMMA ,  f32, f16, f32, gemm, no_activation, KorV}, kernels::proxy::generate_kv<true , float, float16_t, float, false>}, // V
    };

    // sets
    // 1
    static const set<tensor::OP> adaptive_kernels= {
        tensor::OP::ADD,
        tensor::OP::MUL,
        tensor::OP::RMSNORM,
    };

    // 2. read-only; thus multi-threading is not required
    static const set<tensor::OP> read_only= { tensor::OP::EMBED_TOKEN };
    
    // 3
    static const set<tensor::RESIDENCY> in_KVCache= {tensor::RESIDENCY::K_CACHE, tensor::RESIDENCY::V_CACHE};

    // function's definition
    kernels::Kernel find(const tensor::OP op, vector<kernels::cptensor> const& src, span<const uint32_t> tensor_shape, const tensor::ACTIVATION act, const tensor::RESIDENCY residency){
        // desc: map the input arguments to a kernel

        // 0. special-case: NOOP; thus a kernel is not required
        switch(op){
            case tensor::OP::NOOP:
            //case tensor::OP::VIEW:
            return nullptr;
        }

        // 1. init
        // 1.a. which variant of the Kernel i.e., {GEMV, GEMM, ADAPTIVE}
        const bool is_adaptive = adaptive_kernels.find(op) != adaptive_kernels.end();
        const bool is_read_only= read_only.find(op) != read_only.end();
        const bool is_matrix   = tensor_shape[1] > 1;

        const MatMulVariant variant= (is_adaptive || is_read_only) ? MatMulVariant::ADAPTIVE : (is_matrix ? gemm : gemv);

        // 1.b. 
        const ResidentInKVCache is_KV= in_KVCache.find(residency) != in_KVCache.end() ? ResidentInKVCache::TRUE : ResidentInKVCache::FALSE;

        // 2. ascertain the Kernel

        kernels::Kernel ptr= nullptr;

        switch(src.size()){
            case 1: { // unary op
                const auto it= map_unary_kernels.find({op, src[0]->dtype, variant, act, is_KV});
                ptr= it != map_unary_kernels.end() ? it->second : nullptr;
                break;
            }
            case 2: { // binary op
                const auto it= map_binary_kernels.find({op, src[0]->dtype, src[1]->dtype, variant, act, is_KV});
                ptr= it != map_binary_kernels.end() ? it->second : nullptr;
                break;
            }
            case 3: { // ternary op
                const auto it= map_ternary_kernels.find({op, src[0]->dtype, src[1]->dtype, src[2]->dtype, variant, act, is_KV});
                ptr= it != map_ternary_kernels.end() ? it->second : nullptr;
                break;
            }
            default:
                DEBUG_UNREACHABLE(format("dispatcher:: unexpected no. of src-tensors: src.size() == {}", src.size()) );
        }

        // error-check
        if (ptr == nullptr){
            // create error-message 
            string info_tensor= "dispatcher:: kernel yet to be defined for this operation";
            info_tensor += format("\ndispatcher:: op {}, ip:", tensor::to_string(op));
            for(int64_t i= 0; i < src.size(); ++i)
                info_tensor += format(" dtype_{}: {}, ", i , tensor::to_string(src[i]->dtype));
            if (act != no_activation)
                info_tensor += format(", activation: {}", tensor::to_string(act));
            info_tensor +=  format(", variant: {}", variant.to_string());
            if (in_KVCache.find(residency) != in_KVCache.end())
                info_tensor += format(", resides in KV_Cache.\n");
            
            // abort
            DEBUG_UNREACHABLE(info_tensor);
        }

        return ptr;
    }
}