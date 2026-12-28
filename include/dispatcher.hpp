#pragma once
#include "kernels.hpp"
#include <set>

using namespace std;

namespace dispatcher{

    enum struct ResidentInKVCache{
        FALSE,
        TRUE,
    };

    struct MatMulVariant{
        // namespace
        enum VALUE {
            ADAPTIVE,
            GEMV,
            GEMM,
        };

        // member
        VALUE value;

        // methods
        MatMulVariant(VALUE);

        auto operator<=>(MatMulVariant const& other){ // "<=>" was introduced in C++20
            return value <=> other.value;
        }

        bool operator==(MatMulVariant const& other){ // C++17+ automatically generates operation!=
            return value == other.value;
        }

        string to_string() const {
            switch(value){
                case MatMulVariant::ADAPTIVE:
                    return "adaptive";
                case MatMulVariant::GEMV:
                    return "GEMV";
                case MatMulVariant::GEMM:
                    return "GEMM";
                default:
                    DEBUG_LOG("dispatcher:: unsupported MatMulVariant");
                    return "unsupported MatMulVariant";
            };
        }
    };

    // map: UnaryOp -> kernel
    struct UnaryOp{
      tensor::OP op;
      tensor::DTYPE src;
      MatMulVariant var{MatMulVariant::ADAPTIVE};
      tensor::ACTIVATION act{tensor::ACTIVATION::NONE};
      ResidentInKVCache res{ResidentInKVCache::FALSE};

      auto operator<=>(UnaryOp const& other) const noexcept{
        return tie(      op,       src.value,       var.value,       act, res) <=>
               tie(other.op, other.src.value, other.var.value, other.act, res);
      }
    };

    // map: BinaryOp -> kernel
    struct BinaryOp{
      tensor::OP op;
      tensor::DTYPE src1, src2;
      MatMulVariant var{MatMulVariant::ADAPTIVE};
      tensor::ACTIVATION act{tensor::ACTIVATION::NONE};
      ResidentInKVCache res{ResidentInKVCache::FALSE};

      auto operator<=>(BinaryOp const& other) const noexcept{
        return tie(      op,       src1.value,       src2.value,       var.value,       act,       res) <=>
               tie(other.op, other.src1.value, other.src2.value, other.var.value, other.act, other.res);
      }
    };
    
    struct TernaryOp{
      tensor::OP op;
      tensor::DTYPE src1, src2, src3;
      MatMulVariant var{MatMulVariant::ADAPTIVE};
      tensor::ACTIVATION act{tensor::ACTIVATION::NONE};
      ResidentInKVCache res{ResidentInKVCache::FALSE};

      auto operator<=>(TernaryOp const& other) const noexcept{
        return tie(      op,       src1.value,       src2.value,       src3.value,       var.value,       act,       res) <=>
               tie(other.op, other.src1.value, other.src2.value, other.src3.value, other.var.value, other.act, other.res);
      }
    };
        
    kernels::Kernel find(const tensor::OP op, vector<kernels::cptensor> const& src, span<const uint32_t> tensor_shape, const tensor::ACTIVATION act, const tensor::RESIDENCY residency);
}