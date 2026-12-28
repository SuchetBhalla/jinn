#pragma once
#include "gguf_reader.hpp"
#include <string>
#include <array>

using namespace std;

namespace tensor{

    // supported operations
    enum struct OP{
      ADD,
      EMBED_TOKEN,  // map: (uint32_t) token -> embedding
      FLASHATTENTION,
      FLASH_GQA,    // flash grouped query attention
      FMMA,         // fused: matrix-multiply -> add
      FMMAR,        // fused: matrix-multiply -> add -> RoPE 
      MAT_MUL,
      //MAT_MUL_ROPE, // fused: matrix-multiply -> RoPE 
      MUL,
      NOOP,
      //READ_INPUT,
      RMSNORM,
      //ROPE,
      //VIEW,

      // aliases
      HADAMARD_PRODUCT= MUL,
    };

    // supported activations
    enum struct ACTIVATION{
      NONE,
      //SOFTMAX,
      SiLU,
    };

    enum struct TYPE_TENSOR{
      ATTN_K,
      ATTN_NORM,
      ATTN_OUTPUT,
      ATTN_Q,
      ATTN_V,
      FFN_DOWN,
      FFN_GATE,
      FFN_NORM,
      FFN_UP,
      OUTPUT,
      OUTPUT_NORM,
      TOKEN_EMB,
      COUNT,
    };

    struct DTYPE{

      enum VALUE : uint8_t{
        F16= 0,
        F32= 1,

        //I2= 20
        //I4= 21
        //I8= 22,
        //I16= 23,
        I32= 24,
        //I64= 23,
        
        //U8 = 30,
        //U16= 31,
        U32= 32,
        //U64= 33,
        };
      
      // members
      VALUE value;
      static constexpr uint8_t group_size= 10;
      public:

      // constructor
      DTYPE(VALUE v);

      // methods
      auto operator<=>(DTYPE const& other) const noexcept{ // "<=>" was introduced in C++20
        return value <=> other.value;
      }

      bool operator==(DTYPE const& other) const noexcept{ // C++17+ automatically generates operation!=
        return value == other.value;
      }

      static bool is_greater_than(DTYPE a, DTYPE b);
      static bool is_less_than(DTYPE a, DTYPE b);
      static DTYPE max(DTYPE a, DTYPE b);
      
      static constexpr uint8_t which_group(DTYPE dtype){
        return static_cast<uint8_t>(dtype.value) / group_size;
      }
    };

    // Used to ascertain whether the tensor \in KVCache, LLM, CGraph; sets Tensor::address
    enum struct RESIDENCY{
      K_CACHE,
      V_CACHE,
      LLM,
      CGRAPH,
      HEAP,
      VIEW,
    };

    // functions
    size_t get_size(DTYPE);

    string to_string(OP);          // map: OP           -> string
    string to_string(DTYPE);       // map: DTYPE        -> string
    string to_string(TYPE_TENSOR); // map: TYPE_TENSOR  -> string
    string to_string(ACTIVATION);  // map: ACTIVATION   -> string

    DTYPE to_dtype(gguf::GGMLRegistry::GGML_TYPE x); // map: GGMLRegistry::GGML_TYPE -> tensor::DTYPE

    string create_name(TYPE_TENSOR t, string const& type);
    string create_name(TYPE_TENSOR t, string const& type, size_t idx);

    // class
    struct Tensor{

      // static-members
      static constexpr uint32_t MAX_N_DIMS= gguf::GGUFRegistry::MAX_N_DIMS;
      static constexpr uint32_t MAX_N_SRC = gguf::GGUFRegistry::MAX_N_SRC;

      // members

      // immutable members
      const OP op;
      const DTYPE dtype;
      const RESIDENCY residency;
      Tensor const* const src[MAX_N_SRC];
      const string name;

      // mutable members
      mutable array<uint32_t, MAX_N_DIMS> shape= {1, 1, 1, 1};
      //mutable array<uint64_t, MAX_N_SRC> stride= {0, 0, 0, 0};
      mutable void *address;

      // constructors
      Tensor(const gguf::Tensor&, void* arena);
      Tensor(const OP op, vector<Tensor const*> const& source, const RESIDENCY residency, const DTYPE type, vector<uint32_t> const& shape_tensor, string const& name);

      // methods
      uint32_t get_ne(const bool pad_rows= false) const noexcept;
      uint64_t get_nbytes(const bool pad) const noexcept;
      string   get_name() const noexcept;
      string   get_type() const;
    };
}
