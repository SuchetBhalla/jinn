#include "tensor.hpp"
#include <stdfloat>
#include <string>

using namespace std;

namespace tensor{

  // DTYPE
  DTYPE::DTYPE(VALUE v) : value(v) {}

  bool DTYPE::is_less_than(DTYPE a, DTYPE b){
    /*
    desc: is a < b?

    only operations within a group are compareable. e.g., {f16, f32}
    */
    if (which_group(a) != which_group(b)){
      cerr << format("tensor:: cannot compare DTYPES from the groups: {} & {}\n", which_group(a), which_group(b));
      return false;
    }
    
    return a < b;
  }

  bool DTYPE::is_greater_than(DTYPE a, DTYPE b){
    // desc: is a > b?
    return a == b ? false : !DTYPE::is_less_than(a, b);
  }

  DTYPE DTYPE::max(DTYPE a, DTYPE b){
    return is_less_than(a, b) ? b : a;
  }

  // functions
  size_t get_size(DTYPE dtype){
    switch(dtype.value){
      case DTYPE::F32: return sizeof(float);
      case DTYPE::F16: return sizeof(float16_t);
      //case DTYPE::I32: return sizeof(int32_t);
      case DTYPE::U32: return sizeof(uint32_t);
      default: DEBUG_UNREACHABLE("tensor:: Unsupported DTYPE");
    }
  }

  DTYPE to_dtype(gguf::GGMLRegistry::GGML_TYPE x){
      switch(x){
        case gguf::GGMLRegistry::GGML_TYPE::F16: return DTYPE::F16;
        case gguf::GGMLRegistry::GGML_TYPE::F32: return DTYPE::F32;
        //case gguf::GGMLRegistry::GGML_TYPE::I32: return DTYPE::I32;
        default: DEBUG_UNREACHABLE("tensor:: unsupported conversion into DTYPE from GGMLRegistry::GGML_TYPE");
      }
    }

  string to_string(OP x){
    switch(x){
      //case OP::READ_INPUT: return "read_input";
      case OP::NOOP: return "noop";
      case OP::ADD: return "add";
      case OP::EMBED_TOKEN: return "embed_token";
      case OP::FLASH_GQA: return "flash_grouped_query_attention";
      case OP::FMMA: return "fused_mat_mul_add";
      case OP::FMMAR: return "fused_mat_mul_add_rope";
      //case OP::HADAMARD_PRODUCT: return "hadamard_product";
      case OP::MAT_MUL: return "mat_mul";
      //case OP::MAT_MUL_ROPE: return "mat_mul_rope";
      case OP::MUL: return "mul";
      case OP::RMSNORM: return "rms_norm";
      //case OP::ROPE: return "RoPE";
      //case OP::VIEW: return "view";
      default: DEBUG_UNREACHABLE("tensor:: Unsupported OP");
    }
  }

  string to_string(ACTIVATION x){
    switch(x){
      case ACTIVATION::NONE: return "None";
      case ACTIVATION::SiLU: return "SiLU";
      default: DEBUG_UNREACHABLE("tensor:: Unsupported ACTIVATION");
    }
  }

  string to_string(DTYPE dtype){
    // desc: return dtype as string
    switch(dtype.value){
      case DTYPE::F32: return "f32";
      case DTYPE::F16: return "f16";
      //case DTYPE::I32: return "i32";
      case DTYPE::U32: return "u32";
      default: DEBUG_UNREACHABLE("tensor:: Unsupported DTYPE");
    }
  }

  string to_string(TYPE_TENSOR x) {
    // desc: map: TYPE_TENSOR -> string
      switch(x){
        case(TYPE_TENSOR::ATTN_K):      return "attn_k";
        case(TYPE_TENSOR::ATTN_NORM):   return "attn_norm";
        case(TYPE_TENSOR::ATTN_OUTPUT): return "attn_output";
        case(TYPE_TENSOR::ATTN_Q):      return "attn_q";
        case(TYPE_TENSOR::ATTN_V):      return "attn_v";
        case(TYPE_TENSOR::FFN_DOWN):    return "ffn_down";
        case(TYPE_TENSOR::FFN_GATE):    return "ffn_gate";
        case(TYPE_TENSOR::FFN_NORM):    return "ffn_norm";
        case(TYPE_TENSOR::FFN_UP):      return "ffn_up";
        case(TYPE_TENSOR::OUTPUT):      return "output";
        case(TYPE_TENSOR::OUTPUT_NORM): return "output_norm";
        case(TYPE_TENSOR::TOKEN_EMB):   return "token_embd";
        default: DEBUG_UNREACHABLE("tensor:: Unsupported tensor type");
      }
  }

  string create_name(TYPE_TENSOR t, string const& type){
    // desc: create a name such as token_embed.weight
    return to_string(t) + "." + type;
  }

  string create_name(TYPE_TENSOR t, string const& type, size_t idx){
    // desc: create a name such as blk.3.attn_k.weight
    return "blk." + std::to_string(idx) + "." + to_string(t) + "." + type;
  }

  // constructors
  Tensor::Tensor(gguf::Tensor const& t, void* arena) : dtype(to_dtype(t.dtype)), residency(RESIDENCY::LLM), \
    name(move(t.name)), address(static_cast<uint8_t*>(arena) + t.offset), op(OP::NOOP), src{nullptr, nullptr, nullptr} {
    // desc: create a Tensor from an existing gguf::Tensor

    // load shape & stride
    for(int i= 0; i < MAX_N_DIMS; ++i){
      
      /*
      set shape

      We may downcast 't.shape[i]' from uin64_t to uint32_t.
      Reason: gguf::GGUFRegistry::MAX_ELEMENTS_ARRAY == 2^30
      Verified: when reading the tensors from the .gguf file with gguf::GGUFReader, this limit was validated.
      refer:
        function: GGUFReader::read_tensor
        fpath   : src/gguf_reader.cpp
      */
      shape[i]= static_cast<uint32_t>(t.shape[i]);

      // set stride
      /*
      if (i > 0)
        stride[i]= stride[i-1] * shape[i-1];
      else
        stride[0]= get_size(dtype);
      */
    }
  }

  Tensor::Tensor(const OP op, vector<Tensor const*> const& source, const RESIDENCY residency,
    const DTYPE type, vector<uint32_t> const& shape_tensor, string const& name) : \
    op(op), dtype(type), residency(residency), name(move(name)), address(nullptr), \
    src{source.size() > 0 ? source[0] : nullptr, source.size() > 1 ? source[1] : nullptr, source.size() > 2 ? source[2] : nullptr}
    {
    // desc: create a tensor

    // error checks
    // each tensor must have a source, except a noop
    if (op != OP::NOOP)
      DEBUG_ERROR_CHECK(0 < source.size() && source.size() <= MAX_N_SRC, "source.size() \\notin [1, gguf::GGUFRegistry::MAX_N_SRC]");    
    // a tensor may have atmost 4 dimensions
    DEBUG_ERROR_CHECK(shape_tensor.size() <= MAX_N_DIMS, "shape_tensor.size() > gguf::GGUFRegistry::MAX_N_DIMS");

    // set shape & stride
    for(uint32_t i= 0; i < shape_tensor.size(); ++i){
      shape[i]= shape_tensor[i];
      /*
      if (i > 0)
        stride[i] = stride[i-1] * shape[i-1];
      else
        stride[0]= get_size(dtype);
      */
    }
  };

  
  // methods
  string Tensor::get_name() const noexcept {
    // desc: returns the name of this tensor
    return name;
  }

  string Tensor::get_type() const {
    return to_string(dtype);
  }

  uint32_t Tensor::get_ne(const bool pad_rows) const noexcept {
    /*
    desc: return the # of elements in this tensor
    
    if (this tensor contains matrices && pad_rows == true), then
      i pad [additional] rows [to the tensor]; to the nearest multiple of common::GEMM_R

    we know that the max. no. of elements is constrainted to 2^30 == gguf::GGUFRegistry::MAX_ELEMENTS_ARRAY,
    hence the return-type
    */
    
    uint32_t
      ne0= shape[0],
      prod= 1;

    for(uint32_t i= 1; i < MAX_N_DIMS; ++i)
      prod*= shape[i];

    return ne0 * (shape[1] > 1 && pad_rows ? common::pad(prod, common::GEMM_R) : prod);
  }

  uint64_t Tensor::get_nbytes(const bool pad) const noexcept {
    /*
    desc: return the total # of bytes occupied by this tensor's elements.
    
    if (pad == true){
      pad additional rows [to the tensor], to the nearest multiple of common::GEMM_R      
      pad [the total # of bytes] upwards to the nearest multiple of common::MEMORY_ALIGNMENT
    }
    */
    uint64_t n_bytes= static_cast<uint64_t>(get_size(dtype)) * static_cast<uint64_t>(this->get_ne(pad)); 
    return pad ? common::pad_bytes(n_bytes) : n_bytes;
  }
}
