/*
The math-operations shall not contain any assertions, and not throw any error.
The suitability of an operation be determined when creating the tensor
*/
#pragma once
#include "architecture.hpp"
#include <immintrin.h>
#include <pmmintrin.h>
#include <xmmintrin.h>
#include "kvcache.hpp"
#include "tensor.hpp"
#include <algorithm>
#include <concepts>
#include <optional>
#include <stdfloat>
#include <barrier>
#include <utility>
#include <atomic>
#include <memory>
#include <cmath>
#include <tuple>
#include <bit>


using namespace std;

namespace kernels{
  // aliases
  using cptensor = tensor::Tensor const*;
  using Kernel   = void(*)(cptensor); // signature of all kernels
  using row_block= optional<pair<uint64_t, uint64_t>>;

  // global constants & variables
  // "inline" ensures ODR; since this is a header-file, importing it x times would create x copies; "inline" causes the linker to merge the definitions
  constexpr uint32_t N_THREADS= common::N_THREADS;

  class ThreadID{
    
    uint32_t id{0};
    public:

    // functions
    inline void set(uint32_t tid){
      id= tid;
      //DEBUG_LOG(format("kernels:: Hello! from thread # {}.", id));
    }

    inline uint32_t get(){
      return id;
    }
  };

  inline thread_local ThreadID threadID;
}

namespace kernels::atomic{

  // global-constants
  constexpr uint32_t N_ATOMIC_COUNTERS= 2;

  // class declarations
  struct alignas(common::MEMORY_ALIGNMENT) Counter{
    /*
    desc: enables dynamic-distribution of work amongst threads
    by aligning & padding each instance, i expect to occupy a cache-line & prevent "false sharing"
    */

    std::atomic<uint64_t> value{0}; // default-initialized to zero
    char padding[common::MEMORY_ALIGNMENT - sizeof(std::atomic<uint64_t>)]; // to ensure the instance occupies 1 cache line; to prevent false sharing

    row_block get_range(uint32_t BLOCK_SIZE, uint32_t total_rows);
    void reset();
  };

  struct Counters{
    array<Counter, N_ATOMIC_COUNTERS> counters;

    row_block get_range(uint32_t idx, uint32_t BLOCK_SIZE, uint32_t total_rows);
    void reset();
  };

  // functions
  void bind_to_sync_barrier(std::barrier<>& sync_barrier);
  void barrier();

  // global-variables
  inline Counter  counter;
  inline Counters counters;
  inline thread_local std::barrier<>* p_sync_barrier{nullptr};
}

namespace kernels::flash{
  // global-constants
  constexpr uint32_t     MAX_N_GROUP = 8;
  constexpr uint32_t QWEN2P5_N_GROUP = 7;
  constexpr uint32_t QWEN2P5_DIM_HEAD= 64;
  
  constexpr uint32_t GEMV_NROWS= 256;
  static_assert(GEMV_NROWS % 16 == 0 && GEMV_NROWS <= 1625, "For the first comdition: because single-precision AVX512 intrinsics operate on 16 f32 numbers. For the 2nd, refer: section: GEMV in fpath: docs/flash_gqa.md");

  constexpr uint32_t GEMM_NROWS_Q = 64;
  constexpr uint32_t GEMM_NROWS_KV= 256; // {64, 256} retains the {kblock, vblock} in {L1, L2} cache, respectively
  static_assert(GEMM_NROWS_Q % 16 == 0 && GEMM_NROWS_KV % 16 == 0, "because single-precision AVX512 intrinsics operate on 16 f32 numbers");
  static_assert(910 * GEMM_NROWS_Q + 64 * GEMM_NROWS_KV +  7 * GEMM_NROWS_Q * GEMM_NROWS_KV <= 5 * (1 << 16), "Selected configuration will not fit sub-matrices (aka tiles or blocks) into the L2 cache.");

  // class declarations
  template<uint32_t N_GROUP, uint32_t DIM_HEAD, uint32_t N_KBLOCK>
    struct Buffer;
  
  template<uint32_t N_GROUP, uint32_t DIM_HEAD, uint32_t N_KBLOCK, uint32_t N_BUFFERS>
    struct Buffers;

  template<uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void gqa_gemv(cptensor dst);

  template<uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void gemm_gqa(cptensor dst);

  template<uint32_t DIM_HEAD, uint32_t  N_HEADS_Q, uint32_t N_HEADS_KV, uint32_t RM, uint32_t RN>
    void gemm_with_causal_mask(cptensor dst, const uint32_t group_id, const uint64_t start_Q, const uint64_t start_K);

  template<uint32_t DIM_HEAD, uint32_t N_GROUP>
    void update_rvariables(const uint32_t);

  template<uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void update_rovec(cptensor dst, const uint32_t group_id, const uint64_t start_Q_block, const uint64_t start_V_block, const uint64_t end_Q_block, const uint64_t end_V_block);
}

namespace kernels{
 
  // global constants
  constexpr float NEG_INFINITY= -INFINITY;
  
  // to perform e^x
  constexpr float F32_LOG2E = 1.44269502162933349609375f;
  constexpr float F32_EXP_C0= 0.693147182464599609375f;
  constexpr float F32_EXP_C1= 0.240226924419403076171875f;
  constexpr float F32_EXP_C2= 5.54977990686893463134765625e-2f;
  constexpr float F32_EXP_C3= 9.6477605402469635009765625e-3f;
  constexpr float F32_EXP_C4= 1.27395358867943286895751953125e-3f;
  constexpr float F32_EXP_C5= 2.06366486963815987110137939453125e-4f;

  /*
  gemv: y = A \cdot x + b

  with GEMV_NROWS_ILP == 8,
  8 rows of 'A' are processed parallely [via ILP] to compute 8 inner-products with 'x', which provides an 8x reduction in reading 'x'
  
  if      y is f32, 8 numbers occupy 256 bits == 0.5  cache line
  else if y is f16, 8 numbers occupy 128 bits == 0.25 cache line

  we require 32 | GEMV_NROWS_TILE, so that >= 1 cache-line is written to by 1 thread.
  */
  constexpr uint32_t GEMV_NROWS_ILP  = 8;   // # of rows which are computed parallely (via ILP)
  constexpr uint32_t GEMV_NROWS_TILE = 64;  // # of rows which compose a tile
  constexpr uint32_t GEMV_NROWS      = 256; // # of rows distributed amongst the threads

  // gemm
  constexpr uint32_t GEMM_NROWS_BLOCK= 256;

  constexpr uint32_t GEMM_RM= common::GEMM_R;
  constexpr uint32_t GEMM_RN= common::GEMM_R;
  
  static_assert(GEMM_RM + GEMM_RN + GEMM_RM * GEMM_RN <= 32);
  static_assert(GEMM_RM <= 4 && GEMM_RN <= 5);

  static_assert(GEMM_RN != 5 || GEMM_NROWS_BLOCK % 160 == 0, "since GEMM_RN == 5, it is required that GEMM_NROWS_BLOCK % 160 == 0. refer: docs/gemm.md");
  
  static_assert(GEMM_NROWS_BLOCK <= 365, "to retain the matrices within the L2 cache. refer: fpath docs/gemm.md");
  static_assert(GEMM_NROWS_BLOCK % 16 == 0, "refer: #3 in docs/lessons.md. Proposed-solution: segregate GEMM_NROWS_BLOCKs into 2, for X & A in: X \\cdot A, as \\exists the constraint that 16 | block-size of A; view the aforementioned reference");
  //static_assert(GEMM_NROWS_BLOCK % 64 == 0, "Claude: In fused_bias_transform_store, RoPE walks data[r][h] with h relative to the block's first column. That is only correct if GEMM_NROWS_BLOCK % 64 == 0.");

  /*
  For [adaptive-]kernels: add, mul, rmsNorm.

  Threshold (on the # of elements) beyond which:
    1. binary-operations [such as addition & multiplication] use multi-threading
    2. RMS Normalization uses multi-threading

  comment: these numbers were arbitrary chosen. Thus must be atuned to the hardware; through empirical results.
  */
  constexpr uint32_t THRESHOLD_ELEMENTS= 1 << 15;
  constexpr uint32_t THRESHOLD_ROWS    = 64;

  // class declarations
  struct Buffer{
    /*
    desc: enables GEMM, via multi-threading & tiling [i.e., operating on sub-matrices],
    e.g.,

      Y = X \cdot A + B
      
      let, n = GEMM_NROWS_BLOCK

      Y[i:i+n][:] = X[i:i+n][:] \cdot A[i:i+n][:] + B[i:i+n][:]

    context:
      let, n = GEMM_NROWS_BLOCK

      it is used to conclude GEMM:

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

    /*
    1. dtype == float, causes operations to be performed in high-precision, even if the output must be stored in f16
    - additional benefit,  64 | each array's base-address. this enables aligned AVX512 intrinsics
    2. currently, i assert 16 | GEMM_NROWS_BLOCK, so the call to padd is a noop.
    3. info: 
        Q. Why did i create arrays within an instance, rather store vectors (where each vector contains a pointer to [memory on] the heap)?
        Ans. To reduce the # of jumps from 2 to 1.
    */
    alignas(common::MEMORY_ALIGNMENT) std::array<std::array<float, common::pad(GEMM_NROWS_BLOCK, 16)>, GEMM_RM> data;

    auto& operator[](size_t i){
      return data[i];
    }

    auto const& operator[](size_t i) const {
      return data[i];
    }

    template<typename T, tensor::ACTIVATION ACT, bool ROPE>
      void fused_bias_transform_store(cptensor dst, const uint64_t offset_row, const uint64_t offset_column, const uint64_t buffer_usage);
  };

  struct GlobalConstants{
    
    const float layer_norm_rms_epsilon;

    const uint32_t
      context_length,
      dim_head,
      half_dim_head,
      n_heads,
      n_kv_heads;

    uint32_t const& n_context;

    const uint64_t n_transcendentals;

    /*
    variables prefixed with "tmp_" [are internal-variables which] enable initialization-of-members during construction,
    but may be invalid, when accessed directly; which is the required behaviour.
    */
    const vector<double> tmp_theta_i;
    std::array<common::aligned_ptr, 2> tmp_sinusoids;

    const common::aligned_ptr cos_t, sin_t;

    GlobalConstants(arch::Metadata const& metadata, uint32_t const& n_context);
    
    void print();    
    std::array<common::aligned_ptr, 2> create_sinusoids();
    vector<double> create_theta(arch::Metadata const& metadata);
    static void initialize(arch::Metadata const& metadata, uint32_t const& n_context);
  };

  // class definitions
  template<uint32_t N>
  struct Nxf32{
    // desc.: to create an array of ZMM registers
    __m512 data[N];

    __m512& operator[](size_t i){
      return data[i];
    }

    __m512 const& operator[](size_t i) const {
      return data[i];
    }

    void reset(){
      // desc: set each ZMM to 0.0f
      for(int i= 0; i < N; ++i)
        data[i]= _mm512_setzero_ps();
    }
  };

  // global variables
  inline thread_local Buffer buffer_gemm;
  inline unique_ptr<const GlobalConstants> g_constants; // global declaration; hold constants stated in the .gguf file for the selected-model

  // function declarations
  void discard_denormals();
  void setup(uint32_t tid, barrier<>& sync_barrier);
  void initialize(arch::Metadata const& metadata, uint32_t const& n_context);
  
  // unary operations
  // a.
  template<typename T>
    void embed_token(cptensor dst);

  template<typename T>
    void rms_norm(cptensor dst);

  // b. transformations
  Nxf32<4> rope_64xf32(Nxf32<4> const& x, const uint64_t position_token);
  Nxf32<4> rope_64xf32_neox(Nxf32<4> const& x, const uint64_t position_token);

  // binary operations
  template<tensor::OP OP, typename T1, typename T2 = float>
    void binary_op(cptensor dst);

  //void add_f16_f32(cptensor dst);
  //void mul_f16_f32(cptensor dst);

  __m128 hsum_ps(const __m512 a0, const  __m512 a1, const  __m512 a2, const  __m512 a3);
  __m256 hsum_ps(const __m512 a0, const  __m512 a1, const  __m512 a2, const  __m512 a3, const  __m512 a4, const  __m512 a5, const  __m512 a6, const  __m512 a7);
  __m256 hsum_ps(Nxf32<8> const& acc);
  
  template<typename DTYPE_X, typename DTYPE_A, typename DTYPE_B, tensor::ACTIVATION ACT>
    __m256 micro_gemv(
        DTYPE_X const * __restrict x,
        DTYPE_A const * __restrict A_submatrix[GEMV_NROWS_ILP],
        DTYPE_B const * __restrict b,
        const uint64_t dim_x);

  template<typename DTYPE_X, typename DTYPE_A, typename DST, tensor::ACTIVATION ACT, bool ROPE>
    void gemv(cptensor dst);

  // GEMM
  template<typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, tensor::ACTIVATION ACT, bool ROPE>
    void gemm(cptensor dst);

  template<typename DTYPE_X, typename DTYPE_A, uint32_t RM, uint32_t RN>
    void micro_gemm(cptensor dst, const uint64_t start_X, const uint64_t start_A, const uint64_t K);
}

namespace kernels::proxy{

  template<tensor::OP OP>
    bool parallellize(cptensor dst);

  template<tensor::OP OP, typename T1, typename T2= float>
    void adaptive_kernel(cptensor dst);

  template<bool GEMM, typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, tensor::ACTIVATION ACT= tensor::ACTIVATION::NONE, bool ROPE= false>
    void mat_mul(cptensor);

  template<bool GEMM, typename DTYPE_X, typename DTYPE_A, typename DTYPE_DST, bool ROPE>
    void generate_kv(cptensor dst);

  template<bool GEMM, uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void gqa(cptensor);

  template<uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void gemv_gqa(cptensor);

  template<uint32_t DIM_HEAD, uint32_t N_HEADS_Q, uint32_t N_HEADS_KV>
    void gemm_gqa(cptensor);
}

#include <kernels_inlined.hpp>
#include <kernels_inlined.tpp>
#include <kernels.tpp>
