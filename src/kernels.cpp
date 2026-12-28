/*
The math-operations shall not contain any assertions, and not throw any error.
The suitability of an operation be determined when creating the tensor
*/
#include "kernels.hpp"

namespace kernels::atomic{

  void Counter::reset(){
    value.store(0, memory_order_relaxed);
  }

  row_block Counter::get_range(uint32_t BLOCK_SIZE, uint32_t total_rows){

    // increment the atomic counter
    const uint64_t row_start= value.fetch_add(BLOCK_SIZE, memory_order_relaxed);
    
    // error check
    if (row_start >= total_rows)
        return nullopt;
    
    // bound check
    const uint64_t row_end= min<uint64_t>(total_rows, row_start + BLOCK_SIZE);
    
    return make_pair(row_start, row_end);
  }

  void Counters::reset(){
    for(int i= 0; i < atomic::N_ATOMIC_COUNTERS; ++i)
        counters[i].reset();
  }
  
  row_block Counters::get_range(uint32_t idx, uint32_t BLOCK_SIZE, uint32_t total_rows){
    return counters[idx].get_range(BLOCK_SIZE, total_rows);
  }

  void bind_to_sync_barrier(std::barrier<>& sync_barrier){
    p_sync_barrier= &sync_barrier;
  }

  void barrier(){
    p_sync_barrier->arrive_and_wait();
  }
}

namespace kernels{

  void discard_denormals() {
    // desc: set denormal values to 0.0

    /*
    Sets the FTZ bit (bit 15) in MXCSR.
    Effect on outputs: if an operation produces a denormal result (~ 1.18e-38 for float32), it is replaced with zero.
    Without FTZ, the CPU computes the denormal result, through a microcode assist costing roughly 100+ cycles per operation. 
    */
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    /*
    Sets the DAZ bit (bit 6) in MXCSR.
    Effect on inputs: any denormal operand is treated as zero before the operation executes.
    This prevents slowdowns when denormals already exist in memory (for example, in weights, activations, or accumulated values).
    */
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
  }

  void setup(uint32_t tid, barrier<>& sync_barrier){
    discard_denormals();
    threadID.set(tid);
    atomic::bind_to_sync_barrier(sync_barrier);
  }

  // 1.
  // a.
  /*
  namespace { // an anonymous [nested-]namespace to ensure that variable(s) declared within, remain invisible outside this file (kernels.cpp)
    thread_local atomic<uint64_t>* p_counter= nullptr;
  }
  void bind_atomic_counter(atomic<uint32_t>& counter){
    //desc: invoked in threadpool::Worker::operator()
    //each thread will own a pointer 'p_counter' *in this file* to the atomic variable ThreadPool::counter
    //since p_counter is a global variable in this file, each kernel can access it (without receiving it as an argument)
    p_counter= &counter;
  }
  */

  // b.
  //unique_ptr<GlobalConstants> g_constants; // global variables
  //cgraph::KVCache* p_kvcache;

  // GlobalConstants::
  GlobalConstants::GlobalConstants(arch::Metadata const& metadata, uint32_t const& n_context) :

    layer_norm_rms_epsilon{metadata.layer_norm_rms_epsilon},

    context_length{metadata.context_length},
    dim_head{metadata.n_emb / metadata.n_heads},
    half_dim_head{dim_head >> 1},
    n_transcendentals{half_dim_head * metadata.context_length},
    n_heads{metadata.n_heads},
    n_kv_heads{metadata.n_kv_heads},
    
    tmp_theta_i(create_theta(metadata)),
    tmp_sinusoids(create_sinusoids()),
    
    cos_t(std::move(tmp_sinusoids[0])),
    sin_t(std::move(tmp_sinusoids[1])),

    n_context(n_context) // it is a reference to engine.n_context
  {

    // refer: Section 3.2.2 of [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
    DEBUG_ERROR_CHECK((dim_head & 0x1) == 0, "kernels:: required: dim_head % 2 == 0");
    
    DEBUG_ERROR_CHECK(dim_head == 64, "kernels:: required: dim_head == 64, as support in RoPE is limited to the LLM qwen2.5 0.5B");
    
  }
 
  vector<double> GlobalConstants::create_theta(arch::Metadata const& metadata){
    // desc: computes theta_i for the transcendentals in RoPE 

    const int32_t half_dim= static_cast<int32_t>(half_dim_head);

    vector<double> theta_i;
    theta_i.reserve(half_dim);
    
    double base= std::pow(static_cast<double>(metadata.freq_base), -1.0 / static_cast<double>(half_dim));

    for(uint32_t i= 0; i < half_dim; ++i)
      theta_i.push_back( std::pow(base, i) );

    return move(theta_i);
  }

  std::array<common::aligned_ptr, 2> GlobalConstants::create_sinusoids(){
    // desc: computes & stores the transcendentals used in RoPE 

    // acquire memory 
    size_t n_bytes= sizeof(float) * n_transcendentals;
    
    std::array<common::aligned_ptr, 2> sinusoids;

    sinusoids[0]= common::malloc(n_bytes); // cos_t
    sinusoids[1]= common::malloc(n_bytes); // sin_t

    float * cos_t= static_cast<float *>(sinusoids[0].get());
    float * sin_t= static_cast<float *>(sinusoids[1].get());

    // compute cosine & sine functions for all positions \in [0, context_length)
    for(uint32_t p= 0; p < context_length; ++p){
      for(uint32_t i= 0; i < half_dim_head; ++i){
        const double radians= p * tmp_theta_i[i];
        
        const uint32_t idx= p * half_dim_head + i;
        cos_t[idx]= static_cast<float>(std::cos(radians));
        sin_t[idx]= static_cast<float>(std::sin(radians));
      }
    }

    return sinusoids;
  }

  void GlobalConstants::initialize(arch::Metadata const& metadata, uint32_t const& n_context){
    // desc: used to initialize the global-variable 'g_constants'

    if (g_constants != nullptr)
      DEBUG_LOG("kernels: g_constants already initialized from the data in the .gguf file.");
    else{
      g_constants= make_unique<GlobalConstants>(metadata, n_context);
      DEBUG_LOG("kernels: GlobalConstants initialized using data from the .gguf file.");
    }
  }

  void GlobalConstants::print(){
    // desc: used to showcase the contents of the initialized global-variable 'g_constants'

    if (g_constants == nullptr){
      DEBUG_LOG("kernels: g_constants is yet un-initialized.");
      return;
    }
    
    cout << format("dim_head: {}\n", dim_head);
    cout << format("sizeof(cos_t): {}\n", n_transcendentals);

    float * cosine= static_cast<float *>(cos_t.get());
    float * sine  = static_cast<float *>(sin_t.get());

    for(uint32_t i= 0, d= half_dim_head; i < 96; i+=d){
      for(uint32_t j= 0; j < d; ++j){
        cout << format("{}: cos {}, sin {}\n", i+j, cosine[i+j], sine[i+j]);
        //cout << format("c^2 + s^2 = {} \n", cos_t[i+j] * cos_t[i+j] + sin_t[i+j] * sin_t[i+j]);
      }
      cout << "\n";
    }
    cout << "\n";
  }

  void initialize(arch::Metadata const& metadata, uint32_t const& n_context){
    GlobalConstants::initialize(metadata, n_context);
    //g_constants->print();
    //p_kvcache= &kvcache;    
  }
  
  // 4. unary ops
  
  // transformations
  /*
  __m512 rope_16xf32(__m256 x_lo, __m256 x_hi, const uint64_t position_token, const uint64_t offset_i){

    // 1. permute x: from {x0, x1, x2, x3, x4, x5, x6, x7} -> {x1, x0, x3, x2, x5, x4, x7, x6}
    __m256 x_permute_lo= _mm256_permute_ps(x_lo, 0xB1);
    __m256 x_permute_hi= _mm256_permute_ps(x_hi, 0xB1);

    // 2. prepare 8 cosine & sine vectors

    // a. read 8 f32 cos & sine values; offset_i \in {0, 8, 16, 24}
    uint64_t offset= position_token * g_constants->half_dim_head + offset_i;
    const __m256 cosine= _mm256_load_ps(static_cast<float const *>(g_constants->cos_t.get()) + offset); 
    const __m256   sine= _mm256_load_ps(static_cast<float const *>(g_constants->sin_t.get()) + offset);
    
    // b.i. duplicates c: from {c0, c1, c2, c3} -> {c0, c0, c1, c1, c2, c2, c3, c3}
    const __m256i idx_lo= _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    __m256 cos_lo= _mm256_permutevar8x32_ps(cosine, idx_lo);
    __m256 sin_lo= _mm256_permutevar8x32_ps(  sine, idx_lo);

    // b.ii. duplicates c: from {c4, c5, c6, c7} -> {c4, c4, c5, c5, c6, c6, c7, c7}
    const __m256i idx_hi= _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
    __m256 cos_hi= _mm256_permutevar8x32_ps(cosine, idx_hi);
    __m256 sin_hi= _mm256_permutevar8x32_ps(  sine, idx_hi);

    //3. RoPE
    //y_{2i}  = x_{2i}.cos_i  - x_{2i+1}.sine_i
    //y_{2i+1}= x_{2i}.sine_i + x_{2i+1}.cos_i
    __m256 y_lo= _mm256_fmaddsub_ps(x_lo, cos_lo, _mm256_mul_ps(x_permute_lo, sin_lo));
    __m256 y_hi= _mm256_fmaddsub_ps(x_hi, cos_hi, _mm256_mul_ps(x_permute_hi, sin_hi));

    return pack_2x256ps_into_1x512ps(y_lo, y_hi);
  }
  
  Nxf32<2> rope_32xf32(__m512 x_lo, __m512 x_hi, const uint64_t position_token, const uint64_t offset_i){

    //1. permute x: from {x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15}
    //              to   {x1, x0, x3, x2, x5, x4, x7, x6, x9, x8, x11, x10, x13, x12, x15, x14}
    const __m512 x_permute_lo= _mm512_permute_ps(x_lo, 0xB1);
    const __m512 x_permute_hi= _mm512_permute_ps(x_hi, 0xB1);

    // 2. prepare 16 cosine & sine vectors

    // a. read 16 f32 cos & sine values; offset_i \in {0, 16}
    uint64_t offset= position_token * g_constants->half_dim_head + offset_i;
    const __m512 cosine= _mm512_load_ps(static_cast<float const *>(g_constants->cos_t.get()) + offset); 
    const __m512   sine= _mm512_load_ps(static_cast<float const *>(g_constants->sin_t.get()) + offset);
    
    // b.i. duplicates c: from {c0, c1, c2, c3, c4, c5, c6, c7} -> {c0, c0, c1, c1, c2, c2, c3, c3, c4, c4, c5, c5, c6, c6, c7, c7}
    const __m512i idx_lo= _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512  cos_lo= _mm512_permutexvar_ps(idx_lo, cosine);
    const __m512  sin_lo= _mm512_permutexvar_ps(idx_lo,  sine);

    // b.ii. duplicates c
    const __m512i idx_hi= _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
    const __m512  cos_hi= _mm512_permutexvar_ps(idx_hi, cosine);
    const __m512  sin_hi= _mm512_permutexvar_ps(idx_hi,  sine);

    //3. RoPE
    //y_{2i}  = x_{2i}.cos_i  - x_{2i+1}.sine_i
    //y_{2i+1}= x_{2i}.sine_i + x_{2i+1}.cos_i
    //where i \in [0, 32)
    Nxf32<2> y;
    y[0]= _mm512_fmaddsub_ps(x_lo, cos_lo, _mm512_mul_ps(x_permute_lo, sin_lo));
    y[1]= _mm512_fmaddsub_ps(x_hi, cos_hi, _mm512_mul_ps(x_permute_hi, sin_hi));

    return y;
  }
  */

  Nxf32<4> rope_64xf32(Nxf32<4> const& x, const uint64_t position_token){
    /*
    refer: refer: [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)

    desc:
    Let, x = input-vector of dimension dim_head
    Qwen 2.5 0.5 has dim_head == 64

    this function performs RoPE on 64 consecutive-elements of x
    - assumption: x_{2*i} & x_{2*i+1} constitute a rotary-pair \forall i in [0, 32)

    arguments:
      input-embedding: x contains 64 consecutive-elements of the input-vector
      position_token : position of the token x, i.e., # of tokens in the context-window

    Let, y = output-vector (after RoPE)

    vector<float> x, y;
    assert(x.size() == 64); // == dim_head
    assert(x.size() == y.size());

    // 1. read 64 f32 cosine-&-sine numbers
    uint64_t offset= position_token * half_dim_head;
    // where, position_token \in [0, context_length)

    float const * cos_t= static_cast<float const *>(g_constants->cos_t.get()) + offset; 
    float const * sin_t= static_cast<float const *>(g_constants->sin_t.get()) + offset;

    const int pairs = x.size() / 2; // == 32
    for(int i= 0; i < pairs; ++i){  // == 64 output f32 numbers == sizeof(x)
      y[2*i]  = x[2*i] * cos_t[i] - x[2*i+1] * sin_t[i];
      y[2*i+1]= x[2*i] * sin_t[i] + x[2*i+1] * cos_t[i];
    }
    */

    /*
    1. permute x: from {x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15}
                  to   {x1, x0, x3, x2, x5, x4, x7, x6, x9, x8, x11, x10, x13, x12, x15, x14}
    */
    Nxf32<4> x_permute;
    #pragma GCC unroll 4
    for(int i= 0; i < 4; ++i)
      x_permute[i]= _mm512_permute_ps(x[i], 0xB1);

    // 2. prepare all 32 cosine & sine vectors

    // a. read all 32 f32 cos & sine values
    const uint64_t offset= position_token * g_constants->half_dim_head;
    float const * __restrict ptr_cos= static_cast<float const *>(g_constants->cos_t.get()) + offset;
    float const * __restrict ptr_sin= static_cast<float const *>(g_constants->sin_t.get()) + offset;
    
    Nxf32<2> cosine, sine;
    #pragma GCC unroll 2
    for(int i= 0; i < 2; ++i){
      cosine[i]= _mm512_load_ps(ptr_cos + i * 16); 
        sine[i]= _mm512_load_ps(ptr_sin + i * 16);
    }
    
    // b. duplicates c: from {c0, c1, c2, c3, c4, c5, c6, c7} -> {c0, c0, c1, c1, c2, c2, c3, c3, c4, c4, c5, c5, c6, c6, c7, c7}
    const __m512i idx_0= _mm512_setr_epi32(0, 0, 1, 1,  2,  2,  3,  3,  4,  4,  5,  5,  6,  6,  7,  7);
    const __m512i idx_1= _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);

    Nxf32<4> cos_t, sin_t;
    #pragma GCC unroll 4
    for(int i= 0; i < 4; ++i){
      cos_t[i] = _mm512_permutexvar_ps(i % 2 == 0 ? idx_0 : idx_1, cosine[i / 2]);
      sin_t[i] = _mm512_permutexvar_ps(i % 2 == 0 ? idx_0 : idx_1,   sine[i / 2]);
    }

    /*
    3. RoPE
    y_{2i}  = x_{2i}.cos_i  - x_{2i+1}.sine_i
    y_{2i+1}= x_{2i}.sine_i + x_{2i+1}.cos_i

    where i \in [0, 64)
    */
    Nxf32<4> y;
    #pragma GCC unroll 4
    for(int i= 0; i < 4; ++i)
      y[i]= _mm512_fmaddsub_ps(x[i], cos_t[i], _mm512_mul_ps(x_permute[i], sin_t[i]));

    return y;
  }

  Nxf32<4> rope_64xf32_neox(Nxf32<4> const& x, const uint64_t position_token){
    //todo: resume here

    // 1. read the 32 cosine & sine vectors

    // a. read all 32 f32 cos & sine values
    const uint64_t offset= position_token * g_constants->half_dim_head;
    float const * __restrict ptr_cos= static_cast<float const *>(g_constants->cos_t.get()) + offset;
    float const * __restrict ptr_sin= static_cast<float const *>(g_constants->sin_t.get()) + offset;
    
    Nxf32<2> cosine, sine;
    #pragma GCC unroll 2
    for(int i= 0; i < 2; ++i){
      cosine[i]= _mm512_load_ps(ptr_cos + i * 16); 
        sine[i]= _mm512_load_ps(ptr_sin + i * 16);
    }

    /*
    2. RoPE:
    i, j= i + DIM_HEAD / 2
    \foral i \in [0, DIM_HEAD/2)

    y_{i}= x_{i}.cos_i  - x_{j}.sine_i
    y_{j}= x_{i}.sine_i + x_{j}.cos_i

    where i \in [0, 32)
    */
    Nxf32<4> y;
    y[0]= _mm512_fmsub_ps(x[0], cosine[0], _mm512_mul_ps(x[2], sine[0]));
    y[1]= _mm512_fmsub_ps(x[1], cosine[1], _mm512_mul_ps(x[3], sine[1]));

    y[2]= _mm512_fmadd_ps(x[2], cosine[0], _mm512_mul_ps(x[0], sine[0]));
    y[3]= _mm512_fmadd_ps(x[3], cosine[1], _mm512_mul_ps(x[1], sine[1]));

    return y;
  }

  // 5
  /*
  void add_f16_f32(cptensor dst){
    float           * __restrict a= static_cast<float           *>(dst->address);
    float16_t const * __restrict b= static_cast<float16_t const *>(dst->src[0]->address);
    float     const * __restrict c= static_cast<float     const *>(dst->src[1]->address);

    for(int64_t i= 0, n= static_cast<int64_t>(dst->get_ne()); i < n; i+=16){
      // 1. read 16 f16 numbers from src[0]
      __m512  vb= load_16xf16(b+i);

      // 2. read 16 f32 numbers from src[1]
      __m512 vc= _mm512_load_ps(static_cast<void const *>(c+i));

      // 3. add & store 16 f32 numbers, i.e., 1 cache line
      _mm512_store_ps(static_cast<void *>(a+i), _mm512_add_ps(vb, vc));
    }
  }

  void mul_f16_f32(cptensor dst){
    float           * __restrict a= static_cast<float           *>(dst->address);
    float16_t const * __restrict b= static_cast<float16_t const *>(dst->src[0]->address);
    float     const * __restrict c= static_cast<float     const *>(dst->src[1]->address);

    for(int64_t i= 0, n= static_cast<int64_t>(dst->get_ne()); i < n; i+=16){
      // 1. read from src[0]
      __m512 vb= load_16xf16(b+i);

      // 2. read 16 f32 numbers from src[1]
      __m512 vc= _mm512_load_ps(static_cast<void const *>(c+i));

      // 3. mul & store 16 f32 numbers, i.e., 1 cache line
      _mm512_store_ps(static_cast<void *>(a+i), _mm512_mul_ps(vb, vc));
    }
  }
  */

  __m256 hsum_ps(Nxf32<8> const& acc){
    return hsum_ps(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]);
  }
  
  __m256 hsum_ps(const __m512 a0, const __m512 a1, const __m512 a2, const __m512 a3, const __m512 a4, const __m512 a5, const __m512 a6, const __m512 a7){
    /*
    desc: perform horizontal-reduction on ai \forall i in [0, 7]
    & pack these 8 floats into an __m256 register
    */
    // 1.
    #define FOLD(v) _mm256_add_ps(_mm512_extractf32x8_ps(v, 0), _mm512_extractf32x8_ps(v, 1))
    __m256 b0= FOLD(a0),
           b1= FOLD(a1),
           b2= FOLD(a2),
           b3= FOLD(a3),
           b4= FOLD(a4),
           b5= FOLD(a5),
           b6= FOLD(a6),
           b7= FOLD(a7);
    #undef FOLD

    // 2
    __m256 t0= _mm256_hadd_ps(b0, b1),
           t1= _mm256_hadd_ps(b2, b3),
           t2= _mm256_hadd_ps(b4, b5),
           t3= _mm256_hadd_ps(b6, b7);

    __m256 u0= _mm256_hadd_ps(t0, t1),
           u1= _mm256_hadd_ps(t2, t3);

    // 3
    __m256 lo= _mm256_permute2f128_ps(u0, u1, 0x20),
           hi= _mm256_permute2f128_ps(u0, u1, 0x31);

    return _mm256_add_ps(lo, hi);
  }

  __m128 hsum_ps(const __m512 a0, const __m512 a1, const __m512 a2, const __m512 a3){
    /*
    desc: perform horizontal-reduction on ai \forall i in [0, 7]
    & pack these 8 floats into an __m256 register
    */
   // 1.
   #define FOLD(v) _mm256_add_ps(_mm512_extractf32x8_ps(v, 0), _mm512_extractf32x8_ps(v, 1))
    __m256 b0= FOLD(a0),
           b1= FOLD(a1),
           b2= FOLD(a2),
           b3= FOLD(a3);
    #undef FOLD

    // 2
    __m256 t0= _mm256_hadd_ps(b0, b1),
           t1= _mm256_hadd_ps(b2, b3);

    __m256 u= _mm256_hadd_ps(t0, t1);

    // 3
    return _mm_add_ps(_mm256_extractf128_ps(u, 0), _mm256_extractf128_ps(u, 1));
  }
}
