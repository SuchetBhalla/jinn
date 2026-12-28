#include "engine.hpp"
#include <numeric>
#include <algorithm>
#include <stdfloat>

using namespace std;

using cptensor= tensor::Tensor const*;
using Kernel  = void(*)(cptensor);

cptensor create_tensor(
    const tensor::DTYPE dtype,
    vector<uint32_t> const& shape,
    const tensor::OP op= tensor::OP::NOOP,
    vector<cptensor> const& src= {}){

    const tensor::RESIDENCY  res= tensor::RESIDENCY::HEAP;
    
    const string name= format("Tensor 0, DType: {}, Operation: {}", tensor::to_string(dtype), tensor::to_string(op));
    
    return new tensor::Tensor(op, src, res, dtype, shape, name);
}

cgraph::Node create_node(
    const tensor::DTYPE dtype,
    vector<uint32_t> const& shape,
    const tensor::OP op= tensor::OP::NOOP,
    vector<cptensor> const& src= {})
    {

    return cgraph::Node(
        tensor::ACTIVATION::NONE,
        op,
        src,
        tensor::RESIDENCY::HEAP,
        dtype,
        shape,
        format("Tensor: DType: {}, Operation: {}", tensor::to_string(dtype), tensor::to_string(op))
    );
}

template<typename T>
void print(cptensor t){

    const uint32_t n_cols= t->shape[0];
    const uint32_t n_rows= t->shape[1];
    
    T * ptr= static_cast<T *>(t->address);

    cout << format("Matrix: (n_cols, n_rows): ({}, {})\n", n_cols, n_rows);
    for(uint32_t i= 0; i < n_rows; ++i){
        if (i == 2){
            i= max<uint32_t>(2, n_rows - 2);
            cout << "...\n";
        }
        for(uint32_t j= 0; j < n_cols; ++j){
            if (j == 3){
                j= max<uint32_t>(3, n_cols - 3);
                cout << " ... ";
            }
            cout << format("{}, ", *(ptr + i * n_cols + j));
        }
        cout << "\n\n";
    }
}

void print(cptensor t, const uint32_t dim_head, const uint32_t reference, const bool compress= false){

    const uint32_t n_cols= t->shape[0];
    const uint32_t n_rows= t->shape[1];

    uint32_t group_id= -1;
    
    float * ptr= static_cast<float *>(t->address);

    cout << format("\nMatrix: (n_cols, n_rows): ({}, {})\n", n_cols, n_rows);
    for(uint32_t i= 0; i < n_rows; ++i){
        cout << format("row {}:\n", i);        
        for(uint32_t j= 0; j < n_cols; j+=dim_head){
            if (j / reference == group_id)
                continue;
            group_id= j / reference;
            cout << format("\thead {}:\n\t", j/dim_head);
            for(uint32_t k= 0; k < dim_head; ++k){
                if (compress){
                    if (k == 5){
                        cout << "..., ";
                        k= 58;
                        continue;
                    }
                    cout << format("{}, ", *(ptr + i * n_cols + j + k));
                }
                else
                    cout << format("{}, ", *(ptr + i * n_cols + j + k));
            }
            cout << "\n";
        }
    }
}

template<typename T>
void binary_op(engine::Engine& engine, tensor::DTYPE dtype, tensor::OP op){

    cout << format("\nOperation, Dtype: {}, {}\n", tensor::to_string(op), tensor::to_string(dtype));

    /*
    float16_t has an 11-bit significand (10 stored fraction bits plus 1 implicit bit).

    A normal value is

    x = (−1)ˢ × 2ᵉ × (1 + F / 2¹⁰), F ∈ {0, 1, ..., 1023}, e ∈ [−14, 15]

    Within [2ᵉ, 2ᵉ⁺¹), consecutive values differ by exactly 2ᵉ⁻¹⁰. The spacing is constant in the binade and depends only on e, not on F.

    Rounding to the nearest representable value gives:

    Absolute error ≤ 2ᵉ⁻¹¹ (half the spacing).
    Relative error ≤ 2⁻¹¹ (unit roundoff u).

    Truncation gives absolute error < 2ᵉ⁻¹⁰ and relative error < 2⁻¹⁰ (machine epsilon ε).

    A real number is changed by conversion to fp16 unless it is a multiple of 2ᵉ⁻¹⁰. For integers, spacing exceeds 1 when e ≥ 11, so integers are exact up to 2048 and inexact above it unless they are multiples of the spacing. For non-integers, rounding occurs at any e ≥ 0.

    Two values closer than half the local spacing (2ᵉ⁻¹¹) may round to the same fp16 value. This threshold scales with magnitude. It is not a fixed 2⁻¹¹.

    For this case: n² in [2048, 4096) has e = 11, spacing 2, and maximum round-to-nearest error 1 (e.g., 47² = 2209 stored as 2208).
    */

    // 1. create tensors
    // init: user input
    uint32_t n_cols = 64;
    uint32_t n_rows = 2;

    //
    vector<uint32_t> shape( tensor::Tensor::MAX_N_DIMS, 1 );
    shape[0]= n_cols;
    shape[1]= n_rows;

    // base nodes
    cgraph::Node na= create_node(dtype, shape);
    cgraph::Node nb= create_node(dtype, shape);

    // base tensors
    cptensor
        a= &na.tensor,
        b= &nb.tensor;

    // output node
    cgraph::Node nc= create_node(dtype, shape, op, {a, b});

    // so that the node becomes available to the threadpool
    engine.threadpool.node= &nc;

    // output tensor
    cptensor c= &nc.tensor;

    // 2. acquire memory
    // a.
    const uint64_t
        n_bytes_a= a->get_nbytes(true),
        n_bytes_b= b->get_nbytes(true),
        n_bytes_c= c->get_nbytes(true),
        n_bytes= n_bytes_a + n_bytes_b + n_bytes_c;
    
    common::aligned_ptr arena= common::malloc(n_bytes);

    // b. set addresses
    uint8_t * ptr = static_cast<uint8_t *>(arena.get());
    a->address = ptr;
    b->address = ptr + n_bytes_a;
    c->address = ptr + n_bytes_a + n_bytes_b;

    // c. set data
    T * aa= static_cast<T *>(a->address);
    T * bb= static_cast<T *>(b->address);
    
    const uint32_t num= n_cols * n_rows;
    if constexpr (is_same_v<float, T>){
        iota(aa, aa + num, 1.0f);
        iota(bb, bb + num, 1.0f);
    }
    else if constexpr (is_same_v<T, float16_t>){
        iota(aa, aa + num, 1.0f16);
        iota(bb, bb + num, 1.0f16);
    }

    /*
    // d. print address of kernel
    cout << format("Kernel's address: {}\nExpected Kernel:  ", reinterpret_cast<void *>(nc.kernel));
    if (op == tensor::OP::ADD)
        cout << reinterpret_cast<void *>(kernels::proxy::adaptive_kernel< tensor::OP::ADD, T, T>) << "\n";
    else if (op == tensor::OP::HADAMARD_PRODUCT)
        cout << reinterpret_cast<void *>(kernels::proxy::adaptive_kernel< tensor::OP::MUL, T, T>) << "\n";
    */

    // 3. compute
    print<T>(c);
    nc.kernel(&nc.tensor);
    print<T>(c);
}

void rmsnorm(engine::Engine& engine){

    // 0. rmsnorm
    tensor::OP    op   = tensor::OP::RMSNORM;
    tensor::DTYPE dtype= tensor::DTYPE::F16;

    cout << format("\nOperation, Dtype: {}, {}\n", tensor::to_string(op), tensor::to_string(dtype));

    // 1. init: user input
    uint32_t n_cols = 16;
    uint32_t n_rows = 8;

    vector<uint32_t> shape( tensor::Tensor::MAX_N_DIMS, 1 );
    shape[0]= n_cols;
    shape[1]= n_rows;

    // create nodes & tensors
    cgraph::Node na= create_node(dtype, shape);
    cptensor a= &na.tensor;
    cgraph::Node nb= create_node(dtype, shape, op, {a});
    cptensor b= &nb.tensor;

    // so that the node becomes available to the threadpool
    engine.threadpool.node= &nb;

    // 2. acquire memory
    // a.
    const uint64_t
        n_bytes_a= a->get_nbytes(true),
        n_bytes_b= b->get_nbytes(true),
        n_bytes= n_bytes_a + n_bytes_b;
    
    common::aligned_ptr arena= common::malloc(n_bytes);

    // b. set addresses
    uint8_t * ptr = static_cast<uint8_t *>(arena.get());
    a->address = ptr;
    b->address = ptr + n_bytes_a;

    // c. set data
    float16_t * aa= static_cast<float16_t *>(a->address);
    float16_t * bb= static_cast<float16_t *>(b->address);
    
    const uint32_t num= n_cols * n_rows;
    memset(aa, 0, n_bytes_a);

    for(int i= 0; i < n_rows; ++i)
        if (i % 2)
            iota(aa + i * n_cols, aa + (i+1) * n_cols, 1.0f16);

    // d. print address of kernel
    cout << format("Kernel's address: {}\nExpected Kernel:  ", reinterpret_cast<void *>(nb.kernel));
    cout << reinterpret_cast<void *>(kernels::proxy::adaptive_kernel< tensor::OP::RMSNORM, float16_t>) << "\n";

    // 3. compute
    print<float16_t>(a);
    nb.kernel(b);
    print<float16_t>(b);
}

void hsum(){

    cout << "\nhsum_ps:\n;";

    constexpr int n= 8;
    kernels::Nxf32<n> x;
    for(int i= 0; i < n; ++i)
        x.data[i]= _mm512_set1_ps(-i);

    const __m256 y= kernels::hsum_ps(x);

    alignas(64) float stage[n];
    _mm256_store_ps(stage, y);
    for(int i= 0; i < n; ++i)
        cout << format("{}, ", stage[i]);
    cout << "\n";


    constexpr int m= 4;
    kernels::Nxf32<m> xx;
    for(int i= 0; i < m; ++i)
        xx.data[i]= _mm512_set1_ps(-i);

    const __m128 yy= kernels::hsum_ps(xx.data[0], xx.data[1], xx.data[2], xx.data[3]);

    alignas(64) float stage2[m];
    _mm_store_ps(stage2, yy);
    for(int i= 0; i < m; ++i)
        cout << format("{}, ", stage2[i]);
    cout << "\n";
}


template<typename T1, typename T2>
void mat_mul(engine::Engine& engine, bool print_input, bool gemm = false, bool rope= false){

    tensor::OP op= rope ? tensor::OP::FMMAR : tensor::OP::FMMA;

    // 1. create tensors
    // init: user input
    uint32_t n_cols = 896;

    uint32_t
        nrows_X = 4,
        nrows_A = 64;

    /*
    cout << "nrows_a: ";
    cin >> nrows_A;
    if (gemm){
        cout << "nrows_x: ";
        cin >> nrows_X;
    }
    */

    // create base nodes
    tensor::DTYPE dtype_X= is_same_v<T1, float> ? tensor::DTYPE::F32 : tensor::DTYPE::F16;
    tensor::DTYPE dtype_A= is_same_v<T2, float> ? tensor::DTYPE::F32 : tensor::DTYPE::F16;

    vector<uint32_t> shape_X( tensor::Tensor::MAX_N_DIMS, 1 );
    vector<uint32_t> shape_A( tensor::Tensor::MAX_N_DIMS, 1 );
    vector<uint32_t> shape_B( tensor::Tensor::MAX_N_DIMS, 1 );
    shape_X[0]= n_cols;
    if (gemm)
        shape_X[1]= nrows_X;
    
    shape_A[0]= n_cols;    
    shape_A[1]= nrows_A;

    shape_B[0]= shape_A[1];
    shape_B[1]= shape_X[1];

    const cgraph::Node node_X= create_node(dtype_X , shape_X);
    const cgraph::Node node_A= create_node(dtype_A, shape_A);
    const cgraph::Node node_B= create_node(dtype_X, shape_B);

    cout << format("\nOperation, Dtype_X, Dtype_A, dtype_B: {}, {}, {}\n", tensor::to_string(op), 
        tensor::to_string(dtype_X), tensor::to_string(dtype_A), tensor::to_string(dtype_X));

    // base tensors
    cptensor
        X= &node_X.tensor,
        A= &node_A.tensor,
        B= &node_B.tensor;

    // new node
    cgraph::Node node_Y= create_node(dtype_X, shape_B, op, {X, A, B});

    // so that the node becomes available to the threadpool
    engine.threadpool.node= &node_Y;

    // output tensor
    cptensor Y= &node_Y.tensor;

    // 2. acquire memory
    // a.
    const uint64_t
        n_bytes_X= X->get_nbytes(true),
        n_bytes_A= A->get_nbytes(true),
        n_bytes_B= B->get_nbytes(true),
        n_bytes_Y= Y->get_nbytes(true),
        n_bytes= n_bytes_X + n_bytes_A + n_bytes_B + n_bytes_Y;
    
    common::aligned_ptr arena= common::malloc(n_bytes);

    // b. set addresses
    uint8_t * ptr = static_cast<uint8_t *>(arena.get());
    X->address = ptr;
    A->address = static_cast<uint8_t *>(X->address) + n_bytes_X;
    B->address = static_cast<uint8_t *>(A->address) + n_bytes_A;
    Y->address = static_cast<uint8_t *>(B->address) + n_bytes_B;

    // c. set data
    T1 * data_X= static_cast<T1 *>(X->address);
    T2 * data_A= static_cast<T2 *>(A->address);
    T1 * data_B= static_cast<T1 *>(B->address);

    fill_n(data_X, shape_X[0] * shape_X[1], static_cast<T1>(1.0f));
    fill_n(data_A, shape_A[0] * shape_A[1], static_cast<T2>(1.0f));
    const int32_t ne= shape_B[0] * shape_B[1];
    iota(data_B, data_B + ne, static_cast<T1>(ne >> 1) * -1);

    // d. print address of kernel
    cout << format("Kernel's address: {}:  ", reinterpret_cast<void *>(node_Y.kernel));

    // 3. compute
    if (print_input){
        print<T1>(X);
        print<T2>(A);
        print<T1>(B);
    }
    node_Y.kernel(&node_Y.tensor);
    print<T1>(Y);
}

void gqa(engine::Engine& engine, bool print_input, bool compress= false){

    // 1. create tensors
    // init: user input
    const uint32_t
        n_cols_Q = 896,
        n_cols_KV= 128;

    uint32_t
        nrows_KV = 4,
        nrows_Q  = 1;
    cout << "> n_row_KV: ";
    cin >> nrows_KV;
    cout << "> n_row_Q: ";
    cin >> nrows_Q;
   
    // op
    tensor::OP op= tensor::OP::FLASH_GQA;

    // dtype
    tensor::DTYPE dtype= tensor::DTYPE::F32;

    // shape
    vector<uint32_t> shape_Q(tensor::Tensor::MAX_N_DIMS, 1);
    vector<uint32_t> shape_KV(shape_Q); // creates a deep-copy
    
    shape_Q[0] = n_cols_Q;
    shape_KV[0]= n_cols_KV;
    shape_Q[1] = nrows_Q;    
    shape_KV[1]= nrows_KV;    

    // create input nodes
    const cgraph::Node node_Q= create_node(dtype, shape_Q);
    const cgraph::Node node_K= create_node(dtype, shape_KV);
    const cgraph::Node node_V= create_node(dtype, shape_KV);

    cout << format( "\nOperation, Dtype_qkv: {}\n", tensor::to_string(op), tensor::to_string(dtype) );

    // get tensors
    cptensor
        q= &node_Q.tensor,
        k= &node_K.tensor,
        v= &node_V.tensor;

    // create the output node
    cgraph::Node node_O= create_node(dtype, shape_Q, op, {q, k, v});

    // so that the node becomes available to the threadpool
    engine.threadpool.node= &node_O;

    // output tensor
    cptensor o= &node_O.tensor;

    // 2. acquire memory
    // a.
    const uint64_t
        n_bytes_q= q->get_nbytes(true),
        n_bytes_k= k->get_nbytes(true) + engine.n_context * n_cols_KV * sizeof(4),
        n_bytes_v= v->get_nbytes(true) + engine.n_context * n_cols_KV * sizeof(4),
        n_bytes_o= o->get_nbytes(true),
        n_bytes= n_bytes_q + n_bytes_k + n_bytes_v + n_bytes_o;
    
    common::aligned_ptr arena= common::malloc(n_bytes);

    // b. set addresses
    uint8_t * ptr = static_cast<uint8_t *>(arena.get());
    q->address = ptr;
    k->address = static_cast<uint8_t *>(q->address) + n_bytes_q;
    v->address = static_cast<uint8_t *>(k->address) + n_bytes_k;
    o->address = static_cast<uint8_t *>(v->address) + n_bytes_v;

    // c. set data
    float * data_q= static_cast<float *>(q->address);
    float * data_k= static_cast<float *>(k->address);
    float * data_v= static_cast<float *>(v->address);

    memset(data_q, 0x00, n_bytes_q);
    memset(data_k, 0x00, n_bytes_k);
    memset(data_v, 0x00, n_bytes_v);

    const uint32_t
        dim_head= 64,
        n_heads_q = n_cols_Q  / dim_head,
        n_heads_kv= n_cols_KV / dim_head,
        groups    = n_heads_q / n_heads_kv;

    // set query
    float val= 80.0f; // a large value helps push irrelevant inn-products to -\infty
    for(uint32_t r= 0; r < nrows_Q; ++r){
        for(uint32_t h= 0; h < n_heads_q; ++h){
            const uint64_t stride= r * n_cols_Q + h * dim_head; 
            if (h < 7)
                data_q[stride + 0]= data_q[stride + 1]= val;
            else
                data_q[stride + 1]= data_q[stride + 2]= val;
        }
    }
    
    uint32_t offset= 0;
    const uint32_t modulo= nrows_Q == 1 ? dim_head : 2;
    for(uint32_t r= 0; r < nrows_KV + engine.n_context; ++r){
        for(uint32_t h= 0; h < n_heads_kv; ++h){
            data_k[r * n_cols_KV + h * dim_head + h + offset]= 1.0f;
            data_v[r * n_cols_KV + h * dim_head + h + offset]= 1.0f;
        }
        offset= ++offset % modulo;
    }
    
    // d. print address of kernel
    cout << format("Kernel's address: {}:  ", reinterpret_cast<void *>(node_O.kernel));

    // 3. compute
    node_O.kernel(&node_O.tensor);
    if (print_input){
        k->shape[1] += engine.n_context;
        v->shape[1] += engine.n_context;
        //print(q, dim_head, n_cols_Q  / 2, compress);
        //print(k, dim_head, n_cols_KV / 2, compress);
        //print(v, dim_head, n_cols_KV / 2, compress);
    }
    print(o, dim_head, n_cols_Q  / 2, compress);
}

int main(int argc, char *argv[]){

    /*
    to see multithreading,

    adjust the thresholds for rms_norm & binary ops
    */

    string fpath= "/home/suchet/projects/llama.cpp/models_gguf/Qwen2.5-0.5B-Instruct-f16.gguf";

    const uint32_t tmp_position_rope= argc >= 2 ? stoi(argv[1]) : 0;
    auto engine = engine::Engine(fpath, tmp_position_rope);

    engine.start();

    // binary-ops
    cout << "\n1.a. Addition: \n";
    // addition
    binary_op<float>(engine, tensor::DTYPE::F32, tensor::OP::ADD);
    binary_op<float16_t>(engine, tensor::DTYPE::F16, tensor::OP::ADD);
    // multiplication
    cout << "1.b. Multiplication: \n";
    binary_op<float>(engine, tensor::DTYPE::F32, tensor::OP::HADAMARD_PRODUCT);    
    binary_op<float16_t>(engine, tensor::DTYPE::F16, tensor::OP::HADAMARD_PRODUCT);

    // rmsnorm
    cout << "\n2. RMSNorm: \n";
    rmsnorm(engine);

    //rope
    cout << "\n3. RoPR: \n";
    
    const int pos= 3;
    constexpr int len= 4;
    alignas(64) float stage[len/2][16];

    

    cout << "\nRoPE: AVX512; 64 elements at once\n";
    kernels::Nxf32<4> x;
    x[0]= x[1]= x[2]= x[3]= _mm512_set1_ps(1.0f);
    for(int p= 0; p < pos; ++p){
        cout << format("Position #{}:\n", p);
        // RoPE

        kernels::Nxf32<4> y= kernels::rope_64xf32(x, p);

        // kiss & tell
        for(int k= 0; k < 4; ++k){
            _mm512_store_ps(&stage[0][0], y.data[k]);
            cout << "-> ";
            for(int j= 0; j < 16; ++j)
                cout << format("{}, ", stage[0][j]);
            cout << "\n";
        }
        cout << "\n";
    }

    // exp
    cout << "\n4. Exp: \n";
    //vector<int> ints{-89, -88, -87, -2, -1, 0, 1, 2, 86, 87, 88, 89, 100};
    vector<float> ints{-1, -0.5, 0, 0.5, 1};

    cout << "\nExp of: AVX256\n";
    for(float i : ints){
        cout << "\n" << static_cast<float>(i) << ":\n";
        const __m256
            x= _mm256_set1_ps(static_cast<float>(i)),
            y= kernels::exp_ps(x);

        alignas(64) float stage[8];
        _mm256_store_ps(stage, y);
        for(int i= 0; i < 4; ++i)
            cout << format("{}, ", stage[i]);
        cout << "\n";
    }

    cout << "\nExp of: AVX512\n";
    for(float i : ints){
        cout << "\n" << static_cast<float>(i) << ":\n";
        const __m512
            x= _mm512_set1_ps(static_cast<float>(i)),
            y= kernels::exp_ps(x);

        alignas(64) float stage[16];
        _mm512_store_ps(stage, y);
        for(int i= 0; i < 4; ++i)
            cout << format("{}, ", stage[i]);
        cout << "\n";
    }
    
    cout << "\n5. hsum_ps: \n";
    hsum();

    cout << "\n6. MAT_MUL or FMMA: \n";
    mat_mul<float, float16_t>(engine, true, false);
    mat_mul<float, float16_t>(engine, false, true);
    mat_mul<float, float16_t>(engine, false, false, true);
    mat_mul<float, float16_t>(engine, false, true, true);
    
    cout << "\n7. GQA: \n";
    char flag;
    cout << "> compress tensors? ";
    cin >> flag;
    gqa(engine, true, flag == 'y' ? true : false);
    
    return 0;
}