# Flash Grouped-Query Attention

## GEMV; used to *decode*
1. Pseudocode
    Let, N_CONTEXT= the # of tokens which compose the context aka conversation

    $$q \in R^d$$

    $$K, V \in R^{N*d}$$

    ```python
    class Buffer:
        def __self__(self, DIM_HEAD,N_ROWS):
            self.numerator= [float("-inf")] * N_ROWS
            self.rmax= float("-inf")
            self.rden= 0
            self.rovec= [0] * DIM_HEAD

        def reset_numerator(self):
            self.numerator= [float("-inf")] * N_ROWS


    # main
    DIM_HEAD= 64
    N_ROWS= 256
    buffer= Buffer(DIM_HEAD,N_ROWS)

    q= Q[T]

    assert(DIM_HEAD == q.shape[0] == K.shape[0] == V.shape[0])
    assert(K.shape[1] == V.shape[1])

    N_CONTEXT= K.shape[1]

    # assume: N_ROWS | N_CONTEXT
    for t in range(0, N_CONTEXT, N_ROWS):
        
        buffer.reset_numerator()
        
        # read the key & value vectors from the KVCache, from position t till t+N_ROWS (exclusive)
        K_tile= K_Cache[t:t+N_ROWS]
        V_tile= V_Cache[t:t+N_ROWS]

        # perform N_ROWS inner-products [b/w the query & key matrix]
        buffer.numerator= (K_tile * q) / math.sqrt(d)

        # update scalars: multiplier & rmax
        """
        compute the multiplier (which is used to attentuate the running-denominator rden)
        note: exponent \in (-\infty, 0]
        """
        rmax= max(buffer.rmax, max(inner_product_tile))
        multiplier= math.e**(buffer.rmax - rmax)

        # update the running-maximum rmax
        buffer.rmax= rmax

        """
        compute the numerator [in the softmax operation], from positions t till t+N_ROWS (exclusive)
        note: exponent \in (-\infty, 0]
        """
        buffer.numerator= math.e**(buffer.numerator - [buffer.rmax] * NROWS)

        # update the (scalar) running-denominator & running-output-vector
        ##
        buffer.rden *= multiplier + sum(buffer.numerator)
        ##
        buffer.rovec*= [multiplier] * DIM_HEAD
        for i in range(N_ROWS): 
            buffer.rovec+= V_tile[i] * ([buffer.numerator[i]] * DIM_HEAD )

    # complete the softmax operation 
    buffer.rovec/= ([buffer.rden] * DIM_HEAD)
    ```

2. Analysis:

    **Q.** What is the upper limit on N_ROWS?

    **Ans.** 

    1. For Qwen2.5 small models,
    - dim(head)= 64 aka DIM_HEAD
    - dim(kv)  = 128
        - => kv contains 2 heads 
    - dim(q)= 896
        - => q contains 14 heads
        - => 7 query-heads per key/value-head aka N_GROUP
        - i.e., there are 2 groups

    2. total # of threads = 4 = 1 main + 3 threads
    - work is distributed b/w all 4 threads in chunks of $K_g[i:i+N_ROWS]$ & $V_g[i:i+TILN_ROWSE]$
        - where g is the groupd id $\in {1, 2}$
            - => K_g & V_g can attend to q_g
            - i.e.,, all 7 query-heads in q_g are catered to
                - thus, K_g & V_g do not have to be-read

    3. 
    - each vector in the matrices K[:N_CONTEXT] & V[:N_CONTEXT] is read once, i.e., this data is never reused.
    - q = Q[T] is used in every iteration
        - q_g = 896 / 2 elements per group * 4 bytes
            = 64 * 7 * 4 bytes ---(1)
    - 
    ```cpp
    Buffer{
        float
            numerator[N_GROUP][N_ROWS],
            rmax[N_GROUP],
            rden[N_GROUP],
            rovec[N_GROUP][DIM_HEAD];
    };
    ```
    sizeof(Buffer)= 7 * (GEMV_NROWS + 1 + 1 + 64) * 4 bytes ---(2)
    
    4. Size of L1 cache = 48 KiB per core

    - Let $x$ = GEMV_NROWS
    
    $$\text{Eq} (1) + \text{Eq} (2) < 48 * 2^{10}$$
    
    $$ (64 + x + 1 + 1 + 64) * 7 * 4 < 48 * 2^{10}$$
    
    $$x < \frac{12 * 2^{10}}{7} - 130$$

    $$x <= 1625$$

## GEMM; used to *prefil*

1. Pseudocode

$$Q, K, V \in R^{N*d}$$

``` 
visualization

    /*
    1. sub-matrix Q_i shall attend to submatrices K_j & V_j \forall j \in [0, i] where i \in Z^{+}
    Q. Why a submatrix?
    Ans. Because the matrices Q & K may not simultaneously fit into the L1 or L2 caches (which exist per core), thus
    the data would be read from L3 cache or RAM, accessing (i.e., read & write) which add much latency to the process
    */
    Q= |---|---|---|---|
    K= |---|---|---|---|
    V= |---|---|---|---|
    
    /*
    2.
    Q_1 should attend to K_j & V_j \forall j \in [0, 1], as
    the attention-mechanism is causal 
    */
    Q= |---|-O-|---|---|
    K= |---|---|-X-|-X-|
    V= |---|---|-X-|-X-|
```

```python
N_CONTEXT
N_ROWS_Q
N_ROWS_Q=KV

# Q is composed of qblocks
for qblock:
    
    buffers_for_qblock.reset()

    # K, V are composed of kblocks, vblocks
    for (kblock, vblock):

        # 1. qblock \dot kblock
        buffers_for_qblock.inner_products= gemm(qblock, kblock)
        apply_causal_mask(buffers_for_qblock.inner_products)
        
        # 2. update running variables
        ## a.
        update_rvariables(buffers_for_qblock)
        ## b.
        update_rovec(buffers_for_qblock)
    
    # checkpoint: this concludes: softmax( (q_block \dot K) / math.sqrt(DIM_HEAD) ) \dot V

    # 3. create the output-vectors for [all queries in] the qblock
    normalize_then_store(buffers_for_qblock.rovec)

def apply_causal_mask(matrix_inner_products, q_i, k_j):
    """
    desc.:
                k_j <= q_i
    \implies    q_i >= k_j

    Q. When is causality violated?
    Ans.        k_j > q_i
    \implies    q_i < k_j
    """

    for i in range(q_i):
        for j in range(k_j):
            if i > j:
                matrix_inner_products[i][j]= float("-inf")
```

2. Analysis:

```
|-Q1-|-Q2-|-Q3-|-Q4-|
|-K1-|-K2-|-K3-|-K4-|
```
```python
for qblock:
    for kblock:
        4 * 4 GEMM
```

Let,
- size of Q block  = x
- size of KV block = y


```cpp
    Buffer{
        float
            numerator[N_GROUP][y],
            rmax[N_GROUP],
            rden[N_GROUP],
            rovec[N_GROUP][DIM_HEAD];
    };

    Buffers buffers[x];
```

Target L2 cache == $\frac{5}{4} MiB$

Required memory:

{sizeof(qblock)} + {sizeof(kblock)} + {sizeof(buffers)}

For Qwen2.5 0.5B,

$$\{\frac{896}{2} * x\} + \{64 * y\} +  \{7 * (y + 1 + 1 + 64) * x\} \text{  elements  } \tag{2}$$

$$ \text{ Eq. } (2) * 4 \text{ bytes } <= \frac{5}{4} * 2^{20} \text{ bytes }$$

$$ \text{ Eq. } (2) <= 5 * 2^{16}$$

$$\frac{896}{2} * x + 64 * y + (7 * y + 14 + 448) * x <= 5 * 2^{16}$$

$$910 * x + 64 * y +  7 * x * y <= 5 * 2^{16}$$

A combination which satisfies this equation is: $x, y = 64, 256$

Consequently, sizeof(buffers) = $\frac{(7 * (y + 1 + 1 + 64) * x) * 4}{2^{10}}$

$$= 563.5 KiB$$

whichs is significantly greater than the capacity of the L1 cache (i.e., 48 KiB)



