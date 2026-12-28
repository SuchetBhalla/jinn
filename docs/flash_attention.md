Prerequisite: [./attention_mechanism.md](./attention_mechanism.md)

## Pseudocode for fusing the steps of the attention mechanism:

### GEMV

$$q, k, v \in R^d \text{ , } d \in Z^{++}$$

Let,

$$\text{rmax} = - \infty$$

$$\text{rden} = 0$$

$$\text{rovec}= \begin{bmatrix} 0 && 0 && ... && 0 \end{bmatrix} \in R^d$$

where *rmax, rden* & *rovec* are the running: maximum, denominator & output-vector which will [eventually] store the output-vector.

Let, T= the # of tokens which compose the context/conversation

```
// linearity causes: (K \cdot q) / \sqrt{d} = K \cdot (q / \sqrt{d})
q_{scaled}= q / \sqrt{d}

for t in range(T) {
    
    // read the key & value vectors from the KVCache, at position t
    k= K_Cache[t]
    v= V_Cache[t]

    // perform inner product b/w query & key vectors
    ip= q_{scaled}.k

    /*
    compute the attenuator
    used to attentuate the running-denominator rden
    */
    m= max(rmax, ip)

    attenuator = e^{rmax - m}

    // update the running-maximum rmax
    rmax= m

    /*
    compute the numerator [in the softmax operation] at position t
    note: num \in (-\infty, 0]
    */
    num  = e^{ip - rmax}

    // update the running-denominator
    rden = rden * attenuator + num

    // update the running-output-vector
    rovec= rovec * attenuator + num * v

}

// complete the softmax operation 
rovec = rovec/rden
```
#### Notes

1. Precision: It is necessary that vectors $q, k, v$ be f32 instead of f16, vecause imprecision accumulates with repeated multiplications & summations, over `range(T)`.
    - f16 & f32 have 10 & 23 bits in the mantissa, providing a precision of $2^{-10}$ & $2^{-23}$, i.e., ~ 1 milli & 0.1 micro
2. [Sub-normal slowdown](https://stackoverflow.com/questions/54937154/why-are-denormal-floating-point-values-slower-to-handle): Arithmetic with sub-normal floats is significantly slower [than normal]. So, i flush sub-normal floats to `0.0f`; their contribution to rovec is negligible (1 vs 0.1 micro)
    - **Q.** Would sub-normal floats occur? **Ans.** Yes, as most of the cached keys are irrelevant to the query.
    ```cpp
    #include <xmmintrin.h> // For FTZ
    #include <pmmintrin.h> // For DAZ

     // Flush-to-Zero: treat sub-normal outputs as 0.0f
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
     // Denormals-are-Zero: treat denormal (aka sub-normal) inputs as 0.0f
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);

### GEMM

$$Q, K, V \in R^{N \times d}$$

$$N, d \in Z^{++}$$

Let,
```
    Q= |--1--|--2--|--3--|
    K= |--1--|--2--|--3--|
    V= |--1--|--2--|--3--|
```

where, `|--i--|` denotes the $i^{th}$ row in each matrix $\forall i \in Z^{++}$

fact: the query-vector $Q[i]$ attends to the sub-matrices $K[:i]$ & $V[:i]$.

Let, $\text{TILE} \in Z^{++} \text{, TILE} | N$

$RM, RN \in Z^{++} \text{ , } \{RM, RN\} | \text{ TILE}$

Choose a value for $\text{TILE}$ such that $Q[i:i+\text{TILE}], K[i:i+\text{TILE}]$ fit into L-$x$ cache where $x \in [1, 3]$

```python
for i in range(0, N, TILE): # => TILE | i
    for j in range(0, i+TILE, TILE): # => TILE | j; [0:i] ensures q[i] * K[:i]

        # Q[i:i+TILE], K[i:i+TILE] shall be streamed from the Lx cache
        for m in range(i, i+TILE, RM):
            for n in range(j, j+TILE, RN):
                gemm(i, j)

def gemm(i, j):
    #1.a. perform inner product; IP \in R^{RM*RN}; IP[i % RM][j % RN]= Q[i].K[j]    
    IP= (Q_TILE.K_TILE^T) / math.sqrt(d)
    # b. mask values to enforce causality b/w Q & K, i.e., nullify the values where q[t] * K[t:]
    if i < j:
        mask(IP, i, j)

    
    """
    2. update running-variables per query-head

    update: rovec, rden, rmax, numerator
    where,
        numerator \in R^{RM * RN}
        rden, rmax \in R^{RM}
        rovec \in R^{RM * d}
    """

def mask(matrix, i, j):
    for x in range(i):
        for y in range(j):
            if x < y:
                matrix[x][y]= float("-inf")
```