# C++

1. GEMM: **if** i pad each tensor with rows, so that the total no. of rows (i.e., summed over all matrices) is a multiple of `kernels::GEMM_RM`, **then** the kernels which perform GEMM can be simple, i.e., the code does not have to account for "tails".
- tradeoff: simpler code in kernels, at the expense of <= ({`kernels::GEMM_RM` -1} extra rows * no. of elements per row * no. of bytes per element) extra-bytes per tensor.
    - with, `kernels::GEMM_RM = 4;`
    - for qwen2.5 small-models: <= 3 rows * 896 columns * 290 tensors $< 3 * 900 * 300 = 81 * 10^4 < 1$ MiB
2. View: a read-only view into (a subset of) a tensor has utility. Specific example: the objective of the prefil-phase is
    - to fill the KVCache,
    - not to generate n predictions; we must predict only the next 1 token

    During prefill:
    - the output (of the attention mechanism) $O$ is a matrix of $R^{M \times N}$
    - [to generate a prediction,] the last steps require only the last-row $O[M-1]$ of this output-matrix, i.e., a vector of $R^N$

    Q. Why solve this problem?
    
    Ans. Should I ignore this problem, significant memory is acquired by the computational-graph to store $M$ logits; significant because the vocabulary [of an LLM] is large. E.g., For Qwen2.5 0.5B,
    - M logits * 150k token IDs * 4 bytes = M * 600 KiB
        - say $M$= 1000
        - 600 MiB of unused-data

    a simple-solution: is
    - to insert a [new] tensor [into the computational-graph] which views only the last-row of this output-matrix $O$,
    - and, that subsequent-operations use this view-tensor, to calculate the following tensors' dimensions
        - which is used to [calculate-&-]acquire memory for the arena
    - reduction is memory-usage is linear $O(M)$.
3. GEMM v/s GEMV: A source of **Segmentation fault**.
    1. I shall:
        1. use AVX512 intrinsics, i.e., operate with 64 contiguous-bytes i.e., 1 cache line of my CPU
        2. and store data in buffers,
            1. whose starting addresses are aligned to the integer 64,
            2. which occupy memory which is a multiple of 64 bytes, i.e., $\exists$ padded bytes to occupy a cache line.
            - this has the added utility of precluding false-sharing b/w *threads*

    2. Consider, the affine transform

    $$Y = X \cdot A + B$$

    $$Y, B \in R^{M * N} $$

    $$X \in R^{M * K}$$

    $$A \in R^{N * K}$$

    where, $$M, N, K \in Z^{++}$$

    Let, $$N \pmod{16} > 0 \tag{1}$$
    

    3. Fact about *jinn*: I store the elements of a row in contiguous-memory, so that computing inner-product is efficient.

    Thus, matrices
    $$Y, B \in R^{M * N}$$

    are stored as
    `Y.shape= B.shape= {N, M}`

    Visually,

    `Y = |---row 1---|---row 2---|...|---row N---|`

    Let data-type of $Y$ & $B$, be `float`. thus the stride b/w consecutive rows is `sizeof(flaot) * N = 4 * N`

    From eq. (1), $4 * (N \mod{16}) < 64$ => the stride is < 64 bytes. Consequently,:
    
    1. Wrong math: `_mm512_load_ps(B)` loads the 1st row & elements of the next row. The error recurs.

    2. **Segmentation fault**: i use aligned loads & stores, but the address `B + stride` is not a multiple of 64 .

    This, creates the **constraint** that 16 | N.

    - When data-type is `float16_t`, i use `_mm256_load_si256`, which requires that 32 | address.
    
    - With $N \pmod{16} = 0$, stride= `sizeof(float16_t)` * N $= 2 * 16 * i = 32 * i$  $\forall i \in Z^{++}$

    This was GEMM.
    
    **Q.** Will these 2 issues surface is GEMV?
    
    **A.** $1$ will, but not $2$ because:
    - there is no stride, as M == 1.
    - each buffer is padded to occupy 64 bytes, thus we never read-or-write out-of-bounds.

    i can avoid $1$, if i precede each *reduction* operation by resetting the padded-bytes to `0x00`.
    - e.g., for *softmax*, i must mask these bytes to $-\infty$ so $e^{-\infty} = 0$
    ---

4. Con of using an *Arena*: When all data $\in$ an arena, accessing [data] out-of-bounds will not result in any error. E.g.,
    $$Y = A \cdot X + b$$
    where, $Y \in R^{M*N}$, $A \in R^{M*K}$, $X \in R^{N*K}$ & $b \in R^N$

    notice that $b \notin R^{M*N}$. the vector $b \in R^N$ must be broadcast into a matrix as
    $B = \begin{bmatrix} b \\ b \\ . \\ . \\ . \\ b \end{bmatrix} \in R^{M*N}$

    in my implementation of `void kernels::gemm(...)` i had not broadcast $b$, which resulted in odd output, i.e., the program was wrong.

