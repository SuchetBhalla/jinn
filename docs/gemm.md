**Pre-requisite:** [./gemv.md](./gemv.md)

# GEMM

**Objective:** to compute $C= A.B^T$

where,

$$A \in R^{M*K}$$
$$B \in R^{N*K}$$
$$C \in R^{M*N}$$
$$M, N, K \in Z^{++}$$

## 1. Register-budget

**Q.** How many elements of $C$ can I compute parallelly [via ILP]?

i.e., 

**Q.** How many *live* ZMM registers can I use in the following kernel?

`micro_gemm<RM, RN>(A, B, C)`

where,
- RM = no. of rows of A
- RN = no. of rows of B
- RM * RN = the no. of live accumulators; to store the running-inner products

**Ans.**

**constraint:** total # of ZMM registers = 32

**analysis:**

$$RM + RN + RM * RN \leq 32 \tag{1}$$

comment: $\exists$ 2 variables but 1 equation

1. Symmetric case:

Let, x = RM = RN

$$\implies 2x + x^2 \leq 32$$

$$\implies x^2 + 2x - 32 \leq 0$$

Using the quadratic-formula:

$$x \leq \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$$

$$ x \leq \frac{-2 \pm \sqrt{4 - 4 * 1 * (-32)}}{2}$$

$$ \leq \frac{-2 \pm 2 * \sqrt{1 + 32} }{2}$$

since $$\sqrt{33} \in (5, 6) \text{ ,  } x \in Z^{++}$$

$$\implies x \leq -1 + 5 = 4$$

Let us substitute $x = 4$ in (1)

$$L.H.S. = 8 + 16 = 24 \leq R.H.S. = 32$$

- **tradeoff:**
    1. con: 8 [out of 32] ZMMs remain unused.
    2. This generates 4 * 4 = 16 f16 elements of the matrix $C$, where sets of 4 f16 numbers are contiguous. Given that: 4 f16 numbers occupy **8** bytes
        - pro:
            - easy to eliminate *cache line bouncing*: **8** is a factor of 64, thus writes by a thread, **can** be contained to a cache line; prevents *false-sharing*
        - con:
            - more *memory traffic*: 1 store instruction writes to $\frac{1}{8}$ th of a cache line `---(2)`

2. Asymmetric case:

Let RM = 4 in (1) 

$$\implies 4 + RN + 4 * RN \leq 32$$

$$\implies 5*RN \leq 28$$

$$\implies RN \leq \text{floor}(28/5)$$

$$\implies RN \leq 5$$

This would utilize: 4 + 5 + 4 * 5 = 29 ZMM registers.

- **tradeoff:**
    1. **pro:** 3 ZMMs remain unused i.e., effective utilization of computing hardware.
    2. **con:** This generates 4 * 5 = 20 f16 elements of the matrix $C$, where sets of 5 are contiguous. Given that: 5 f16 numbers occupy 10 bytes & 1 cache line comprises 64 bytes,
        - LCM(10, 64) = 320 bytes = 5 cache lines
        - this case **creates the constraint** that each thread be allocated $320 \text{ bytes } / 2 \text{ bytes per f16 number } = 160$ contiguous columns of $B^T$, to prevent [*cache line bouncing* due to] *false-sharing*. `---(3)`

    - **mitigation:** Instead, let RM= 5 & RN = 4. This generates 20 f16 elements, where sets of 4 are contiguous.

## 2. Tiling aka Blocking

### cache info

```bash
$ lscpu | grep -i cache
L1d cache:                               192 KiB (4 instances)
L1i cache:                               128 KiB (4 instances)
L2 cache:                                  5 MiB (4 instances)
L3 cache:                                  8 MiB (1 instance)
```
i.e., sizeof:
- L1 cache: 48 KiB per core
- L2 cache: 1.25 MiB per core
- L3 cache is shared amongst the 4 [physical-]cores

### Tile's size: to benefit from {L1, L2} caches

**analysis:**

I know that
- A, B, C are matrices
- dimensionality of an embedding $K$= 896
- Accessing L2 is faster than L3
- L2 is private to each core, whereas L3 is common to all [cores]

**Q.** where in the memory-hierarchy, do matrices $A$ & $B$ lay [i.e., in L2/3 cache or RAM], when i perform $C = A.B^T$ with the kernel *micro_gemm<RM, RN>(A, B, C)*?

**Ans.**

```python
for m in range(0, M, RM):
    for n in range(0, N, RN):
        micro_gemm<RM, RN>(A, B, C)
```

Assumption: all data is f16
$$\text{sizeof(A)} = 2 \text{  bytes} * K * M$$
$$= 2 * 896 * M$$

$$\text{sizeof(B)} = 2 * K * N$$
$$= 2 * 896 * N$$

1. To fit into [the] L2 cache [of a core],
$$2 * 896 * (M + N) \leq \frac{5}{4} * 2^{20}$$
$$M + N \leq \frac{5 * 2^{20}}{4 * 2 * 896}$$
$$R.H.S. = \frac{5 * 2^{20}}{4 * 2 * 128 * 7}$$
$$= \frac{5 * 2^{20}}{2^2 * 2^1 * 2^7 * 7}$$
$$= \frac{5 * 2^{20}}{2^{10} * 7}$$
$$= \frac{5 * 2^{10}}{7}$$
$$\implies M + N \leq \frac{5 * 2^{10}}{7} \tag{4}$$
Let, $M = N$
$$\implies 2*M \leq \frac{5 * 2^{10}}{7}$$
since, $$M, N \in Z^{++}$$
$$\implies M \leq \text{floor}(\frac{5 * 2^9}{7})$$
$$\implies M \leq 365$$

Given that the context-window of *Qwen2.5 0.5B* can comprise 32,768 tokens ($= 2^{15}$) `---(5)`,

$$\text{\& } M \leq 1.1\% \text{  of  } 2^{15}$$

**conclusion:** [During the prefil phase, $A$ & $B$ are query & key matrices.] When M > 365 tokens, $A$ & $B$ shall not be streamed from the L2 cache.

2. To fit into the [common] L3 cache,

$$2 * 896 * (M + N) \leq 8 * 2^{20}$$
Let, $M = N$

$$\implies M \leq 2340$$

given (5),

$$M \leq 7.1\% \text{  of  } 2^{15}$$

**conclusion:** $A$ & $B$ shall be streamed from the
- L3 cache, in the inital conversation
- RAM, thence

### Resolution

To ensure that the matrices $A$ & $B$ reside in the L2 cache [of a core] whilst computing $C = A.B^T$, i shall only-load into it *live sub-matrices* aka *tiles* or *blocks*.

```python
# Read a block of A which fits into the L2 cache
for m_block in range(0, M, TILE):
    # Read a block of B which fits into the L2 cache
    for n_block in range(0, N, TILE):
        # now we stream A[m_block] & B[n_block], directly from L2 cache
        
        for m in range(m_block, m_block + TILE, RM):
            for n in range(n_block, n_block + TILE, RN):
                micro_gemm<RM, RN>(A, B, C)
```

**Q.** what shall the TILE's size be?

**Ans.** 

In `(4)`, substitute M = N = TILE

$$\implies TILE \leq 365$$

## 3. Multi-threading

**fact:** *tiles* [i.e., sub-matrices] shall be distributed amongst threads

**objective:** to prevent *cache-line bouncing* [due to *false sharing*], threads must write to mutually-exclusive cache-lines

1. With RN = 4

From `(2)`, to write to 1 cache line, 1 thread must operate on RN * 8 = 32 consecutive-columns of $B^T$

$\text{ TILE} \mod{32} = 0 \implies \text{max( TILE )} = 352 \leq 365$

2. With RN = 5

From `(3)`, 1 thread must be allocated 160 consecutive-columns of $B^T$

Thus, $ \text{ TILE} \mod{160} = 0 \implies \text{max( TILE )} = 320 \leq 365$

# Arithmetic intensity

1. Computation (measured in FLOPs): ($M$ rows of A * $N$ rows of B * $K$ which is the inner-dimensoin of A & B) numbers * $2$ FLOPs per FMA operation
$$= M * N * K * 2$$

2. Memory traffic (measured in bytes): total bytes accessed 
$$= \text{bytes} \in A + \text{bytes} \in B + \text{bytes} \in C$$
$$= (M*K + N*K + M*N) \text{  f16 numbers  } * 2 \text{  bytes per f16 number}$$

3. Arithmetic Intensity (A.I.) (measured in FLOPs/byte) = Computations / Memory traffic

$$A.I. = \frac{2 * M * N * K}{2 * (M*K + N*K + M*N)}$$
$$= \frac{M * N * K}{M*K + N*K + M*N}$$

Let M = N

$$A.I. = \frac{M^2 * K}{2*M*K + M^2} \tag{6}$$

We know that K = 896

1. Case $M = K$:
    $$(6) = \frac{K^3}{3K^2} $$
    $$= K / 3$$
    $$= 298.7 \text{   FLOPs/byte}$$

2. Case $M > K$: Let $M = x * K$ where $x \in Z^{++}$
    $$(6) = \frac{x^2 * K^3}{2*x*K^2 + x^2*K^2}$$
    $$= \frac{x * K}{2 + x}$$
    $$\lim_{x \to \infty} A.I.=  K \text{   FLOPs/byte}$$
    $$= 896 \text{   FLOPs/byte}$$

3. Case $M < K$: Let $K = x * M$ where $x \in Z^{++}$
    $$(6) = \frac{x * M^3}{2*x*M^2 + M^2}$$
    $$= \frac{x * M}{2*x + 1} \tag{7}$$
    $$\lim_{x \to \infty} A.I. = M / 2$$
    1. For $M = 1$ (i.e., GEMV) $\implies x = K$
    $$A.I. = \frac{K}{2 * K + 1} \sim 0.5 \text{   FLOPs/byte}$$
    2. For $M= 64 \implies x = 14$; dimension of every qkv head == 64 
    $$A.I. = 896/29$$
    $$A.I. = 30.9 \text{   FLOPs/byte}$$

### A.I. of my PC

**src:** [./gemv.md](./gemv.md)

$$A.I.= 6 \text{   FLOPs/byte}$$

---

**Q.** For the "case $M < K$", when does the A.I. of GEMM exceed 6 FLOPs/byte?

**Ans.** From (7),

$$6 \leq K / (2 * x + 1)$$
$$2 * x + 1 \leq K / 6 $$
$$x \leq \{(K / 6) - 1\}/2$$
For K = 896
$$x \leq 74.2$$
Since,
$$K = x * M$$
$$\implies M = K / x$$
$$M >= 896 / 74.2$$
$$M >= 12.1$$

[During the prefil phase, $A$ & $B$ are query & key matrices.] When the *context* exceeds 12 tokens, GEMM becomes compute-bound on my PC.

**conclusion:** GEMM is compute-bound on my PC.

