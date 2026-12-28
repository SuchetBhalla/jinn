# GEMV

## Analysis

**objective:** perform GEMV with avx512

**GEMV:** $$y= A \cdot x + b$$

where

$$A \in R^{M*N}$$

$$x \in R^N$$

$$b, y \in R^M$$


$$M, N \in Z^{++}$$

**constraint:** my processors lack computational hardware for f16 arthimetic. i must convert f16 to f32; during computation

**assume:** that all data is f16
- in RAM, 1 cache line contains 32 f16 numbers
- due to the constraint, I must map: 32 f16 -> 32 f32
    - this uses 2 ZMM registers

**detail:** in GEMV, each row of the matrix $A$ is read once, but the vector $x$ is read $M$ times. 

**objective:** Minimize re-reading $x$.

**process:**
1.  1. read 1 cache line of $x$, i.e., 32 f16 numbers
    2. expand into 2 zmms, i.e., 32 f32 numbers
2.  1. read 1 cache line from $z$ different rows of A.
    2. expand into $2z$ zmms.

3. create $2z$ accumulators to store the $z$ running-inner-products; This operation uses FMA aka Fused Multiplty then Add.

4.  1. reduce $2z$ accumulators into $z$ f32 inner-products.
    2. reduce [precision] to f16.

**Q.** What can $z$ equal?

**A.** total ZMM registers per core = 32

**scenario 1:** Issue $2z$ reads parallelly
    
count of *live* ZMM registers $= 2 (\in x) + 2z * 2 (\in A \text{, accumulartor})$

$$=> 32 - (2 + 4z) >= 0$$

$$=> 30 >= 4z$$

$$=> z <= 30 / 4$$

$$=> z <= 7.5$$

$$=> z = 7$$

**scenario 2:** Issue reads sequentially
    
count of *live* ZMM registers $= 2 (\in x) + 2 (\in A) + 2z (\in acc)$

$$=> 32 - (2 + 2 + 2z) >= 0$$

$$=> 2z <= 28$$

$$=> z <= 14$$

**conclusion:**  Let z = 8, then in 4 iterations i shall get 32 f16 numbers, which i can write as 1 cache line.

Consequently, `kernels::GEMV_NROWS_ILP = 8;`

## Arithmetic Intensity in FLOPs/byte
### of my PC; for f32 numbers

1.  1. Processor: i5-1135G7 @ 2.40GHz, 4 Cores, 8 Logical Processors
    2. [Peak] FLOPS per cycle with AVX512 [but without support for f16 arithmetic]:
        1. 1 ZMM register contains 64 bytes == 16 f32 numbers
        2. 
            - FMA requires 4 cycles to complete. It performs 2 operations: multiplication, addition; which equals 2 FLOPs, i.e., 2 FLOPs / 4 cycles
            - If we can **saturate** the CPU's pipeline with 1 fma instruction per cycle, then we can get 2 FLOPs/cycle
            - [Peak] FMA: 16 [FMA operations on 2 zmm register] * 2 [FLOPs/cycle] = 32 FLOPs/cycle 
    3. FLOPS= [Peak] FLOPs per cycle * Clock speed * Physical Cores * FMA units per core
        
        = 32 * 2.4 GHz * 4 * 1 ---(1)

fact: memory transfers from RAM are independent, of the mechanism which distributes workload across cores

2.  1. RAM: DDR4, Speed: 3.2 GT/s, Slots: 2/2
    2. Memory bandwidth (bytes/sec)= Memory clock * Bus width * no. of channels

        = 3.2 GT/s * 8 bytes * 2 channels ---(2)

3.  [Peak] Arithmetic Intensity = (1) / (2) = 6 FLOPs/byte ---(3)

### of GEMV

1. total DRAM traffic = total bytes accessed

$$= \text{bytes} \in x + \text{bytes} \in y + \text{bytes} \in b + \text{bytes} \in A$$

$$= (N + 2*M + N * M) \text{  f16 numbers  } * 2 \text{  bytes per f16 number}$$

2. total FLOPs = 2 FLOPs per FMA operation * (N numbers per row * M rows)

$$= 2 * M * N $$

3. Arithmetic intensity = (total FLOPs) / (total DRAM traffic)
    $$= \frac{2 * M * N}{2 * (M * N + 2*M + N)}$$
    $$< 1 \text{  FLOP/byte} \tag{4}$$

### Verdict
GEMV's arithmetic intensity / my PC's arithmetic intensity = (4) / (3) $< 1 / 6$
- GEMV's uses atmost $\frac{1}{6}$ th of my PC's computational capacity

Thus, GEMV is not compute-bound on my PC, instead it is memory-bound.