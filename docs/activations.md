# Transcendental functions
## 1. exponentiation: $e^x \text{  } \forall \text{  } x \in R$

$$e^x = 2^{\log_2(e^x)} = 2^{x . \log_2(e)} = 2^y = 2^{\text{ integer } + \text{ fraction}} = 2^{\text{ integer}} \times 2^{\text{ fraction}}$$

detail: $\log_2(e)$ is a constant
- thus $y= x * \log_2(e)$ is 1 multiplication

fact: `int z= int(y);` rounds-off $y$ towards zero, e.g.,
- $+1.2 \to +1$
- $-1.2 \to -1$

consequently, the fractional-part $\in (-1, +1)$

given: that that approximation of a function has lesser error, when the domain is shorter:

**Q.** can we decrease this range?

**Ans.**  yes, we can halve it to $[0, 1)$, if we introduce the branch
```cpp
// store the sign
const bool neg = y < 0;

// y= fabs(y)
y= neg ? -y : y;

// compute an approximation for 2^{fabs(y)}
float approx;

// invert, if the sign was negative
return neg ? 1/approx : approx;
```

### Computing $2^y$
1. calculating the fractional part i.e., $2^{\text{ fraction}}$:
    - computation: use a *minimax polynomial-approximation* to constrain the maximum-error, in the domain $[0, 1)$.
        - it is preferable, to a *Taylor series approximation* [about the pivot 0.5], where the error increases monotonically as the fraction moves away from 0.5.  
    - tool: to generate the coefficients, i used the *fpminimax* algorithm with [Sollya](https://www.sollya.org/)

2. calculating the integeral part: i.e., $2^{\text{ integer}} = 2^z$.

    - computation: use a *bit-trick* on the IEEE 754

    - details:
        - the IEEE 754 format stores `float` using 4 bytes, as
            - sign ($\pm$): at index 31 (the most significant bit)
            - biased-exponent: 8-bits from indices 23 till 30
            - mantissa: the least-significant 23 bits
        - the biased-exponent-bits $\in [0, 255]$, where the numbers $\{0, 255\}$ are reserved for $\pm \{0, \infty\}$
            - The bias is +127; e.g., $-10$ is stored as $+117$
        - for the *bit-trick*, biased $z$ must $\in [1, 254] \implies z$ must $\in [-126, +127]$ i.e., an `int8_t`
            - so, i must clamp $z$ to $[-126, 127]$

    - the *bit-trick*: 
        - given: `int8_t` $\in [-128, +127]$
        1. get the integer: `int32_t z= static_cast<int32_t>(y);`
        2. clamp: `z` to $[-126, 127]$
        3. add bias: `z+= 127;` $\in [1, 254]$
        4. shift these 8-bits,
            - to indices 23 till 30: `z << 23;`
            - detail:
                - `z` is `int32_t`: the 9th bit (which was `0`, due to step 2) has become the 32nd bit 
                - bits 0 till 22 are all `0`
        5. interpret `z` as `float32_t` via `reinterprt_cast<float>(z);`. done.



