Given a function $f(x)$, i wish to approximate it with a polynomial $p(x)$ over an interval $[a, b]$

comment: i may exclude the end-points

$$p(x)= c_0 + c_1 * x + c_2 * x^2 + ... + c_n * x^n$$

## objective

$$\min_{p \in P} \max_{x \in [a, b]} | f(x) - p(x) |$$

where $P$ represents the (n+1)-dimensional space of [all] polynomials

## analysis

1. $\exists$ n+1 coefficients

2. let us define an error-function: $$e(x) = f(x) - p(x) \tag{1}$$

i want to constrain the maximum error over this domain, i.e, $$| e(x) | \leq  E \; \forall \: x \in [a, b]$$

$\exists$ n+2 unknowns = {n+1 coefficients, $E$}

3. let us select n+2 points $\vec{x} = \{x_0, x_1, ... x_{n+1}\} \in [a, b]$ to get n+2 equations.

let us select the points such that $x_i < x_j \; \forall \; i < j$ where $i, j \in Z^+$.

comment: this creates n+2 linearly independent equations

- todo: read proof

- intuition:

    $$g( a.x_0 + b.x_1 ) = a.g(x_0) + b.g(x_1)$$

    is a property of linear functions, but $f$ is a non-linear function of $x$


4. create the linear system.

    eq. `(1)` $\rightarrow p(\vec{x}) + e(\vec{x}) = f(\vec{x})$
    - where dim($\vec{x}$) = n + 2

    i shall impose 2 constraints on this linear system:
    1. the $| e(x) |$ equals E at these points
    2. the sign of $e(x)$ alternates b/w consecutive points, aka it equi-oscillates


    $$p(\vec{x}) + (-1)^j*E = f(\vec{x})$$

    where $j \in [0, n+1]$

    this equals

    $$c_0 + c_1 * \vec{x} + c_2 * \vec{x}^2 + ... + c_n * \vec{x}^n + e(\vec{x}) = f(\vec{x})$$

    $$\begin{bmatrix} \vec{1} & \vec{x} & \vec{x}^2 & \dots & \vec{x}^n & -1^j \end{bmatrix} \cdot \begin{bmatrix} c_0 \\ c_1 \\ c_2 \\ \vdots \\ c_n \\ E\end{bmatrix} = f(\vec{x})$$

    where $\vec{x} = \{x_0, x_1, ... x_{n+1}\} \in [a, b]$
    
     this creates the linear system

    $$A.\vec{c} = \vec{b}$$

    where,
    - $A \in R^{N \times N}$
    - $\vec{b}, \vec{c} \in R^N$
    - N = n+2

## Remez algorithm
1. solve this linear system, to get values for the [n+1] coefficients & $E$
    
    $\vec{c} = A^{-1} \cdot \vec{b}$

    a simpler method [than computing the inverse]: use LU factorization to map: $A \rightarrow L \cdot U$
    where, $A, L, U \in R^{N \times N}$
    - comment: to perform *LU decomposition*, use *Gaussian elimination*


    $$L \cdot U \cdot \vec{c} = \vec{b}$$
    
    let, $$\vec{d}= U \cdot \vec{c} \tag{2}$$

    $$L \cdot \vec{d} = \vec{b} \tag{3}$$

    equations `2` & `3` are easier to solve because both $L$ & $U$ are in *row echelon form*.

    this yields a vector for $\vec{c}$.

2. scan the domain, to compute the error in the approximation $e(x)$
    1. compute it on a fixed grid, i.e., `errors= [ (x, e(x)) for x in range(a, b, delta)]`
    2. at the extrema in `errors`, use *Newton's method* to converge onto [the points of] local-extrema in $[a, b]$

3. 1. if $| e(x) | \leq E \; \forall \; x \in [a, b]$, then i have the desired approximation of $f(x)$
    2. else,
        1. modify $\vec{x}$ to include the [new] points of extrema; $\dim( \vec{x} )$ remains n+2
        2. go to step 1

## initialization

Rather than select uniformly spaced points in $[a, b]$ to learn $\vec{c}$, use *Chebyshev nodes*; as this ameliorates *Runge's phenomenon*.

principle: we select more points near the 2 ends of the interval, and fewer in the middle. 

idea: let the domain be $[-1, 1]$

imagine a semi-circle on it. move along the arc in steps of $\theta$, and project these points onto the x-axis. this achieves the objective.

$$x_i = \frac{a+b}{2} - \frac{b-a}{2} * \cos \left( \frac{k*\pi}{n+1} \right)$$
where $k \in [0, n+1]$

This set is called the *Chebyshev-Lobatto points*.

- to exclude the a & b, i.e., set the domain as (a, b), use

$$x_i = \frac{a+b}{2} - \frac{b-a}{2} * \cos \left(\frac{\{2*k + 1\} * \pi}{2*\{n+2\}} \right)$$
where $k \in [0, n+1]$









