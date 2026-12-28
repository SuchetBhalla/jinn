 ## Attention

- prelude:

    - given:
        - an embedding $x \in R^D$ where $D \in Z^{++}$
        - of a token which occurs at position $i \in Z^+$ in the *context window* of the LLM
    - projection: create $q, k ,v$ embeddings
$$q= \text{RoPE}(W_Q \cdot x + b_Q)$$
$$k= \text{RoPE}(W_K \cdot x + b_K)$$
$$v= W_V \cdot x + b_V$$

where, RoPE = [Rotary Position Embedding](https://arxiv.org/abs/2104.09864) is used to embed positional-information into the generated-embeddings, as a function of $i$

1. distribution of attention

$$\alpha= \text{softmax}(K.q / \sqrt{d})$$

where,

d = dimension of the query, key & value vectors

$$d \in Z^{++}$$

$q$ = query-vector for the token at position $i$

$$q \in R^{d}$$

$\{k^j, v^j\}$ = {key, value} vectors for the token at position $j$

$$k^j, v^j \in R^{d} \text{ } \forall \text{ } j \in [0, i]$$

$\{K, V\}$ = are {key, value}-matrices, which contain the corresponding vectors $\forall i+1$ tokens. 

let, $t= i +1$

$$K, V \in R^{t \times d}$$

$\alpha =$ distribution of query $q$ 's attention across all keys $k^j$

$$\implies \alpha \in R^t$$

$$= \begin{matrix} [\alpha^0 & \alpha^1 & \alpha^2 & ... & \alpha^i ]\end{matrix}$$

$$ \sum^i_{m=0}\alpha^m = 1$$

which is due to that application of softmax.

2. output vector

$$o = V^T \cdot \alpha$$

where,
$$o \in R^{d}$$

## Grouped Query Attention
#### refer: [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

Principle: 1 pair of key-value *heads* (aka sub-vectors) attends to multiple query-heads.

Algebra:

1. Distribution of attention

-

$$k^j = \begin{bmatrix} k^j_0 & k^j_1 \end{bmatrix} \in R^{2d}$$

$$q = \begin{bmatrix} q_0 & q_1 & q_2 & q_3 \end{bmatrix} \in R^{4d}$$

where 
$$q_m, k^j_m \in R^d \text{ , } m \in Z^+$$

$q_m, k_m, v_m$ are called heads

$d$ is the dimension of 1 head

-

$$\text{gq}(q, k^j) = \begin{bmatrix} q_0.k^j_0 & q_1.k^j_0 & q_2.k^j_1 & q_3.k^j_1 \end{bmatrix}$$

$$= \begin{bmatrix} e^j_0 & e^j_1 & e^j_2 & e^j_3 \end{bmatrix} \in R^4$$

where $.$ signifies inner product


-

$$K = \begin{bmatrix} k^0_0 & k^0_1 \\ k^1_0 & k^1_1 \\ k^2_0 & k^2_1 \\ . & . \\ k^i_0 & k^i_1 \end{bmatrix} \in R^{t * 2d}$$

$$K = \begin{bmatrix} K_0 & K_1 \end{bmatrix} \in R^{t * 2d}$$

where
$$K_m= \begin{bmatrix} k^0_m \\ k^1_m \\ k^2_m \\ . \\ k^i_m \end{bmatrix} \in R^{t * d}$$

$$\forall m \in \{0, 1\}$$

- 

$$\text{gq}(q, K) = \begin{bmatrix} K_0.q_0 & K_0.q_1 & K_1.q_2 & K_1.q_3 \end{bmatrix}$$

$$\text{gq}(q, K) = \begin{bmatrix} q_0.k^0_0 & q_1.k^0_0 & q_2.k^0_1 & q_3.k^0_1 \\
                          q_0.k^1_0 & q_1.k^1_0 & q_2.k^1_1 & q_3.k^1_1 \\
                          q_0.k^2_0 & q_1.k^2_0 & q_2.k^2_1 & q_3.k^2_1 \\
                          . & . & . & . \\
                          q_0.k^i_0 & q_1.k^i_0 & q_2.k^i_1 & q_3.k^i_1 \\
\end{bmatrix}$$

$$= \begin{bmatrix} e^0_0 & e^0_1 & e^0_2 & e^0_3 \\
                    e^1_0 & e^1_1 & e^1_2 & e^1_3 \\
                    e^2_0 & e^2_1 & e^2_2 & e^2_3 \\
                    . & . & . & . \\
                    e^i_0 & e^i_1 & e^i_2 & e^i_3 \\
\end{bmatrix} \in R^{t*4}$$

To compute the distribution of query-head's attentions across $K_m$, apply softmax over time, i.e., per column.

$$\alpha= \text{softmax}(\text{gq}(q, K)/\sqrt{d}\text{  })$$

$$= \begin{matrix} [\alpha_0 & \alpha_1 & \alpha_2 & \alpha_3] \end{matrix} \in R^{t * 4}$$

where

$$\alpha_m \in R^t \text{  } \forall m \in [0, 3]$$

-

$$V = \begin{bmatrix} V_0 & V_1  \end{bmatrix} \in R^{t * 2d}$$
where
$$V_m = \begin{bmatrix} v^0_m \\ v^1_m \\ v^2_m \\ . \\ v^i_m \end{bmatrix} \in R^{t*d}$$

$$\forall m \in \{0, 1\}$$

2. The output vector is computed as,

$$ o = \begin{bmatrix} V_0^T.\alpha_0 & V_0^T.\alpha_1 & V_1^T.\alpha_2 & V_1^T.\alpha_3  \end{bmatrix}$$

$$\implies o \in R^{4d} $$

notice: that the query & output vector have the same dimensionality.