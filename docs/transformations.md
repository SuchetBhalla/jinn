# RoPE : Rotary Positional Embedding
### Reference: [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)

Context: During the self-attention mechanism, a query $q_i \in R^d \text{,  } \forall i \in Z^{++}$ *attends* to all preceding keys $k_j \in R^d \text{ , } \forall j \in [0, i]$.

Utility: We wish to embed into each inner-product $q_i \cdot k_j$, information about the [relative-distance b/w] positions $i$ & $j$ of the query & key vectors.

How: We achieve this by multiplying the query & keys with sinusoidal-functions; instead of adding positional-vectors. Side note: both the stated transformations are linear [functions of $q_i$ & $k_j$].

Math:
1. Let, $x_m$ = token at position $m$

Then, the query & key vectors are 
$$q_m = f_q(x_m) \text{,  } k_m = f_k(x_m)$$

where

$$f_{a : a \in \{q, k\}}(x) = W_a.x + b_a$$

2. RoPE: $$g_a(x_m, m) = R^d_{\{\theta, m\}}.f_a(x_m)$$

where,
- $R^d_{\{\theta, m\}}$ is defined in section *3.2.2 General form* of the [reference](#reference-roformer-enhanced-transformer-with-rotary-position-embedding)
- $\theta$ is a constant & $m \in Z^{++}$

3. Finally, $$q_i.k_j = f_q(x_i) .f_k(x_j)$$
is replaced with
$$g_q(x_i, i) . g_k(x_j, j)$$