# Language Models

1. on the *attention mechanism*

- formula:
$$\alpha= \text{softmax}(K \cdot q / \sqrt{d})$$

$$o= V^T \cdot \alpha$$

where

   $$\alpha \in R^t$$

   $$o, q \in R^d$$

   $$K, V \in R^{t \times d}$$

namely,
   - q k v: query, key, value vectors
   - Q K V: query, key, value matrices
   - $\alpha$ distribution of $q$'s attention across $K$
   - $o$ output-vector



observation: the output-vector $o$ [of each transfomer-block] is a convex-sum of the value-vectors of that transfomer-block, thus $o \in$ the convex-hull of those value-vectors.

```
   v---------v            v= value-vector
  /           \           o= output-vector
 /         o   \
v               v
 \             /
  \           /
   v---------v
```

- the mechanism displaces the input-token's value-vector to align with **existing** value-vectors $\in$ conversation aka context

- $\implies$ the attention-mechanism cannot generate value-vectors $\notin$ the conversation
- $\implies$ the objective of the remaining-architecture is to map the final output-vector $o$ [outside the convex-hull] onto any token in the LLM's vocabulary 
   - fact: the output logits: the metric of proximity b/w the final-embedding [output from the penultimate layer of the LLM] & the LLM's vocabulary is: cosine-similarity

2. on explainable generation

**Q.** Do we want dimensions to represent disjoint concepts?

E.g., 
[King – Man + Woman = Queen](https://www.technologyreview.com/2015/09/17/166211/king-man-woman-queen-the-marvelous-mathematics-of-computational-linguistics/)

**Ans.**

incentive: language models become explainable

counter-incentive: un-used $d$-dimensional space

Suppose, yes.

**Q.** Do we want dimensions to be: *orthogonal* or *correlated*?

**Ans.**

~ two dimensions are *orthogonal*: if moving along one, does not change my coordinate along the other.

~ two dimensions are *correlated*: if moving along one, changes my coordinate along the other.

comment: orthogonality is simpler to explain; because of fewer moving parts.

**Q.** What is the consequence of orthogonality?

**Ans.** The inner-product b/w ortho-normal vectors $\in \{0, 1\}$.

Consider ortho-**normal** vectors,

$$q = \begin{bmatrix} 1 && 0 && 0 && 0\end{bmatrix}$$

$$K = \begin{bmatrix}
1 && 0 && 0 && 0 \\
0 && 1 && 0 && 0 \\
0 && 0 && 1 && 0 \\
0 && 0 && 0 && 1
\end{bmatrix} = V$$

The distribution of $q$'s attention is

$$\alpha = \begin{bmatrix} 0.35 && 0.22 && 0.22 && 0.22\end{bmatrix}$$

This is also the output-vector.

comment: the attention-mechanism fails to concentrate $q$'s attention to $K[0]$.

cause: $e^0 = 1$

as dimensionality increases, $\alpha \to$ uniform-vector.

**conclusion:**  enforcing ortho-normality [across all dimensions] is detrimental to the *attention mechanism*.

To concentrate attention, we want that inner-products [b/w a query & its keys] exhibit the skew in the [U-quadratic-distribution](https://en.wikipedia.org/wiki/U-quadratic_distribution), depending upon relevance.

Thus, we want a correlation b/w dimensions.
