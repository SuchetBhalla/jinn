1. Tokenization: string to token IDs. creates a vector **x** $\in Z_+^N$
2. Embedding lookup: Map **E** $\in R^{V*d}$: token IDs **x** $\in Z_+^N$ -> Embedding $H^0 \in R^{N*d}$
3. Transformer: $\exists$ 24 blocks. Iterate over each block. For $L$ in range(24):
    1. Layer Normalization & Hadamard-product with ATTN_NORM: $A^L= RMSNorm(H^L) \odot W_{ATTN\_NORM}$
    2. Attention mechanism:
        1. projections:
            - $Q= A^L . W_q + b_q$
            - $K= A^L . W_k + b_k$
            - $V= A^L . W_v + b_v$
        2. RoPE:
            - $Q_{rot}= ApplyRoPE(Q)$
            - $K_{rot}= ApplyRoPE(K)$
        3. Append to layer $L$'s KV cache: $K_{rot}$ & $V$
        4. GQA:
            - $Scores= Q_{rot}.K_{rot}^T / sqrt(d_k) + M$
            - Attention-Weights = softmax(Scores)
            - Context =  Attention-Weights . V
    3. Output-Projection & Residual addition: 
        - O= Context.$W_o$
        - $H_1^L = H^L + O$
    4. Layer Normalization & Hadamard-product with FFN_NORM:  $B^L= RMSNorm(H_1^L) \odot W_{FFN\_NORM}$
    5. SwiGLU MLP:
        - $Up= B^L.W_{up}$
        - $Gate= SiLU(B^L.W_{gate})$
        - $FFN_{hidden}= Gate \odot Up$
        - $FFN_{out}= FFN_{hidden} . W_{down}$
    6. Residual addition: $H^{L+1}= H_1^L +  FFN_{out}$
4. Layer Normalization & Hadamard-product with OUTPUT_NORM: $S= RMSNorm(H^{24}) \odot W_{OUTPUT\_NORM} \in R^{N*d}$
5. Language Model Head: Map **E** $\in R^{V*d}: S \in R^d -> Logits \in R^V$
    - Project the final token's representation to the vocabulary[-space].
6. Sampling / Argmax: Apply temperature, top-k, top-p filtering, sample the next token ID (aka prediction) $x_{N+1}$
