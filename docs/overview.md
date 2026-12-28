### 1. common::

1. aligned_ptr: creates an arena,
    - whose, 64 | base-address
    - which is padded with [extra] bytes to occupy cache-lines completely; 1 cache-line == 64 bytes
    - this enables SIMD & multi-threading
    - utility: all tensors (which compose the computational-graph) use it
2. GEMM_R: every tensor with >= 2-dimension is padded with rows, so that 4 | the total no. of rows (when summed across [all] dimensions).
    - utility: 

the padded-bytes are set to `0x00`. this suppresses all linear-operations. non-linear kernels (such as $e^x$) must [recognize &] map padded-bytes [back] to `0x00`.

#### utility
1. aids
    - AVX512 intrinsics, by optimizing data-transfer & preventing scalar-tails in all *kernels*,
    - *multiprocessing*, by preventing *cache-line bouncing* due to *false sharing*,
2. enables kernels which perform GEMM to be simple, i.e., the code does not have to account for *tails*, i.e., limit-memory access.
    - refer: section #1 in [docs/lessons.md](./lessons.md)

### 2. gguf::

reads the the LLM from the *.gguf* file i.e., LLM's metdata + tensors' metadata + tensors' data.
- GGUF uses 32-byte alignment, whereas i use 64-byte alignment [to aid AVX512 intrinsics]
- so i increase the amount of padding b/w subsequent tensors' data, when reading the tensors into RAM

### tensor::
each tensor has this layout: {columns, rows, matrices, tensors}. The elements of each row are in contiguous memory to aid the computation of inner-product, rms normalization, softmax, etc.

### 3. arch::

used to organize tensors in the *.gguf* file into an architecture, as such
```
LLM    = |                                           |     
Tensors= | t | t | t | t | t | t | t | t | t | t | t |
Blocks =     |-----B-----|-----B-----|-----B-----|
```
### 4. kvcache::
creates the KVCache [i.e., 2 arenae], to store K & V embeddings, of tokens which compose the conversation aka the *context*.

### 5. kernels::
1. contains the mathematical-kernels, for
e.g., GEMM, GEMV, flash gqa (gemv & gemm), RoPE, exponentiation, SiLU, etc.

2. written to
    - use *Instruction Level Parallelism* via AVX512 instrinsics, for `aligned_ptr` data, i.e., with 64 | base-address & padded to occupy a cache line.
        - with the padded-bytes set to 0; to aid linear & reduction-operations e.g., inner-product
    - use multithreading
    - retain data in a specific cache (either L1 or L2); L3 is shared amongst the cores
        - the cache can be changed by changing parameters in *include/kernels.hpp* such as: `GEMV_NROWS`, `GEMM_NROWS_Q`, `GEMM_NROWS_KV`, etc.

3. details:
    - sub-normal floats are treated as 0, to aid SIMD [on x86 CPUs]. refer: function: *kernels::discard_denormals()* fpath: *src/kernels.cpp*
    - GEMV: threads synchronize; via reduction-operations
    - GEMM: threads perform independent work, thus do not require synchronization
    - RoPE: is written to operate on an entire qkv head of Qwen2.5 0.5B i.e., 64 [contiguous-] f32 numbers
    - multithreading: some kernels are adaptive i.e., workload is distributed automatically across threads based on the no. of {rows, elements} in that tensor
    - exponentiation: is approximated with a minimax-polynimial of degree 6; coefficients were computed with [Sollya](https://www.sollya.org/). refer: *sollya/1_find_degree.sollya*
        - **note** on non-linear operations: exponentiation maps: 0 -> 1
        - issue: the padded-bytes were set to 0. This will corrupt subsequent reduction-operations.
        - Thus non-linear operayons must [recognize &] map padded bytes [back] to 0.
        - this was not required in the current kernels, since all vectors which were transformed [via non-linear operations] had 64 | dimension.

### 6. dispatcher::
[identifies &] maps: tensor -> kernel, i.e., the kernel which can compute the data for this tensor from its source-tensors.

### 7. node::
each node [in the DAG] comprises: {tensor, kernel}; the tensor is computed [on-demand] through the kernel [from its source-tensors].

design choice: given an LLM, its DAG is known, i.e., the sequence of operations is known.
thus a kernel is stored per node.

### 8. threadpool::
creates a persistent threadpool, with 4 threads to utilize the 4 physical cores [of my laptop]. 
- the threads' affinities are set to distinct physical cores, to aid parallel-processing.
- A [barrier](https://en.cppreference.com/cpp/thread/barrier) is used to rest inactive-threads [to sleep], rather than occupy a CPU; enables an accurate measurement of core utilization & permits CPU usage by other processes, e.g., whilst the user types a prompt or reads the LLM's response.

### 9. cgraph::
creates the computational graph [i.e., a Directed Acyclic Graph] & acquires the corresponding arena.
- [with or without multithreading,] 1 node is computed at a time. thus, [during a *forward pass*,] 1 node is made available to the persistent threadpool

### 10. dsa::
contains custom data-structures to aid *sampling*

### 11. sampler::
to sample a token from the generated logits.

Available hyperparameters: *presence_penalty, repetition_penalty, top_k, temperature, top_p, min_p*

### 12. tokenizer::
to convert natural-language into *tokens*. procedure, to:
- *tokenize*:
    1. *parse*: segregate the *prompt* into disjoint-pieces [of text], where each piece is:
        - either normal-text (token_type 1)
        - or control-tokens (token_type 3, 4)
        - refer: [ggml-org](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md?plain=1)
    2. *chunk*: split normal-text [into chunks (of text)] using a regex; which is specific to the LLM ['s architecture]
        - refer: [HuggingFace: Tokenization for Qwen2](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/tokenization_qwen2.py)
    3. *encode*:
        - given: a *prompt*, which is assumed to be a valid [utf-8](https://stackoverflow.com/questions/1543613/how-does-utf-8-variable-width-encoding-work) sequence.
        - encoding: map: [given] utf-8 sequence == bytes -> Unicode codepoints -> [new] utf-8 sequence
            - detail: map: 1-byte -> 2-byte Unicode codepoint -> {1, 2}-byte utf-8 sequence
            - objective of the first mapping: A byte-stream can include *problematic* bytes as characters, e.g., null `0x00: ''`, space `0x20: ' '` (which is a delimiter in `tokenizer.ggml.merges`), etc. Map each problematic byte to a 2-byte Unicode codepoint.
            - objective of the second mapping: map: [the 2-byte] Unicode codepoint -> {1, 2}-byte UTF-8 sequence
        - e.g.,
            - input : `My name is Suchet Bhalla.\n`
            - output: `MyĠnameĠisĠSuchetĠBhalla.Ċ`
        - justification: The *.gguf* file stores encoded-tokens
    4. *tokenize*: map: `string` token -> `uint32_t` token's ID
- *detokenize*: 
    - overview: map: `uint32_t` -> utf-8 sequence
        - detail: map: `uint32_t` -> tokens == utf-8 sequence [where each symbol has {1, 2}-bytes] -> 2 byte Unicode codepoints -> utf-8 sequence

### 13. platform::
serves as a platform, to make [programs which define] LLMs [' architecture & DAG] available to the *engine*.

### 14. engine::
it is the orchestrator of all the [above] modules

