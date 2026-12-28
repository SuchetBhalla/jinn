#pragma once
#include "architecture.hpp"
#include "tensor.hpp"

namespace cgraph{
    struct KVCache{
        // members
        const uint32_t
            n_context,  // max. sequqence length
            n_blocks,   // # of transformer-blocks [in this model's archotecture]
            n_q_heads,  // # of query-heads per query-embedding
            n_kv_heads, // # of kv heads per kv-embedding
            group_size, // # of q heads per kv head
            dim_q,      // dimension of the q embedding
            dim_head,   // dimension of each qkv head
            dim_kv;     // dimension of each kv embedding
        
        const tensor::DTYPE   dtype;    // dtype of the kv embeddings in the cache; i assume that both k & v have the same dtype
        const uint64_t sizeof_dtype;    // # of bytes required by each element of kv, in the cache
        
        const uint64_t
            nb_block,   // size in bytes, of the K/V cache, per [transformer-]block
            nb_cache;   // [total] size in bytes, of the K/V cache
            //stride;   // # of bytes b/w consecutive k or v heads [within in the KV cache] 
        
        common::aligned_ptr cache_k, cache_v; // pointers to KV cache
        //uint32_t n_keys{0}, n_values{0};    // the current # of key, value vectors in the cache

        // methods
        KVCache(arch::Architecture const&);
        ~KVCache();

        tensor::DTYPE get_dtype(arch::Architecture const&);

        //void increment_keys(  uint32_t n= 1);
        //void increment_values(uint32_t n= 1);
    };
}