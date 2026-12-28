#include "kvcache.hpp"

namespace cgraph{

    KVCache::KVCache(arch::Architecture const& arch) :
        n_context(arch.metadata.context_length),
        n_blocks(arch.metadata.n_blocks),
        n_q_heads(arch.metadata.n_heads),
        n_kv_heads(arch.metadata.n_kv_heads),
        group_size(n_q_heads/n_kv_heads),
        dim_q(arch.metadata.n_emb),
        dim_head(dim_q/n_q_heads),
        dim_kv(dim_q/n_q_heads * n_kv_heads),

        dtype(get_dtype(arch)),
        sizeof_dtype(static_cast<uint64_t>(tensor::get_size(dtype))),
        
        nb_block( common::pad_bytes( sizeof_dtype * dim_kv * common::pad(n_context           , common::GEMM_R)) ),
        nb_cache( common::pad_bytes( sizeof_dtype * dim_kv * common::pad(n_context * n_blocks, common::GEMM_R) ) )
        //stride(nb_cache / n_kv_heads),
    {
            
            DEBUG_LOG(format("kvcache:: memory required {} bytes * {} dim_kv * {} n_blocks * {} context_length", to_string(sizeof_dtype), \
                to_string(dim_kv), to_string(n_blocks), to_string(n_context)));

            // 1. acquire arenae, aligned to & padded with common::MEMORY_ALIGNMENT bytes
            cache_k= common::malloc(nb_cache);
            cache_v= common::malloc(nb_cache);

            // 2. set all padded-bytes to 0x00

            // a. set the padded-rows to 0x00
            const uint64_t nb_cache_without_padded_rows= common::pad_bytes(sizeof_dtype * dim_kv * n_context * n_blocks);
            if (nb_cache > nb_cache_without_padded_rows){
                DEBUG_LOG("kvacche:: setting the padded-rows to 0x00");
                memset(static_cast<uint8_t*>(cache_k.get()) + nb_cache_without_padded_rows, 0, nb_cache - nb_cache_without_padded_rows);
                memset(static_cast<uint8_t*>(cache_v.get()) + nb_cache_without_padded_rows, 0, nb_cache - nb_cache_without_padded_rows);
            }

            // b. set padded-rows per block to 0x00
            const uint64_t nb_block_without_padded_rows= common::pad_bytes(sizeof_dtype * dim_kv * n_context);
            if (nb_block > nb_block_without_padded_rows){
                DEBUG_LOG("kvacche:: setting the padded-rows per block to 0x00");
                common::bzero(cache_k.get(), nb_block, nb_block_without_padded_rows, n_blocks);
                common::bzero(cache_v.get(), nb_block, nb_block_without_padded_rows, n_blocks);
            }

            // c. set padded-bytes per embedding to 0x00
            const uint64_t nb_emb             =             sizeof_dtype * dim_kv;
            const uint64_t nb_emb_with_padding= common::pad_bytes(sizeof_dtype * dim_kv);
            if (nb_emb_with_padding > nb_emb){
                DEBUG_LOG("kvacche:: setting the padded-bytes per embedding to 0x00");
                uint8_t * ptr_k_cache= static_cast<uint8_t *>(cache_k.get());
                uint8_t * ptr_v_cache= static_cast<uint8_t *>(cache_v.get());
                for(uint64_t i= 0; i < n_blocks; ++i){
                    common::bzero(ptr_k_cache + i * nb_block, nb_emb_with_padding, nb_emb, n_context);
                    common::bzero(ptr_k_cache + i * nb_block, nb_emb_with_padding, nb_emb, n_context);
                }
            }

            DEBUG_LOG(format("kvcache:: memory reserved successfully. {} MB per cache", nb_cache/(1<<20)));
    }

    KVCache::~KVCache(){
        DEBUG_LOG("kvcache:: Destructor invoked => Deallocating the cache");
    }

    tensor::DTYPE KVCache::get_dtype(arch::Architecture const& arch){
        /*
        desc: ascertain the max. tensor::dtype used by the kv embeddings
        - for this purpose, i have used [only] the 1st projection-matrices & bias vectors {W_k, W_v, b_k, b_v}
        */

        tensor::DTYPE dtype{tensor::DTYPE::VALUE::F16};
        
        // kv vectors
        vector<tensor::TYPE_TENSOR> types= {tensor::TYPE_TENSOR::ATTN_K, tensor::TYPE_TENSOR::ATTN_V};
        vector<string> names= {"weight", "bias"};

        // {blk.0.attn_k.weight, blk.0.attn_v.weight, blk.0.attn_k.bias, blk.0.attn_v.bias}}
        for(string const& name : names)
            for(tensor::TYPE_TENSOR type : types){
                // a. search for the tensor 
                string tensor_name= tensor::create_name(type, name, 0);
                // b. get dtype
                tensor::DTYPE dt= arch.get_dtype(tensor_name);
                // c. update
                dtype= tensor::DTYPE::max(dtype, dt);
            }
        
        return dtype;
    }

    /*
    void KVCache::increment_keys(uint32_t n){
        n_keys+=n;
    }
    void KVCache::increment_values(uint32_t n){
        n_values+=n;
    }
    */

}