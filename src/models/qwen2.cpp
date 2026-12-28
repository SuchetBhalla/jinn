#include "models/qwen2.hpp"

namespace qwen2{

    using cptensor= tensor::Tensor const*;

    arch::LLM_MODEL identify_model(arch::Architecture& arch){
            switch(arch.metadata.n_blocks){
                case 24:
                    return arch::LLM_MODEL::LLM_0_5_B;
                default:
                    throw runtime_error(string("Qwen2: Unknown model"));
                    //return arch::LLM_MODEL::UNSUPPORTED_MODEL;
            }
        }

    void build_architecture(arch::Architecture& arch){
            /*
            desc: segregate tensors into: input, output, transformer-blocks

            1.
            llm    = |                                           |     
            tensors= | t | t | t | t | t | t | t | t | t | t | t |
            Blocks =     |-----B-----|-----B-----|-----B-----|

            2. the tensors may be disorganized, this function should impose the correct order
             - these are leaf tensors
             - the internal tensors shall exist in the cgraph
            */

            // input
            arch.token_embed     = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::TOKEN_EMB,   "weight"), {arch.metadata.n_emb, arch.metadata.n_vocab, 1, 1} );
            
            // output
            arch.output_norm     = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::OUTPUT_NORM, "weight"), {arch.metadata.n_emb,       1, 1, 1} );
            arch.output          = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::OUTPUT,      "weight"), {arch.metadata.n_vocab,     1, 1, 1}, false );
            arch.output_b        = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::OUTPUT,      "bias"  ), {arch.metadata.n_vocab,     1, 1, 1}, false );
            if (arch.output == nullptr)
                arch.output= arch.token_embed;

            // transformer layers
            arch.blocks.resize(arch.metadata.n_blocks);

            /*
            Qwen2.5 0.5B uses Grouped Query Attention, i.e.,

            Let,
                n_heads    = # of query "heads" (defined in 1)
                n_kv_heads = # of key & value heads
                dim_q      = dimensionality of the query embedding
                dim_k      = dimensionality of the key embedding
                dim_h      = dimensionality of the query/key head

            1.
            a. Split 1 query-embedding of dim_q into n_heads query-heads
            b. Split 1 key-embedding of dim_k into n_kv_heads key-heads
            
            2. 
            a. Concept: Segregate the query-heads into G mutually exclusive groups; G is defined in 2.b.
            \exists 1 key-head which attends to all query-heads in a group

            b. size of group = G = n_heads / n_kv_heads

            3.
            a. dim_q = dim_h * n_heads
            b. dim_k = dim_h * n_kv_heads
            => dim_k = dim_q / n_heads * n_kv_heads

            refer: https://arxiv.org/abs/2305.13245
            */
            const uint32_t
                dim_k= arch.metadata.n_emb / arch.metadata.n_heads * arch.metadata.n_kv_heads,
                dim_v= dim_k;
            for(uint32_t i= 0; i < arch.metadata.n_blocks; ++i){
                arch::Block& block= arch.blocks[i];

                // fpath: llama.cpp\src\llama-model.cpp
                // 1. attention mechanism
                // a. weights
                block.attn_k     = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::ATTN_K,      "weight", i), {arch.metadata.n_emb, dim_k, 1, 1} );
                block.attn_norm  = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::ATTN_NORM,   "weight", i), {arch.metadata.n_emb,     1, 1, 1} );
                block.attn_output= arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::ATTN_OUTPUT, "weight", i), {arch.metadata.n_emb,  arch.metadata.n_emb, 1, 1} );
                block.attn_q     = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::ATTN_Q,      "weight", i), {arch.metadata.n_emb,  arch.metadata.n_emb, 1, 1} );
                block.attn_v     = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::ATTN_V,      "weight", i), {arch.metadata.n_emb, dim_v, 1, 1} );
                // b. biases
                block.attn_k_b   = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::ATTN_K,      "bias"  , i), {dim_k,               1, 1, 1} );
                block.attn_q_b   = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::ATTN_Q,      "bias"  , i), {arch.metadata.n_emb, 1, 1, 1} );
                block.attn_v_b   = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::ATTN_V,      "bias"  , i), {dim_v,               1, 1, 1} );
                
                // 2. SwiGLU MLP
                block.ffn_down   = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::FFN_DOWN,    "weight", i), {arch.metadata.n_ffn, arch.metadata.n_emb,  1, 1} );
                block.ffn_gate   = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::FFN_GATE,    "weight", i), {arch.metadata.n_emb, arch.metadata.n_ffn,  1, 1} );
                block.ffn_norm   = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::FFN_NORM,    "weight", i), {arch.metadata.n_emb,                   1,  1, 1} );
                block.ffn_up     = arch.find_tensor( tensor::create_name(tensor::TYPE_TENSOR::FFN_UP,      "weight", i), {arch.metadata.n_emb, arch.metadata.n_ffn,  1, 1} );
            }

            DEBUG_LOG("Qwen2: Validated: 1. the existence of tensors in the .gguf file for this architecture & 2. the shape of each tensor.");
        }

    void reserve_capacity(arch::Architecture const& arch, cgraph::CGraph& cgraph){
        /*
        desc: ascertain the # of tensors required, to reserve memory in cgraph.nodes

        CRITICAL step:
            1. when the vector's array fills, it acquires double the memory & copies elements there.
            2. my functions use pointers, which become invalid! (because the data has shifted)
                - Worse: The OS may not garble the previous array, thus I may not notice this bug. This is called
                'Undefined Behaviour:' 
            
            To have an arena [at a persistent address], pre-computation of the size is essential!
        */
        size_t MAX_TENSORS_PER_BLOCK = 13;
        size_t
            INPUT = 1, // map: token ID -> embedding 
            OUTPUT= 3, // Final LayerNorm/LM_Head
            VIEW  = 1,
            intermediate_tensors= arch.metadata.n_blocks * MAX_TENSORS_PER_BLOCK,
            total_tensors= INPUT + intermediate_tensors + VIEW + OUTPUT;

        cgraph.nodes.reserve(total_tensors);
        DEBUG_LOG("Qwen2: Reserved memory in cgraph.nodes for " + std::to_string(total_tensors) + " tensors.");
    }

    void build_network(arch::Architecture const& arch, cgraph::CGraph& cgraph){
        /*
        desc: Creates the DAG in the cgraph, i.e., creates a vector of Tensors to store the metadata.

        [0. Tokenization: map: string (read from stdin) -> token IDs]
        1. Map: Token ID -> Vector
        2. For each transformer block:
            --- Attention mechanism ---
            a. RMSNorm
            b. Hadamard product with ATTN_NORM
            c. Attention mechanism
                i. Compute q, k, v
                    - store v in KVCache
                ii. apply RoPE on q & k
                    - store k_{rot} in KVCache
                iii. GQA
                iv. MAT_MUL with ATTN_OUTPUT
            d. Residual addition
            --- SwiGLU MLP ---
            e. RMSNorm
            f. Hadamard product with FFN_NORM
            g. MAT_MUL with FFN_UP
            h. MAT_MUL with FFN_GATE
            i. SiLU on (h)
            j. Hadamard product b/w (i) & (g)
            k. MATMUL b/w (j) & FFN_DOWN
            l. Residual addition
        3. RMSNorm
        4. Hadamard product with OUTPUT_NORM
        5. Compute logits
        */

        // 1. cgraph.nodes[0].tensor == map: token ID -> embedding
        cptensor embed= &cgraph.nodes[0].tensor;
        /*
        to check that the address of &cgraph.nodes[1].tensor did not change i.e.,
        sufficient memory was reserved for the vector 'cgraph.nodes' via 'reserve_capacity(...)'
        */
        cptensor first_address= embed;
        
        //DEBUG_LOG("Qwen2: Check 0: Address of cgraph.nodes[0].tensor: " + to_string(reinterpret_cast<uintptr_t>(embed)));
        
        for(int64_t i= 0; i < static_cast<int64_t>(arch.metadata.n_blocks); ++i){
            cgraph.block_id= i; // metadata

            // 2.
            // --- Attention mechanism ---
            // a
            cptensor x= cgraph.create_tensor(tensor::OP::RMSNORM, {embed});
            
            arch::Block const& block= arch.blocks[i];
            // b
            x= cgraph.create_tensor(tensor::OP::HADAMARD_PRODUCT, {x, block.attn_norm});
            // c. i & ii
            // 1. q_{rot}
            cptensor q= cgraph.create_tensor(tensor::OP::FMMAR, {x, block.attn_q, block.attn_q_b});
            //q= cgraph.create_tensor(tensor::OP::ADD,  {q, block.attn_q_b});
            //q= cgraph.create_tensor(tensor::OP::ROPE, {q});
            // 2. k_{rot}
            cptensor k= cgraph.create_tensor(tensor::OP::FMMAR, {x, block.attn_k, block.attn_k_b}, tensor::ACTIVATION::NONE, tensor::RESIDENCY::K_CACHE); // this tensor's elements belong in the KVCache
            //k= cgraph.create_tensor(tensor::OP::ADD,  {k, block.attn_k_b});
            //k= cgraph.create_tensor(tensor::OP::ROPE, {k}, tensor::ACTIVATION::NONE, tensor::RESIDENCY::K_CACHE); // this tensor's elements belong in the KVCache
            // 3. v
            cptensor v= cgraph.create_tensor(tensor::OP::FMMA, {x, block.attn_v, block.attn_v_b}, tensor::ACTIVATION::NONE, tensor::RESIDENCY::V_CACHE);  // this tensor's elements belong in the KVCache
            //v= cgraph.create_tensor(tensor::OP::ADD, {v, block.attn_v_b}, tensor::RESIDENCY::V_CACHE);  // this tensor's elements belong in the KVCache
            // iii
            x= cgraph.create_tensor(tensor::OP::FLASH_GQA, {q, k, v});
            // iv
            //x= cgraph.create_tensor(tensor::OP::MAT_MUL, {x, block.attn_output});
            // d
            //embed = cgraph.create_tensor(tensor::OP::ADD, {x, embed});
            embed= cgraph.create_tensor(tensor::OP::FMMA, {x, block.attn_output, embed});
            // --- SwiGLU MLP ---
            // e
            x= cgraph.create_tensor(tensor::OP::RMSNORM, {embed});
            // f
            x= cgraph.create_tensor(tensor::OP::HADAMARD_PRODUCT, {x, block.ffn_norm});
            // g
            cptensor up= cgraph.create_tensor(tensor::OP::MAT_MUL, {x, block.ffn_up});
            // h
            x= cgraph.create_tensor(tensor::OP::MAT_MUL, {x, block.ffn_gate}, tensor::ACTIVATION::SiLU);
            // i
            //x= cgraph.create_tensor(tensor::OP::SILU, {x});
            // j
            x= cgraph.create_tensor(tensor::OP::HADAMARD_PRODUCT, {x, up});
            // k
            //x= cgraph.create_tensor(tensor::OP::MAT_MUL, {x, block.ffn_down});
            // l
            //embed = cgraph.create_tensor(tensor::OP::ADD, {x, embed});
            embed= cgraph.create_tensor(tensor::OP::FMMA, {x, block.ffn_down, embed});
        }
        cgraph.block_id.reset(); // metadata

        // 3
        embed = cgraph.create_tensor(tensor::OP::RMSNORM, {embed});
        // 4
        embed = cgraph.create_tensor(tensor::OP::HADAMARD_PRODUCT, {embed, arch.output_norm});
        // 5
        if (arch.output_b != nullptr)
            embed = cgraph.create_tensor(tensor::OP::FMMA, {embed, arch.output, arch.output_b});
        else
            embed = cgraph.create_tensor(tensor::OP::MAT_MUL, {embed, arch.output});

        //DEBUG_LOG("Qwen2: Check 1: Address of cgraph.nodes[1].tensor: " + to_string(reinterpret_cast<uintptr_t>(&(cgraph.nodes[0].tensor))));
        //DEBUG_LOG("Qwen2: It is essential that the above addresses match");
        //DEBUG_LOG(format("Qwen2: cgraph.nodes.size() : {}", cgraph.nodes.size()));
        DEBUG_ERROR_CHECK(first_address == &(cgraph.nodes[0].tensor), "Did not reserve sufficient memory in vector");
        DEBUG_LOG("Qwen2: # of tensors inserted into cgraph.nodes " + std::to_string(cgraph.nodes.size()));
    }
}