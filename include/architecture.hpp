#pragma once
#include "tensor.hpp"
#include <limits>
#include <vector>
#include <map>

using namespace std;

namespace arch{

    // constants
    enum struct LLM_ARCH{
        QWEN2,
        //LLAMA,
        UNSUPPORTED_ARCH
    };

    enum struct LLM_MODEL{
        LLM_0_5_B,
        UNSUPPORTED_MODEL
    };

    using ptensor = tensor::Tensor*;

    // functions
    LLM_ARCH to_arch(string const&);
    string to_string(LLM_ARCH);
    string to_string(LLM_MODEL);

    // classes
    struct Block{
        // desc: contains pointers to tensor::Tensor 
        ptensor attn_k{nullptr};
        ptensor attn_k_b{nullptr};
        ptensor attn_norm{nullptr};
        ptensor attn_output{nullptr};
        ptensor attn_q{nullptr};
        ptensor attn_q_b{nullptr};
        ptensor attn_v{nullptr};
        ptensor attn_v_b{nullptr};
        
        ptensor ffn_down{nullptr};
        ptensor ffn_gate{nullptr};
        ptensor ffn_norm{nullptr};
        ptensor ffn_up{nullptr};
        
        ptensor output_norm{nullptr};
    };

    struct Metadata{
        // desc: stores the LLM's metadata

        // members
        /*
        I shall use an intializer list, thus the order of declaration matters
        Also, I require temporary variables, which I demarcate here with tmp_*
        */
        string tmp_arch;
        
        LLM_ARCH arch;

        vector<string> tokens, merges;
        vector<uint32_t> token_type;

        uint64_t tmp_n_vocab;
        gguf::KV* tmp_kv;
        
        uint32_t
            n_vocab,
            n_valid_vocab,
            n_blocks,
            context_length,
            n_emb,
            n_ffn,
            n_heads,
            n_kv_heads,
            bos_token_id,
            eos_token_id,
            padding_token_id;

        bool add_bos_token;
        float freq_base, layer_norm_rms_epsilon;
        string chat_template;        

        Metadata(gguf::GGUFReader&);
        uint32_t sizeof_vocab(vector<uint32_t> const& token_type) const noexcept;
    };

    struct Architecture{
        // desc: the tensors in the .gguf file are organized into input, ouput & blocks
      
        // metadata 
        const Metadata metadata;

        // variables used in execution
        common::aligned_ptr llm;          // LLM    = |                                           |     
        vector<tensor::Tensor> tensors;   // Tensors= | t | t | t | t | t | t | t | t | t | t | t |
        vector<Block> blocks;             // Blocks =     |-----B-----|-----B-----|-----B-----|
        
        ptensor output{nullptr};
        ptensor output_b{nullptr};
        ptensor output_norm{nullptr};
        ptensor token_embed{nullptr}; // map: token ID -> vector

        //
        const map<string, ptensor> map_tensors;

        // constructor
        Architecture(gguf::GGUFReader&);

        // initializers (i.e., functions used by the constructor)
        vector<tensor::Tensor> move_tensors(gguf::GGUFReader& reader);
        map<string, ptensor> create_map();
        
        // methods
        void print_metadata() const;
        void print_tensors(bool compress= true) const;
        ptensor find_tensor(string const& name, vector<uint32_t> const& shape, bool required= true) const noexcept;
        tensor::DTYPE get_dtype(string const& name) const;

    };
}