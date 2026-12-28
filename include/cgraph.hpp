#pragma once
#include "architecture.hpp"
#include "threadpool.hpp"
#include "kvcache.hpp"
#include "node.hpp"
#include <utility>
#include <span>

using namespace std;

namespace cgraph{

    using cptensor= tensor::Tensor const*;

    struct CGraph{
        // desc: stores the DAG

        common::aligned_ptr arena;                // stores intermediate tensors' data
        uint64_t nb_arena;                        // size of the arena in bytes
        vector<Node> nodes;                       // stores the DAG
        const threadpool::ThreadPool& threadpool; // reference to the threadpool

        cptensor input;         // input tensor; points to the tokens' IDs
        uint32_t input_token;   // input->address = &input_token; for autoregressive decoding
        cptensor logits;        // output logits

        optional<uint32_t> block_id;    // for pretty printing; to state the transformer-block to which a tensor belongs [in its name]

        const arch::Metadata& metadata; // to access the LLM's metadata
        KVCache const& kvcache;         // used to access the KVCache's metadata while creating tensors in the DAG

        // constructor
        CGraph(arch::Architecture const&, KVCache const&, threadpool::ThreadPool const&);

        // methods
        void validate_op(const tensor::OP) const noexcept;
        void validate_activation(const tensor::ACTIVATION) const noexcept;
        void validate_src(const tensor::OP op, vector<cptensor> const& src) const noexcept;
        void validate_shape(const tensor::OP op, vector<cptensor> const& src) const noexcept;
        
        tensor::DTYPE    get_dtype(const tensor::OP op, vector<cptensor> const& src) const noexcept;
        vector<uint32_t> get_shape(const tensor::OP op, vector<cptensor> const& src) const noexcept;
        
        void set_data();
        void malloc();

        void create_view(vector<uint32_t> shape_view);
        cptensor create_tensor(tensor::OP op, vector<cptensor> const& src, const tensor::ACTIVATION activation= tensor::ACTIVATION::NONE, const tensor::RESIDENCY residency= tensor::RESIDENCY::CGRAPH);

        void forward_pass();
    };


}
