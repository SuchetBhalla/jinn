#include "cgraph.hpp"

namespace cgraph{

    CGraph::CGraph(arch::Architecture const& arch, KVCache const& kv_cache, threadpool::ThreadPool const& threadpool) :
        metadata(arch.metadata),
        kvcache(kv_cache),
        threadpool(threadpool)
    {        
        DEBUG_LOG("Created instance of CGraph");
    }

    void CGraph::validate_op(const tensor::OP op) const noexcept{
        // desc: validate that a supported-operation is used

        switch(op){
            case tensor::OP::ADD:
            case tensor::OP::EMBED_TOKEN:
            case tensor::OP::FLASH_GQA:
            case tensor::OP::FMMA:
            case tensor::OP::FMMAR:
            case tensor::OP::MAT_MUL:
            case tensor::OP::MUL:
            case tensor::OP::RMSNORM:
                break;
            case tensor::OP::NOOP:
                DEBUG_LOG(format("cgraph:: for Tensor #{}, did not expect NOOP", nodes.size()));
                break;
            default:
                DEBUG_UNREACHABLE(format("cgraph:: for Tensor #{}, unsupported operation: ", nodes.size()));
        }
    }

    void CGraph::validate_src(const tensor::OP op, vector<cptensor> const& src) const noexcept{
        // desc: validate that the correct number of [non-null] source-tensors have been received to perform this operation

        // check range
        DEBUG_ERROR_CHECK(src.size() <= tensor::Tensor::MAX_N_SRC, format("cgraph:: for Tensor #{} & tensor::OP {}, No. of source-tensors > CGraph::MAX_N_SRC", nodes.size(), tensor::to_string(op)));
        
        // validate
        switch(op){
            case tensor::OP::ADD:
            case tensor::OP::EMBED_TOKEN:
            case tensor::OP::MAT_MUL:
            case tensor::OP::MUL:
                DEBUG_ERROR_CHECK(src.size() == 2, format("cgraph:: for Tensor #{} & tensor::OP {}, src.size() != 2", nodes.size(), tensor::to_string(op)));
                break;
            case tensor::OP::RMSNORM:
                DEBUG_ERROR_CHECK(src.size() == 1, format("cgraph:: for Tensor #{} & tensor::OP {}, src.size() != 1", nodes.size(), tensor::to_string(op)));
                break;
            case tensor::OP::FLASH_GQA:
            case tensor::OP::FMMA:
            case tensor::OP::FMMAR:
                DEBUG_ERROR_CHECK(src.size() == 3, format("cgraph:: for Tensor #{} & tensor::OP {}, src.size() != 3", nodes.size(), tensor::to_string(op)));
                break;
            default:
                DEBUG_UNREACHABLE(format("cgraph:: for Tensor #{} & tensor::OP {}, unsupported operation", nodes.size(), tensor::to_string(op)));
        }

        // the source tensors must exist in RAM
        for(int i= 0; i < src.size(); ++i)
            DEBUG_ERROR_CHECK(src[i] != nullptr, format("cgraph:: for Tensor #{} & tensor::OP {}, The source-tensor does not [yet] exist", nodes.size(), tensor::to_string(op)));
    }

    /*
    const vector<cptensor> CGraph::canonicalize_src(const tensor::OP op, const vector<cptensor>& src) const noexcept{
        desc: "canonicalize" the src for commutative operations

        example:
        in tensor_math.cpp, I shall define the kernels.

        I know that the .gguf file has tensors, with differen dtypes, e.g.,

        tensor a = tensor b + tensor c

        b & c may be f16 & f32 => tensor a must be f32

        I will define add_f16_f32, but not add_f32_f16.
        since addition is a commutative operation, i will "canonlicalize" the "src", i.e., 
        
        if the operation is commutative & the sources have different dtypes, then
        src[0] & src[1] contain the smaller & larger dtypes, respectively.

        // deactivates canonicalization
        return src;
        
        // copy; since src is an [immutable] rvalue
        vector<cptensor> canon_src(src);

        // canonicalize
        switch(op){
            case tensor::OP::ADD:
            
            case tensor::OP::MUL: // ensures that canon_src[0] has smaller tensor::DTYPE than canon_src[1]
                if (tensor::DTYPE::is_greater_than(canon_src[0]->dtype, canon_src[1]->dtype))
                    swap(canon_src[0], canon_src[1]);
            default:
                break;
        }

        return canon_src;

    }
    */

    void CGraph::validate_shape(const tensor::OP op, vector<cptensor> const& src) const noexcept{
        // desc: validate the shapes of source tensors
        switch(op){
            case tensor::OP::EMBED_TOKEN:
                DEBUG_ERROR_CHECK(src[1]->shape[0] == metadata.n_emb, "cgraph:: The 2nd source must be the embedding matrix.");
                DEBUG_ERROR_CHECK(src[0]->shape[0] > 0, "cgraph:: input-tokens do not exist yet.");
                break;

            case tensor::OP::FMMA:
            case tensor::OP::FMMAR:
                DEBUG_ERROR_CHECK(src[0]->shape[0] == src[1]->shape[0] && src[1]->shape[1] == src[2]->shape[0], format("cgraph:: for Tensor #{} & tensor::OP {}, src[0]->shape[0] != src[1]->shape[0] || src[1]->shape[1] != src[2]->shape[0]",
                    nodes.size(), tensor::to_string(op)));
                break;
            
            /*
            the following 2 operations may be broadcast [to the 2nd dimension]; thus we do not compare the 2nd dimensions of the sources

            detail: src[0] is the input-tensor, src[1] \in LLM. the latter may be broadcast to match the former
            e.g., 
                Let,
                    src[0] \in R^{M*N}
                    src[1] \in R^N
                
                then, src[1] is broadcast to match src[0]
            */
            case tensor::OP::ADD:
            case tensor::OP::MUL:

            case tensor::OP::MAT_MUL:
                DEBUG_ERROR_CHECK(src[0]->shape[0] == src[1]->shape[0], format("cgraph:: for Tensor #{} & tensor::OP {}, Tensor 0th dimension is unequal.", nodes.size(), tensor::to_string(op)));
                break;

            case tensor::OP::FLASH_GQA:
            {
                cptensor
                    q= src[0],
                    k= src[1],
                    v= src[2];
                
                // 1. check the # of tokens
                for(auto t : {q, k, v})
                    DEBUG_ERROR_CHECK(t->shape[1] > 0, "# of tokens must be a positive integer");
                // 2. compare shape b/w q & k
                DEBUG_ERROR_CHECK(q->shape[0] == k->shape[0] * kvcache.group_size, format("cgraph:: for Tensor #{} & tensor::OP {}, q->shape[0] != k->shape[0] * kvcache.group_size", nodes.size(), tensor::to_string(op)));
                // 3. compare shape b/w k & v
                for(uint32_t i= 0; i < tensor::Tensor::MAX_N_DIMS; ++i)
                    DEBUG_ERROR_CHECK(k->shape[i] == v->shape[i], format("cgraph:: for Tensor #{} & tensor::OP {}, Shape mismatch b/w K & V.", nodes.size(), tensor::to_string(op)));
                break;
            }

            case tensor::OP::RMSNORM:
                DEBUG_ERROR_CHECK(src[0]->shape[0] > 0, format("cgraph:: for Tensor #{} & tensor::OP {}, # of tokens must be a positive integer", nodes.size(), tensor::to_string(op)));
                break;

            default:
                DEBUG_UNREACHABLE(format("cgraph:: for Tensor #{} & tensor::OP {}, unsupported operation: ", nodes.size(), tensor::to_string(op)));
        }
    }

    void CGraph::validate_activation(const tensor::ACTIVATION x) const noexcept{
        // desc: validate that a supported-activation is used
        switch(x){
            case tensor::ACTIVATION::NONE:
            case tensor::ACTIVATION::SiLU:
                break;
            default:
                DEBUG_UNREACHABLE(format("cgraph:: for Tensor #{} & tensor::OP {}, unsupported activation.", nodes.size(), tensor::to_string(x)));
        }
    }

    vector<uint32_t> CGraph::get_shape(const tensor::OP op, vector<cptensor> const& src) const noexcept{
        // desc: use the source tensors, to compute the shape of the output tensor, for this operation
        
        // init
        vector<uint32_t> shape(tensor::Tensor::MAX_N_DIMS, 1);

        // ascertain shape
        switch(op){
            case tensor::OP::EMBED_TOKEN:
                shape[0]= src[1]->shape[0]; // == metadata.n_emb;
                shape[1]= src[0]->shape[0]; // == tokens->shape[0];
                break;

            /*
            src[0] is the input-tensor, src[1] \in LLM. the latter may be broadcast to match the former
            e.g., 
                Let,
                    src[0] \in R^{M*N}
                    src[1] \in R^N
                
                then, src[1] is broadcast to match src[0]
            */
            case tensor::OP::ADD:
            case tensor::OP::MUL:
            //
            case tensor::OP::RMSNORM:
                for(int i= 0; i < tensor::Tensor::MAX_N_DIMS; ++i)
                    shape[i]= src[0]->shape[i];
                break;

            case tensor::OP::FMMA:
            case tensor::OP::FMMAR:
            case tensor::OP::MAT_MUL:
                shape[0]= src[1]->shape[1]; // R^{M*K} \cdot R^{N*K} = R^{M*N}
                //DEBUG_LOG("cgraph:: function `CGraph::get_shape` case `tensor::OP::MAT_MUL` must eventually account for multiple-simultaneous-conversations");
                for(int i= 1; i < tensor::Tensor::MAX_N_DIMS; ++i)
                    shape[i]= src[0]->shape[i];
                break;

            case tensor::OP::FLASH_GQA:
            {
                cptensor q= src[0]; // the shape of the output-vector == shape of the query-vector
                for(int i= 0; i < tensor::Tensor::MAX_N_DIMS; ++i)
                    shape[i]= q->shape[i];
                break;
            }

            default:
                DEBUG_UNREACHABLE(format("cgraph:: for Tensor #{} & tensor::OP {}, unsupported operation.", nodes.size(), tensor::to_string(op)));
        }

        return shape;
    }

    tensor::DTYPE CGraph::get_dtype(const tensor::OP op, const vector<cptensor>& src) const noexcept{
        // desc: use the source tensors, to ascertain the dtype of the output tensor, for this operation
        switch(op){
            case tensor::OP::EMBED_TOKEN: // the second source is arch.token_embed
                return src[1]->dtype;     // arch.token_embed->dtype
            
            case tensor::OP::ADD:
            case tensor::OP::MUL:
            case tensor::OP::MAT_MUL:
                return tensor::DTYPE::max(src[0]->dtype, src[1]->dtype);
            
            // currently, i perform the attention mechanism in f32
            case tensor::OP::FLASH_GQA:
                return tensor::DTYPE::F32;

            case tensor::OP::FMMA:
            case tensor::OP::FMMAR:
                return src[2]->dtype; // dtype of the {bias, Value-vector}

            case tensor::OP::RMSNORM: // \exists only 1 source
                return src[0]->dtype;
            
            default:
                DEBUG_UNREACHABLE(format("cgraph:: for Tensor #{} & tensor::OP {}, unsupported operation.", nodes.size(), tensor::to_string(op)));
                //return tensor::DTYPE::F32;
        }
    }

    void CGraph::create_view(vector<uint32_t> shape_view){
        // desc.: create a view into the last-tensor's [in 'nodes'] matrix.
        
        // address of the last-tensor
        cptensor src= &nodes.back().tensor;

        // store
        nodes.emplace_back(
            tensor::ACTIVATION::NONE,
            tensor::OP::NOOP,
            vector<cptensor>{src},
            tensor::RESIDENCY::VIEW,
            src->dtype,
            shape_view,
            format("View: to Tensor #{}", nodes.size()-1)
        );
    }

    cptensor CGraph::create_tensor(const tensor::OP op, const vector<cptensor>& src, const tensor::ACTIVATION activation, const tensor::RESIDENCY residency){
        /*
        desc: creates a node (i.e., a tensor & a kernel, to compute the tensor's data from its source-tensors) in the vector CGraph::nodes
        
        lesson:
            do not canonicalize the operands of a commutative operation, because these operations
            may broadcast a tensor (\in LLM) e.g.,

            src[0]= the input-tensor
            src[1] \in LLM
            Let,
                src[0] \in R^{M*N}
                src[1] \in R^N
                    
            then, src[1] is broadcast to match src[0]
        */

        // 0. validate input
        validate_op(op);
        validate_src(op, src);
        validate_shape(op, src);
        validate_activation(activation);

        // 1. compute metadata {dtype, shape} of the output-vector
        tensor::DTYPE    dtype= get_dtype(op, src);
        vector<uint32_t> shape= get_shape(op, src);

        // 2. create a name for this tensor
        string name;
        if (block_id)
            name= format("Block #{}, ", *block_id+1);
        name+= format("Tensor #{}, DType: {}, Operation: {}", nodes.size(), tensor::to_string(dtype), tensor::to_string(op));
        if (activation != tensor::ACTIVATION::NONE)
            name+= format(", Activation: {}", tensor::to_string(activation));

        // 3. create a node
        // a. prefill
        nodes.emplace_back(activation, op, src, residency, dtype, shape, name);

        /*
        special case: the objective of the prefill-phase is
        - to fill the KVCache,
        - not to generate n predictions; we must predict only 1 token

        During prefill:
        - the output-vector [of the attention mechanism] is a matrix of $R^{M*N}$
        - [to generate a prediction,] subsequent-steps require only the last-row of this matrix, i.e., a vector of $R^N$

        Q. Why solve this problem?
        
        Ans. Should I ignore this problem, significant memory is acquired by the computational-graph to store M logits; significant, since the vocabulary [of an LLM] is large.
        E.g., For Qwen2.5 0.5B,
        - M logits * 150k tokens * 4 bytes = M * 600 KiB
            - say M= 1000
            - 600 MiB of unused-data

        a simple-solution: is
        - to insert a [new] tensor [into the computational-graph] which views only the last-row of this matrix,
        - and, that subsequent-operations use this view-tensor, to calculate the following tensors' dimensions
            - which is used to [calculate-&-]acquire memory for the arena

        current-implementation: the view-tensor
        - is created automaticallly
        - it [immediatley] succeeds its source
            - consequently. the shape of subsequent-tensors is computed from the view [rather than its source]

        todo: think whether this problem requires a better strategy?

        currently, a view is created only for the output-matrix from the last transformer-block
        */
        if (block_id && *block_id == metadata.n_blocks - 1 && src[0]->op == tensor::OP::FLASH_GQA && shape[1] > 1){
            // specify new-shape
            vector<uint32_t> shape_view(shape);
            shape_view[1]= 1;

            // create the tensor
            create_view(shape_view);
        }

        // return address of the tensor
        return &nodes.back().tensor;
    }

    void CGraph::malloc(){
        // desc: acquire memory to store data of the tensors \in nodes
        
        DEBUG_ERROR_CHECK(nodes.size() > 0, "cgraph:: nodes.size() == 0");
        DEBUG_ERROR_CHECK(input != nullptr, "cgraph:: tokens == nullptr => \\nexists input-tokens");
        DEBUG_ERROR_CHECK(input->get_ne() > 0, "cgraph:: \\nexists input-tokens");
        
        // compute n_bytes
        uint64_t n_bytes= 0;
        for(Node const& n : nodes){
            cptensor t= &n.tensor;
            
            /*
            1. is this tensor's residence in the KVCache? then we have already reserved memory for it
            2. is this tensor a view [into another tensor]? then we do not require memory for it
            */
            if (t->residency == tensor::RESIDENCY::K_CACHE ||
                t->residency == tensor::RESIDENCY::V_CACHE ||
                t->residency == tensor::RESIDENCY::VIEW)
                continue;
            
            /*
            with "true", i pad:
            - all matrices with rows such that GEMM_R | nrows
            - the last-row with bytes, so it occupies a cache-line  
            */
            n_bytes+= t->get_nbytes(true);
        }

        // malloc
        nb_arena= n_bytes;
        arena= common::malloc(n_bytes);

        // sets the tensors' addresses [into the arenae; this & the KVCache]
        set_data();

        DEBUG_LOG(format("cgraph:: {} MiB memory acquired for the intermediate tensors's elements. Tensors' addresses were set.", nb_arena / (1<<20)));
    }

    void CGraph::set_data(){
        /*
        desc: 
            1. set addresses of the tensors [\in nodes] into the arenae [this->arena & the KVCache]
            2. per tensor, set [the values in] the padded-bytes to 0x00 
            - this protects kernels (which perform linear operations) from random-values [stored in the padded-bytes]
        */
        
        // error checks
        DEBUG_ERROR_CHECK(          arena.get() != nullptr, "cgraph:: \\nexists an arena for 'CGraph::arena'");
        DEBUG_ERROR_CHECK(kvcache.cache_k.get() != nullptr, "cgraph:: \\nexists an arena for 'cgraph::kvcache.cache_k'");
        DEBUG_ERROR_CHECK(kvcache.cache_v.get() != nullptr, "cgraph:: \\nexists an arena for 'cgraph::kvcache.cache_v'");

        // pointers
        uint8_t * ptr_arena  = static_cast<uint8_t*>(          arena.get());
        uint8_t * ptr_k_cache= static_cast<uint8_t*>(kvcache.cache_k.get());
        uint8_t * ptr_v_cache= static_cast<uint8_t*>(kvcache.cache_v.get());

        // size in bytes] of each block in the K/V cache
        const uint64_t NB_BLOCK= kvcache.nb_block;

        // set
        for(Node const& n : nodes){
            cptensor t= &n.tensor;

            /*
            1. set tensor's address [into the arenae]
            2. set padded bytes to 0x00 
            */
            switch (t->residency){
                case tensor::RESIDENCY::K_CACHE:
                    // 1.a. set base-address
                    t->address= ptr_k_cache;
                    // b. advance the pointer
                    ptr_k_cache+= NB_BLOCK;
                    
                    // 2. was done upon its instantiation
                    break;
                case tensor::RESIDENCY::V_CACHE:
                    // 1. set base-address
                    t->address= ptr_v_cache;
                    // b. advance the pointer
                    ptr_v_cache+= NB_BLOCK;
                    
                    // 2. was done upon its instantiation
                    break;

                case tensor::RESIDENCY::CGRAPH:
                    {
                        // 1.a. set base-address
                        t->address= ptr_arena;

                        // b. advance the pointer
                        const uint64_t n_bytes_with_padding   = t->get_nbytes(true);
                        ptr_arena  +=  n_bytes_with_padding;

                        // 2. set all padded bytes to 0x00
                        const uint64_t n_bytes_without_padding= t->get_nbytes(false);
                        if (n_bytes_with_padding > n_bytes_without_padding)
                            memset(static_cast<uint8_t*>(t->address) + n_bytes_without_padding, 0, n_bytes_with_padding - n_bytes_without_padding);
        
                        break;
                    }
                /*
                i assume that the src is a matrix; i.e., this logic does not handle tensors of dimensions >= 3
                - todo: to enable that [i.e., the latter], i must use tensor->stride[i]
                */
               case tensor::RESIDENCY::VIEW:
                {   //             offset= nrows_matrix                 - nrows_submatrix
                    const uint64_t offset= t->src[0]->get_nbytes(false) - t->get_nbytes(false);
                    t->address= static_cast<uint8_t*>(t->src[0]->address) + offset;
                    break;
                }
                default:
                    DEBUG_UNREACHABLE(format("cgraph:: tensor not resident in (CGRAPH, KVCache, VIEW). tensor's name: {}.", t->name));
            }
        }

        // error check
        DEBUG_ERROR_CHECK(ptr_arena   == static_cast<uint8_t*>(arena.get())           + nb_arena,         "cgraph:: unexpected error. Did not use arena completely\n");
        DEBUG_ERROR_CHECK(ptr_k_cache == static_cast<uint8_t*>(kvcache.cache_k.get()) + kvcache.nb_cache, "cgraph:: unexpected error. Did not use K cache completely\n");
        DEBUG_ERROR_CHECK(ptr_v_cache == static_cast<uint8_t*>(kvcache.cache_v.get()) + kvcache.nb_cache, "cgraph:: unexpected error. Did not use V cache completely\n");
    }

    void CGraph::forward_pass(){

        // desc: given a set of input token IDs, generate logits from the LLM
        
        for(Node& n : nodes){

            // noop; e.g., a view; it does require computation
            if (n.tensor.op == tensor::OP::NOOP)
                continue;

            // assign this node to the threadpool
            threadpool.node= &n;

            // launch the kernel
            n.kernel(&n.tensor);
        }
    }
}