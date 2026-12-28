#include "engine.hpp"
#include <chrono>

// the current objective is to build the cgraph

namespace engine{

    Phase::Phase(VALUE v) : value(v) {}

    string Phase::to_string() const {
        switch (value){
            case Phase::DECODE:
                return "decode";
            case Phase::PREFILL:
                return "prefill";
            default:
                DEBUG_UNREACHABLE("engine:: unsupported Phase");
        }
    }

    Engine::Engine(string const& fpath, sampler::Config::Params const& params, bool load_llm) : Engine(gguf::GGUFReader(fpath, load_llm), params){
        // read the LLM from the .gguf file
        DEBUG_LOG("Created instance of Engine");
    }

    Engine::Engine(gguf::GGUFReader reader, sampler::Config::Params const& params) : \
        arch(reader),
        model(identify_model()),
        sampler(sampler::Config(arch.metadata, params, 7)),
        tokenizer(arch.metadata),
        kvcache(arch),
        threadpool(common::N_THREADS),
        prefiller(arch, kvcache, threadpool),
        decoder(  arch, kvcache, threadpool),
        control_tokens(get_control_tokens(tokenizer)),
        seen(arch.metadata.n_valid_vocab, arch.metadata.context_length)
    {

        /*
        desc: defined in the program 'kernels.cpp', it sets global-constants, e.g., layer_norm_rms_epsilon, dim_head, etc.

        all members of kernels::GlobalConstants, but n_context, are intialized using the LLM's metadata (read from the .gguf file).
        - kernels::GlobalConstants::n_context is a reference to engine::Engine::n_context, for the kernels to know
          the no. of tokens [which compose the context] in the KVCache 
        
        utility: n_context is used in: applying RoPE, storing KV vectors in the KVCache & computing attention
        */
        kernels::initialize(arch.metadata, n_context);
        
        // reserve memory == (2^{15} tokens * 4 bytes) == 128 KiB
        context.reserve(arch.metadata.context_length);
      
        // organize the tensors into: blocks, input, output
        build_architecture();

        // build the 'cgraph' for decoding
        build_network(Phase::DECODE);

        // reserve storage to read the user's input
        prompt.reserve(arch.metadata.context_length);
        tokens.reserve(arch.metadata.context_length);

        /*
        reserve storage for flat_set
        refer: https://stackoverflow.com/questions/79004127/stdflat-map-stdflat-set-and-reserving-storage
        vector<uint32_t> vec;
        vec.reserve(arch.metadata.context_length);
        seen.replace( move(vec) );
        */
    }

    dsa::FrozenSet Engine::get_control_tokens(tokenizer::Tokenizer const& tokenizer){
        // desc: stores control-tokens of the LLM, in a set

        // get the values, ignore the keys
        auto values= views::values(tokenizer.parser.control_tokens);
        vector<uint32_t> vec{values.begin(), values.end()};
        
        // create the set
        dsa::FrozenSet control_tokens{vec};
        //DEBUG_LOG(format("engine:: control_tokens:: [0], [-1], .size() : {}, {}, {}", control_tokens[0], control_tokens[control_tokens.size() - 1], control_tokens.size()));

        return control_tokens;
    }

    void Engine::build_architecture(){
      // desc: the tensors in the .gguf file are organized into input, blocks, output
      switch(arch.metadata.arch){
          case arch::LLM_ARCH::QWEN2:
              qwen2::build_architecture(arch);
              break;
          default:
              DEBUG_UNREACHABLE("Engine: unsupported architecture");
      }
    }

    arch::LLM_MODEL Engine::identify_model(){
      // map: f(arch::LLM_ARCH, arch::Metadata) -> LLM_MODEL
      switch(arch.metadata.arch){
          case arch::LLM_ARCH::QWEN2:
              return qwen2::identify_model(arch);
          default:
            DEBUG_UNREACHABLE("Engine: unsupported architecture");
            //return arch::LLM_MODEL::UNSUPPORTED_MODEL;
      }
    }

    void Engine::reserve_capacity(cgraph::CGraph& cgraph){
        // desc: cgraph.nodes.reserve( number of intermediate-tensors ) 

        /*
        CRITICALLY important
            
        context:
            1. .create_tensors(...) appends a cgraph::Node into decoder.nodes
            2. Each tensor stores pointers to its source tensors, which \in {arch.llm, decoder.nodes[i].tensor} \forall i \in [0, decoder.nodes.size())

        detail:
            when the vector['s array] fills, it performs a "realloc", i.e., acquires double the memory & copies its data there.
            (2) will fail, as the pointers [to src tensors] become invalid!
            
            Thus reservation of memory is essential!
            - the OS may or may not delete the old memory, I will never know, aka "Undefined Behaviour"
        */

      switch(arch.metadata.arch){
          case arch::LLM_ARCH::QWEN2:
              qwen2::reserve_capacity(arch, cgraph);
              break;
          default:
            DEBUG_UNREACHABLE("Engine: unsupported architecture");
      }
    }
  
    void Engine::build_network(Phase phase){
        /// desc.: build the dag, acquire an arena & link these two

        // 0.
        // a. error-check [the phase]
        switch (phase.value){
            case Phase::DECODE:
            case Phase::PREFILL:
                break;
            default:
                DEBUG_UNREACHABLE("engine:: unsupported phase");
        }
        // b. use the phase to iniialize a cgraph, i.e, the decoder or the prefiller
        const bool flag= phase.value == Phase::PREFILL;
        // b.i. select a cgraph
        cgraph::CGraph& cgraph= flag ? prefiller : decoder;
        // b.ii. craphg.nodes.reserve(*args) 
        reserve_capacity(cgraph);
        // b.iii.
        initialize_cgraph(cgraph, flag);

        // 2. build the dag; model-specific instantiations
        //todo: use the model, instead of the arch
        switch(arch.metadata.arch){
            case arch::LLM_ARCH::QWEN2:
                qwen2::build_network(arch, cgraph);
                break;
            default:
                DEBUG_UNREACHABLE("Engine: unsupported architecture");
        }

        // 3. common assignation
        cgraph.logits= &cgraph.nodes.back().tensor;

        /*
        4. acquires memory for the cgraph's arena; also sets
        - nodes.tensors' addresses [into the arena]
        - padded-bytes to 0x00
        */
        cgraph.malloc();

        DEBUG_LOG(format("Engine:: Logits: name: {}, shape: {}, {}, {}, {}", cgraph.logits->name, cgraph.logits->shape[0], cgraph.logits->shape[1], cgraph.logits->shape[2], cgraph.logits->shape[3]));
        DEBUG_LOG(format("Engine:: Built the computational DAG for {}", phase.to_string()));
    }

    void Engine::initialize_cgraph(cgraph::CGraph& cgraph, bool prefill){

        // 1. create the input-tensor (1st tensor) of the cgraph; it points to the prompt's tokens
        // a. init
        const tensor::OP          op= tensor::OP::NOOP;
        const tensor::RESIDENCY  res= tensor::RESIDENCY::HEAP;
        const tensor::DTYPE    dtype= tensor::DTYPE::U32;
        const string            name= format("Tensor #0, DType: {}, Operation: {}", tensor::to_string(dtype), "read_input");
        vector<uint32_t>       shape( tensor::Tensor::MAX_N_DIMS, 1 );
        shape[0]= prefill ? stage.size() : shape[0];

        // b.i. create tensor
        cgraph.input= new tensor::Tensor(op, {}, res, dtype, shape, name);
        // ii.. set the address
        cgraph.input->address= prefill ? static_cast<void*>(stage.data()) : static_cast<void *>(&cgraph.input_token);

        // 2. create the 2nd tensor [which maps: tokens -> embeddings]; this is the 1st tensor which uses the cgraph's arena
        cgraph.create_tensor(tensor::OP::EMBED_TOKEN, {cgraph.input, arch.token_embed});

        DEBUG_LOG(format("Engine: Input: name: {}, shape: {}, {}, {}, {}", cgraph.input->name, cgraph.input->shape[0], cgraph.input->shape[1], cgraph.input->shape[2], cgraph.input->shape[3]));
    }

    template<typename T>
    void print(tensor::Tensor const* t){

        const uint64_t n_cols= t->shape[0];
        const uint64_t n_rows= t->shape[1];
        
        T const * ptr= static_cast<T const *>(t->address);

        cout << format("Matrix: (n_cols, n_rows): ({}, {})\n", n_cols, n_rows);
        cout << format("max & min value: ({}, {})\n", *max_element(ptr, ptr + n_cols), *min_element(ptr, ptr + n_cols));
        for(uint32_t i= 0; i < n_rows; ++i){
            if (i == 2){
                i= max<uint32_t>(2, n_rows - 2);
                cout << "...\n";
            }
            for(uint32_t j= 0; j < n_cols; ++j){
                if (j == 3){
                    j= max<uint32_t>(3, n_cols - 3);
                    cout << " ... ";
                }
                cout << format("{}, ", *(ptr + i * n_cols + j));
            }
            cout << "\n\n";
        }
    }

    void Engine::read_prompt(){
        // desc: read a prompt from the stdin

        cout << "\nUser < ";

        // " " i.e., space is a delimiter, when reading from stdin, consequently std::cin read only the first word.
        getline(cin, prompt);

        // tokenize: string -> uint32_t
        tokens= tokenizer.tokenize(prompt);

        // set the view
        stage= tokens;
    }

    void Engine::prefill(){

        // 1. prefill phase: fill the KV caches & infer the next token
        cerr << "\nLLM > Prefilling the context ...\n";
        if (tokens.size() < N_TOKENS_BATCH){
            // a. build the DAG
            build_network(Phase::PREFILL);
            // b. compute logits
            prefiller.forward_pass();
            /*
            c. update "n_context" aka no. of tokens which compose the context
            ~ the predicted token \notin the KVCache, because it was not used to predict a new token
            */
            n_context+= prefiller.input->shape[0];
        }
        else{
            span<uint32_t> entire_prompt= tokens;
            for(uint32_t i= 0, n= tokens.size(); i < n; i+=N_TOKENS_BATCH){
                DEBUG_LOG(format("Prefill Stage #{}", i/N_TOKENS_BATCH+1));

                const uint32_t j = min(n, i+N_TOKENS_BATCH);

                // a.i. process the prompt in stages
                stage= entire_prompt.subspan(i, j % N_TOKENS_BATCH == 0 ? N_TOKENS_BATCH : j % N_TOKENS_BATCH);
                
                // a.ii. build the DAG
                if (i == 0 || j -i != N_TOKENS_BATCH){
                    // when rebuilding, delete the previous DAG
                    prefiller.nodes.clear();
                    prefiller.arena.reset();
                    
                    build_network(Phase::PREFILL);
                }
                else // or reuse it; i must advance the pointer
                    prefiller.input->address = static_cast<void *>(stage.data());
                
                // b. compute logits
                prefiller.forward_pass();
                /*
                c. update "n_context" aka no. of tokens which compose the context
                ~ the predicted token \notin the KVCache, because it was not used to predict a new token
                */
                n_context+= prefiller.input->shape[0];
            }
        }

        // 2.include the prompt's tokens in Engine::context
        context.insert(context.end(), tokens.begin(), tokens.end());
        
        // 3. updates the set of seen-tokens; used to penalize repetition when sampling a prediction
        mark_seen(tokens);
        
        // 4. sample 1 token [from the logits]
        pred= sampler.sample(prefiller.logits, seen);

        // 5. free reserved memory
        prefiller.arena.reset();
        prefiller.nodes.clear();
    }

    void Engine::decode(){
        // desc: decode

        cerr << "\nLLM >";
        do {
            // prediction is [an] autogressive [mechanism] 
            decoder.input_token= pred;
            // store
            context.push_back(pred);
            // print to the console
            stdout(pred);
            // decode: compute logits
            decoder.forward_pass();
            // update n_context
            n_context++;
            // update the set of seen-tokens; used to penalize repetition when sampling a prediction
            mark_seen(decoder.input_token);
            // sample 1 token [from the logits]
            pred= sampler.sample(decoder.logits, seen);
        } while(pred != 151643 && pred != arch.metadata.eos_token_id); // 151643 maps to <|endoftext|>
        cerr << endl;
    }

    void Engine::start(){
        
        while (true){
            // read user's prompt
            read_prompt();

            if (prompt == "/exit")
                break;
            
            // prefill
            #ifdef DEBUG
                auto start   = chrono::steady_clock::now();
            #endif
            prefill();
            #ifdef DEBUG
                auto end     = chrono::steady_clock::now();
                auto msec = chrono::duration_cast<chrono::milliseconds>(end - start);
                DEBUG_LOG(format("prefilling: processed {} tokens in {} msec", n_context, msec.count()));
            #endif

            uint32_t n_prefil= n_context;

            // decode
            #ifdef DEBUG
                start= chrono::steady_clock::now();
            #endif
            decode();
            #ifdef DEBUG
                end  = chrono::steady_clock::now();
                //auto sec = chrono::duration_cast<chrono::seconds>(end - start);
                msec = chrono::duration_cast<chrono::milliseconds>(end - start);
                DEBUG_LOG(format("decoding: generated {} tokens in {} msec", n_context - n_prefil, msec.count()));
            #endif

            DEBUG_LOG(format("n_context : {}", n_context));
        }

        cout << "\n--- End ---\n";
    }
}
