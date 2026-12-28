#include "architecture.hpp"

using namespace std;

namespace arch{

    LLM_ARCH to_arch(string const& str){
        // desc: map: string -> LLM_ARCH
        if (str == string("qwen2"))
            return LLM_ARCH::QWEN2;
        //else if (str == "llama")
        //    return LLM_ARCH::LLAMA;
        else
            DEBUG_UNREACHABLE("arch:: Unsupported architecture: " + str);
    }

    string to_string(LLM_ARCH x){
        switch(x){
            case arch::LLM_ARCH::QWEN2:
                return "qwen2";
          default:
              DEBUG_UNREACHABLE("arch:: Unsupported architecture");
        }
    }

    string to_string(LLM_MODEL x){
        switch(x){
            case arch::LLM_MODEL::LLM_0_5_B:
                return "0.5B";
          default:
              DEBUG_UNREACHABLE("arch:: Unsupported LLM");
        }
    }

    Metadata::Metadata(gguf::GGUFReader& reader) : 
        tmp_arch(              reader.get_kv("general.architecture"                      )->get_val<string>()),
        arch( to_arch(tmp_arch) ),

        tokens(                reader.get_kv("tokenizer.ggml.tokens"                     )->get_strings()),
        merges(                reader.get_kv("tokenizer.ggml.merges"                     )->get_strings()),
        token_type(            reader.get_kv("tokenizer.ggml.token_type"                 )->get_array<uint32_t>()),
        
        tmp_n_vocab( tokens.size() ),
        n_vocab( static_cast<uint32_t>(tmp_n_vocab) ),
        n_valid_vocab( sizeof_vocab(token_type) ),
        n_blocks(              reader.get_kv(tmp_arch+".block_count"                     )->get_val<uint32_t>()),
        context_length(        reader.get_kv(tmp_arch+".context_length"                  )->get_val<uint32_t>()),
        n_emb(                 reader.get_kv(tmp_arch+".embedding_length"                )->get_val<uint32_t>()),
        n_ffn(                 reader.get_kv(tmp_arch+".feed_forward_length"             )->get_val<uint32_t>()),
        n_heads(               reader.get_kv(tmp_arch+".attention.head_count"            )->get_val<uint32_t>()),
        n_kv_heads(            reader.get_kv(tmp_arch+".attention.head_count_kv"         )->get_val<uint32_t>()),
        bos_token_id(          reader.get_kv("tokenizer.ggml.bos_token_id"               )->get_val<uint32_t>()),
        eos_token_id(          reader.get_kv("tokenizer.ggml.eos_token_id"               )->get_val<uint32_t>()),
        // existence of 'padding_token_id' is optional
        // refer: https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/blob/main/Qwen2.5-0.5B-Instruct-f16.gguf
        tmp_kv( reader.get_kv("tokenizer.ggml.padding_token_id") ),
        padding_token_id( tmp_kv == nullptr ? bos_token_id : tmp_kv->get_val<uint32_t>() ),
        
        add_bos_token(         reader.get_kv("tokenizer.ggml.add_bos_token"              )->get_val<bool>()),
        
        layer_norm_rms_epsilon(reader.get_kv(tmp_arch+".attention.layer_norm_rms_epsilon")->get_val<float>()),
        freq_base(             reader.get_kv(tmp_arch+".rope.freq_base"                  )->get_val<float>()),
        
        chat_template(         reader.get_kv("tokenizer.chat_template"                   )->get_val<string>())
    {
        // desc: copy the model's metdata from 'reader' into this
        DEBUG_ERROR_CHECK(tmp_n_vocab <= static_cast<uint64_t>(UINT32_MAX), "arch:: n_vocab > the max. 32-bit signed integer. Thus, uint32_t cannot be used to access the tokens.");
        DEBUG_ERROR_CHECK(tokens.size() == token_type.size(), "tokens.size() != token_type.size()");

        DEBUG_LOG( format("architecture:: Valid vocabulary: {}/{}", n_valid_vocab, n_vocab) );
    }

    uint32_t Metadata::sizeof_vocab(vector<uint32_t> const& token_type) const noexcept{
        // desc: get the size of the LLM's vocabulary
        uint32_t i= token_type.size() - 1;
        while(token_type[i] != 4)
            --i;
        return i;
    }

    Architecture::Architecture(gguf::GGUFReader& reader) : metadata(Metadata(reader)), llm(reader.move_llm()), \
        tensors(move_tensors(reader)), map_tensors(create_map()){
        /*
        desc:
        1. copy the model's metdata into the member 'metadata'
        2. transfer ownership of reader.llm to member 'llm'
        3. creates a vector<tensor::Tensor> from vector<gguf::Tensor>
            - also creates a map: tensor::Tensor.name -> tensor::Tensor*
            - which is required to group the tensors into [transformer-]blocks
        */

        DEBUG_LOG("Created instance of Architecture");
    }

    vector<tensor::Tensor> Architecture::move_tensors(gguf::GGUFReader& reader){
        // desc: creates a vector<tensor::Tensor> from (vector<gguf::Tensor>) reader.tensors

        DEBUG_ERROR_CHECK(llm.get() != nullptr, "arch:: failed to gain ownership of the 'llm' from the GGUFReader");

        vector<gguf::Tensor> gguf_tensors= reader.move_tensors();
    
        vector<tensor::Tensor> _tensors_;
        _tensors_.reserve(gguf_tensors.size());
    
        for(size_t i= 0; i < gguf_tensors.size(); ++i)
            _tensors_.emplace_back(gguf_tensors[i], llm.get());

        return _tensors_;
    }

    map<string, ptensor> Architecture::create_map(){
        /*
        desc: creates a map: tensor::Tensor.name -> tensor::Tensor*
        which is required to group the tensors into [transformer-] blocks
        */
        map<string, ptensor> _map_tensors_;
        for(tensor::Tensor& t : tensors)
            _map_tensors_[t.name]= &t;
        return _map_tensors_;
    }


    ptensor Architecture::find_tensor(string const& name, vector<uint32_t> const& shape, bool required) const noexcept {
        // desc: find a tensor with name 'name', and verify whether its shape (as stored in the .gguf file) matches the expected shape 'shape'

        // error check
        DEBUG_ERROR_CHECK(shape.size() == tensor::Tensor::MAX_N_DIMS, "shape.size() != Tensor::MAX_N_DIMS");

        auto it  = map_tensors.find(name);
        if (it  == map_tensors.end())
            if (required)
                DEBUG_UNREACHABLE("arch::Architecture::find_tensor(): Tensor not found: " + name);
            else
                return nullptr;

        ptensor t= it->second;
        // validate shape
        for(uint32_t i= 0; i < shape.size(); ++i)
            DEBUG_ERROR_CHECK(t->shape[i] == shape[i], "arch:: Unexpected shape");

        return t;
    }

    tensor::DTYPE Architecture::get_dtype(string const& name) const{
        // desc: returns the tensor's dtype
        auto   it  = map_tensors.find(name);
        if (it == map_tensors.end())
            throw runtime_error(format("tensor:: Tensor {} not found.", name));
        return it->second->dtype;
    }

    void Architecture::print_metadata() const{
        cout << "\nn_blocks: " << metadata.n_blocks;
        cout << "\ncontext_length: " << metadata.context_length;
        cout << "\nn_vocab: " << metadata.n_vocab;
        cout << "\nn_valid_vocab: " << metadata.n_valid_vocab;
        cout << "\nn_emb: " << metadata.n_emb;
        cout << "\nn_ffn: " << metadata.n_ffn;
        cout << "\nn_heads: " << metadata.n_heads;
        cout << "\nn_kv_heads: " << metadata.n_kv_heads;
        cout << "\nlayer_norm_rms_epsilon: " << metadata.layer_norm_rms_epsilon;
        cout << "\nfreq_base: " << metadata.freq_base;
        cout << "\nmerges.size(): " << metadata.merges.size();
        cout << "\ntokens.size(): " << metadata.tokens.size();
        cout << "\ntoken_type.size(): " <<metadata.token_type.size() << "\n";
        //cout << "\nchat_template(): " <<metadata.chat_template << "\n";
    }

    void Architecture::print_tensors(bool compress) const {

        bool flag= true;
        for(int64_t i= 0, n= tensors.size(), j= 3; i < n; ++i){
            if (compress && (j < i  && i < n-j)){
                if (flag){
                    flag= false;
                    cout << "\n.\n.\n.\n\n";
                }
                continue;
            }
            tensor::Tensor t= tensors[i];
            cout << "\nname: " << t.name << "\n";
            cout << "dtype: " << t.get_type() << "\n";
            cout << "shape: (" << t.shape[0] << ", " << t.shape[1] << ", " << t.shape[2] << ", " << t.shape[3] << ")\n";
            //cout << "stride: (" << t.stride[0] << ", " << t.stride[1] << ", " << t.stride[2] << ", " << t.stride[3] << ")\n";
            cout << "Address: " << t.address << "\n";
        }
    }
}
