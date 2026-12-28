#pragma once
#include "models/platform.hpp"
#include "architecture.hpp"
#include "threadpool.hpp"
#include "tokenizer.hpp"
#include "sampler.hpp"
#include "cgraph.hpp"
#include "dsa.hpp"
#include <ranges>

// the current objective is to build the cgraph

namespace engine{

  constexpr uint32_t N_TOKENS_BATCH= 256;

  struct Phase{

    enum VALUE {
      DECODE,
      PREFILL
    };

    VALUE value;

    Phase(VALUE);

    string to_string() const;
  };

  string to_string();

  struct Engine{

    // members
    arch::Architecture arch;
    const arch::LLM_MODEL model{arch::LLM_MODEL::UNSUPPORTED_MODEL};
    sampler::Sampler sampler;
    const tokenizer::Tokenizer tokenizer;
    const cgraph::KVCache kvcache;
    const threadpool::ThreadPool threadpool;
    cgraph::CGraph prefiller, decoder;
    dsa::FrozenSet control_tokens;// stores control-tokens of the LLM

    dsa::FlatSet seen;            // an ordered_set of observed tokens; Q. why ordered? Ans. refer step 1 in the method sampler::Sampler::sample(*args)
    vector<uint32_t> context;     // stores the tokens which compose the context
    uint32_t n_context{0};        // stores the no. of tokens which compose the context == no. of tokens in the KV caches
    
    string prompt;                // stores the latest prompt [input by the user]
    vector<uint32_t> tokens;      // stores the tokens which compose the current prompt
    span<uint32_t> stage;         // a view into tokens; it enables processing the tokens in batches
    
    uint32_t pred;               // stores the generated token

    // methods
    Engine(string const& fpath,     sampler::Config::Params const& params, bool load_llm);
    Engine(gguf::GGUFReader reader, sampler::Config::Params const& params);
    
    dsa::FrozenSet get_control_tokens(tokenizer::Tokenizer const& tokenizer);
    void initialize_cgraph(cgraph::CGraph&, bool prefill);
    void build_network(Phase phase= Phase::PREFILL);
    void reserve_capacity(cgraph::CGraph&);
    arch::LLM_MODEL identify_model();
    void build_architecture();
    void forward_pass();
    void read_prompt();
    void prefill();
    void decode();
    void start();

    // inline methods
    void stdout(uint32_t token) noexcept {
      /*
      desc: print this token to the console if it \notin control_tokens
      fact: 
      - control-tokens occur at the end of an LLM's vocabulary i.e., metadata.tokens 
      - Engine::control_tokens is sorted in ascending-order

      thus, membership-check `control_tokens.contains(token)` can be replaced with the `token < control_tokens[0]`
      */
      if (token < control_tokens[0])
        cerr << tokenizer.detokenize(token);
    }

    void mark_seen(uint32_t token) noexcept {
      /*
      desc: consider this token as seen if it \notin control_tokens
      fact: 
      - control-tokens occur at the end of an LLM's vocabulary i.e., metadata.tokens 
      - Engine::control_tokens is sorted in ascending-order

      thus, membership-check `control_tokens.contains(token)` can be replaced with the `token < control_tokens[0]`
      */
      if (token < control_tokens[0])
        seen.insert(token);
    }

    void mark_seen(vector<uint32_t> const& tokens) noexcept {
      /*
      desc: consider these tokens as seen \forall values \notin control_tokens
      fact: 
      - control-tokens occur at the end of an LLM's vocabulary i.e., metadata.tokens 
      - Engine::control_tokens is sorted in ascending-order

      thus, membership-check `control_tokens.contains(token)` can be replaced with the `token < control_tokens[0]`
      */

      // copy; can be omitted
      vector<uint32_t> vec{tokens};

      // get unique tokens
      sort(vec.begin(), vec.end());
      auto last= unique(vec.begin(), vec.end());
      
      // retrieve the position where the 1st control-token occurs
      //auto end= lower_bound(vec.begin(), last, control_tokens[0]);
      vec.erase(lower_bound(vec.begin(), last, control_tokens[0]), vec.end());

      // update seen
      seen.insert(vec);
    }
  };

}
