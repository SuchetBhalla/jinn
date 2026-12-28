#include "sampler.hpp"

using namespace std;

namespace sampler{
    
    Config::Params::Params(Params const& params) : 
        temperature(max(0.0f, params.temperature)),
        
        top_p(min(1.0f, params.top_p)),
        min_p(max(0.0f, params.min_p)),
        
        presence_penalty(  max(0.0f, params.presence_penalty)),
        repetition_penalty(max(1.0f, params.repetition_penalty)),
        
        top_k(max<uint32_t>(0, params.top_k) )
    {}

    Config::Config(arch::Metadata const& metadata, Config::Params const& params, uint32_t seed) :
        n_valid_vocab(metadata.n_valid_vocab), seed(seed), params(params) {}

    Sampler::Sampler(Config const& config) :
        config(   config),
        heap(     config.params.top_k),
        rng(      config.seed),
        values(   config.n_valid_vocab),
        token_ids(config.n_valid_vocab)
    {
        // reserve memory
        //values(config.n_valid_vocab);
        
        // token_ids contain [0, config.n_valid_vocab)
        token_ids.resize(config.n_valid_vocab);
    }

    uint32_t Sampler::sample(tensor::Tensor const * tensor, dsa::FlatSet const& seen) noexcept {

        /*
        desc: returns 1 token_id, as a function of the logits
        
        refer:
            1. U(a, b): https://en.cppreference.com/cpp/numeric/random/uniform_real_distribution
            2. PRNG   : https://cplusplus.com/reference/random/mt19937/
        */
        
        float const * __restrict logits= static_cast<float const *>(tensor->address);

        // its size was never altered, thus it is commented-out of the program
        //token_ids.resize();

        /*
        1. [linearly-]penalize repetition [of tokens]
            positive & negative logits are divided & multiplied, repectively,
            making either less-likely
        */
        if (config.params.presence_penalty > 0.0f || config.params.repetition_penalty > 1.0f){
            
            // a. IO: copy the array of logits
            values.resize(); // defaults to its capacity == config.n_valid_vocab
            memcpy(values.data(), logits, config.n_valid_vocab * sizeof(float));

            /*
            Q. Why is "seen" of dtype "dsa::FlatSet"?
            Ans. 
            - the tokens \in seen are stored in a contiguous-array
            - the first (seen.size() / dsa::FlatSet::THRESHOLD * dsa::FlatSet::THRESHOLD) tokens are sorted, in ascending order.
            
            tokens [\in seen] \in the same cache-line are resident in L1 cache
            \implies the corresponding logits are also resident in the L1 cache
            */
            for(uint32_t token : seen){
                float& value= values[token];
                value-= config.params.presence_penalty;
                value = value > 0.0f ? value / config.params.repetition_penalty : value * config.params.repetition_penalty;
            }
        }

        // 2. top-k sampling: identify the top k logits
        
        // if k \in (0, dsa::MinHeap::MAX_CAPACITY), then i use a heap for top-k sampling
        if(config.params.top_k > 0 && config.params.top_k < dsa::MinHeap::MAX_CAPACITY){
            
            // a. clear [the heap] before usage
            heap.clear();

            // b. find top-k
            for(uint32_t i= 0; i < config.n_valid_vocab; ++i)
                heap.push( values[i], i );

            // c. sort the heap's data in descending order
            auto sorter= [](dsa::MinHeap::Pair const& a, dsa::MinHeap::Pair const& b){
                // sort based on logits
                return a.logit > b.logit;
            };
            sort(heap.begin(), heap.end(), sorter);
            
            // d. insert into the sampler's vectors
            values.resize(config.params.top_k);
            //token_ids.resize(config.params.top_k);

            span<const dsa::MinHeap::Pair> pairs= heap.view();
            for(uint32_t i= 0; i < config.params.top_k; ++i){
                values[i]   = pairs[i].logit;
                token_ids[i]= pairs[i].token_id;
            }
        }
        else{

            // a.i. IO: copy the array of logits
            if ( !(config.params.presence_penalty > 0.0f || config.params.repetition_penalty > 1.0f) ){
                values.resize(); // to values.capacity() == config.n_valid_vocab
                memcpy(values.data(), logits, config.n_valid_vocab * sizeof(float));
            }

            // case: configuration requires a deterministic-output
            if (config.params.temperature <= 0.0f)
                return static_cast<uint32_t>(max_element(values.begin(), values.end()) - values.begin());
            // else

            // ii. populate the array of token_ids, \in [0, config.n_valid_vocab)
            iota(token_ids.begin(), token_ids.end(), 0);

            // b. sort the vectors
            auto zipped= views::zip(values, token_ids);
            
            // define a function to sort based on value i.e., logit
            auto sorter= [](auto&& tuple){
                return get<0>(tuple);
            };

            // if k < config.n_valid_vocab, perform a partial sort,
            if (config.params.top_k > 0 && config.params.top_k < config.n_valid_vocab){
                ranges::partial_sort(zipped, zipped.begin() + config.params.top_k, ranges::greater{}, sorter);
                values.resize(config.params.top_k);
                //token_ids.resize(config.params.top_k);
            }
            // else sort the arrays completely
            else // top_k == 0
                ranges::sort(zipped, ranges::greater{}, sorter);
        }

        /*
        3. fused: application of
            a. temperature,
            b. exponentiation, &
            c. softmax(logits)
        */
        float * __restrict ptr= values.data();
            
        const float
            inv_temp= 1.0f / config.params.temperature,
            max_val = inv_temp * values[0];
        
        const __m512
            itemp = _mm512_set1_ps(inv_temp),
            vmax  = _mm512_set1_ps(max_val);
        
        __m512 vacc= _mm512_setzero_ps();

        const uint32_t
            n= values.size(),
            m= n & ~(15);

        // a. SIMD
        for (uint32_t i= 0; i < m; i+=16){
            // apply temperature & exponentiation
            const __m512 val= _mm512_fmsub_ps(_mm512_load_ps(ptr + i), itemp, vmax);
            
            const __m512 exp= kernels::exp_ps(val);
            
            // accumulate
            vacc= _mm512_add_ps(vacc, exp);
            
            // store
            _mm512_store_ps(ptr + i, exp);
        }

        float den= _mm512_reduce_add_ps(vacc);
        
        // b. scalar tail
        if (n > m){
            // apply temperature & exponentiation
            const __m512 val= _mm512_fmsub_ps(_mm512_load_ps(ptr + m), itemp, vmax);
            const __m512 exp= kernels::exp_ps(val);
            // store
            _mm512_store_ps(ptr + m, exp);
            // accumulate
            for (uint32_t i= m; i < n; ++i)
                den+= ptr[i]; 
        }

        // error-check
        if (den == 0.0f)
            values[0]= den= 1.0f;

        // c. conclude softmax
        const __m512 iden= _mm512_set1_ps(1.0f / den);
        for (uint32_t i= 0; i < n; i+=16)
            _mm512_store_ps(ptr + i, _mm512_mul_ps(iden, _mm512_load_ps(ptr + i)));

        // 4. top-p (nucleus-sampling): smallest-prefix whose cumulative-probability of occurence >= config.params.top_p
        if (config.params.top_p < 1.0f){
            float cum_probability= 0.0f;
            uint32_t retain= values.size();
            for(uint32_t i= 0; i < values.size(); ++i){
                cum_probability += values[i];
                if (cum_probability >= config.params.top_p){
                    retain= i+1;
                    break;
                }
            }
            values.resize(retain);
        }
        
        // 5. min-p: exclude values whose probability < top_probability * config.params.min_p
        if (config.params.min_p > 0.0f){
            const float threshold= values[0] * config.params.min_p;
            uint32_t retain= 1;
            while(retain < values.size() && values[retain] >= threshold)
                retain++;
            values.resize(retain);
        }

        // 8. renormalize, then sample
        float total= 0.0f;
        for(const float v : values)
            total+= v;
        
        // sample 1 [f32] no. from [0, total)
        uniform_real_distribution<float> dist(0.0f, total);
        const float random_number= dist(rng); // \in [0, total)
        float acc= 0.0f;
        for(uint32_t i= 0; i < values.size(); ++i){
            acc+= values[i];
            if (acc > random_number)
                return token_ids[i];
        }
        // to account for f32 rounding-error when random_number == (total - epsilon)
        return token_ids[values.size()-1];
    }
}