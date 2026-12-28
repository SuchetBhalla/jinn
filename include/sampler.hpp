#pragma once
#include "architecture.hpp"
#include "kernels.hpp"
#include "tensor.hpp"
#include "dsa.hpp"
#include <immintrin.h>
#include <algorithm>
#include <flat_set>
#include <stdfloat>
#include <cstring>
#include <numeric>
#include <random>
#include <ranges>
#include <array>
#include <span>

using namespace std;

namespace sampler{

    struct Config{

        struct Params{
            float
                temperature= 0.1f,
                top_p= 0.7f,
                min_p= 0.0625f,
                presence_penalty= 0.3f,
                repetition_penalty= 1.15f;
            
            uint32_t
                top_k= 15;

            Params() = default;
            Params(Params const&); // aka a copy constructor
        };

        Params params;
        uint32_t seed;
        uint32_t n_valid_vocab; //? currently set to metadata.n_vocab

        Config(arch::Metadata const& metadata, Params const& params, uint32_t seed= 0);
    };

    struct Sampler{
        
        const Config config;
        mt19937 rng;

        dsa::MinHeap heap;
        dsa::StaticVector<uint32_t> token_ids;
        dsa::StaticVector<float> values; // stores: first logits, then probabilities

        Sampler(Config const& config);
        uint32_t sample(tensor::Tensor const * tensor, dsa::FlatSet const& seen) noexcept;
    };
}