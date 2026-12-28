#pragma once
#include <iostream> 
#include <cstdlib>
#include <format>
#include <memory>

#ifdef DEBUG
    #define DEBUG_ERROR_CHECK(boolean, msg) \
        do{ \
            if (!(boolean)) { \
                std::cerr << std::format("[ERROR] {}\n", msg); \
                std::abort(); \
            } \
        } while(0)
    
    #define DEBUG_LOG(msg) do{ std::cerr << std::format("[DEBUG] {}\n", msg);} while(0)
    
    #define DEBUG_UNREACHABLE(msg) \
        do{ \
            std::cerr << std::format("[ERROR] {}\n", msg); \
            __builtin_unreachable(); \
        } while(0)
#else
    #define DEBUG_ERROR_CHECK(boolean, msg) \
        do{ \
            if (!(boolean)) { \
                std::abort(); \
            } \
        } while(0)

    #define DEBUG_LOG(msg) do{} while(0)
    
    #define DEBUG_UNREACHABLE(msg) do{ __builtin_unreachable(); } while(0)
#endif

namespace common{

    // configuration
    
    // memory alignment; 1 cache line == 64 bytes
    constexpr uint64_t MEMORY_ALIGNMENT = 64;
    static_assert(     MEMORY_ALIGNMENT % 64 == 0, "common:: Memory-alignment must be a multiple of 64");
    
    // no. of rows, used in GEMM
    constexpr uint64_t GEMM_R  = 4;
    static_assert(     GEMM_R <= 4, "common:: required GEMM_R <= 4, to satisfy x^2 + 2*x <= 32 ZMMs");
    
    // my processor has 4 physical cores
    constexpr uint8_t N_THREADS= 4;
    
    // y | x + padding
    constexpr uint64_t pad(const uint64_t x, const uint64_t y){
        // desc: return the smallest no. >= x, which is a multiple of y
        return (x + y - 1) & ~(y - 1);
    }

    constexpr uint64_t pad_bytes(const uint64_t n_bytes, const uint64_t memory_alignment= MEMORY_ALIGNMENT){
        // desc: return the smallest number >= n_bytes, which is a multiple of memory_alignment
        return pad(n_bytes, memory_alignment);
    }

    // aligned malloc
    // functor
    struct ArrayDeleter{
        void operator()(void *ptr) const noexcept{
            std::free(ptr);
        }

        /*
        void operator()(void const * ptr) const noexcept{
            //'const_cast' removes the compiler's restriction on a pointer or reference;
            std::free( const_cast<void *>(ptr));
        }
        */
    };

    using aligned_ptr= std::unique_ptr<void, ArrayDeleter>;
    //using const_aligned_ptr= std::unique_ptr<const void, ArrayDeleter>; // was written to store the LLM's weights
    aligned_ptr malloc(size_t n_bytes, size_t memory_alignment= MEMORY_ALIGNMENT);
    void bzero(void * arena, uint64_t block_size, uint64_t block_used, uint64_t n_blocks);

    // function declaration
    void error_check(bool b, std::string s);
}