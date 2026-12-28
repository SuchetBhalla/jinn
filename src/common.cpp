#include "common.hpp"
#include <iostream>
#include <cstring>
#include <cerrno>
#include <new>

using namespace std;

namespace common{

    aligned_ptr malloc(size_t n_bytes, size_t memory_alignment){
        /*
        desc:
        1. compute the smallest number >= n_bytes, which is a multiple of memory_alignment
        2. allocate aligned-memory; uses RAII
        refer: https://man7.org/linux/man-pages/man3/posix_memalign.3.html

        also, sets the padded-bytes to 0x00
        - this protects the [mathematical-] kernels from random-values in padded-bytes
        */

        if (n_bytes == 0)
            return nullptr;
        
        //
        size_t n_bytes_padded= pad_bytes(n_bytes, memory_alignment);

        //
        void *ptr= nullptr;
        int err= posix_memalign(&ptr, memory_alignment, n_bytes_padded);
        
        // success
        if (err == 0){

            /*
            set the padded bytes to 0x00
            - this protects the kernels from random-values in padded-bytes
            */
            memset(static_cast<uint8_t*>(ptr) + n_bytes, 0, n_bytes_padded - n_bytes);
            
            return aligned_ptr{ptr};
        }

        // failure
        DEBUG_LOG("Failed to acquire aligned memory");
        switch(err){
            case(EINVAL):
                cerr << "Alignment must be a power of 2.\n"; break;
            case(ENOMEM):
                cerr << "Out of memory\n"; break;
            default:
                cerr << "Unknown error, when using posix_memalign(). Error code: " << err << "\n"; break;
        }

        // terminate the process
        abort();
    }

    void bzero(void * arena, uint64_t block_size, uint64_t block_used, uint64_t n_blocks){
        /*
        desc: per block, set the padded bytes to 0x00
        - this protects the kernels from random-values in padded-bytes

        assumption: the arena is composed of blocks, of a uniform-size
        */

        uint8_t *ptr= static_cast<uint8_t *>(arena);
        const uint64_t cnt= block_size - block_used;
        for(int i= 0; i < n_blocks; ++i)
            memset(ptr + block_used + i * block_size, 0, cnt);   
    }

    void error_check(bool b, string s){
        // desc: if the boolean is false, print the string to stderr, then abort this process
        if (!b){
            cerr << format("ERROR: {}\n", s);
            abort();
        }
    }
}