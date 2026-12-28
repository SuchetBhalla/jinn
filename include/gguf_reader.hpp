#pragma once
#include "common.hpp"
#include <cassert>
#include <string>
#include <iostream>
#include <cstdio>
#include <cerrno>
#include <climits>
#include <stdexcept>
#include <map>
#include <type_traits>
#include <vector>
#include <cstring>
#include <cstdint>
#include <string_view>
#include <cstddef>
#include <memory>
#include <cstdlib>

#define READ_OR_RETURN(target) \
    do { \
        if (!read(target)) \
            return false; \
    } while(0)

using namespace std;

namespace gguf{

    struct GGUFRegistry{
        /*
        desc: This is a static class. It stores information from
            fpath:
                1. llama.cpp/ggml/include/gguf.h
                2. llama.cpp/ggml/src/gguf.cpp
        */

        // compile-time check
        static_assert(sizeof(size_t) <= 8);

        // default-values
        static constexpr uint32_t MAX_ELEMENTS_ARRAY= 1<<30; // == 2^30 requires, 31 bits
        static constexpr uint32_t MAX_LENGTH_STRING = 1<<30;
        static constexpr uint64_t MEMORY_ALIGNMENT= 32;
        static constexpr string_view MAGIC= "GGUF";
        static constexpr uint32_t MAX_N_DIMS= 4;
        static constexpr uint32_t MAX_N_SRC = 3;
        static constexpr uint32_t VERSION= 3;

        /*
        a valid .gguf file starts with "GGUF"
        without a null to terminate the string
        for convenience, i read the 1st 4 bytes into a uint32_t
        to make the comparision convenient, i define this extra variable
        */
        static constexpr uint32_t MAGIC_INT=
            static_cast<uint32_t>(MAGIC[0]) |
            static_cast<uint32_t>(MAGIC[1]) << 8 |
            static_cast<uint32_t>(MAGIC[2]) << 16|
            static_cast<uint32_t>(MAGIC[3]) << 24;

        enum GGUF_TYPE {
            UINT8   = 0,
            INT8    = 1,
            UINT16  = 2,
            INT16   = 3,
            UINT32  = 4,
            INT32   = 5,
            FLOAT32 = 6,
            BOOL    = 7,
            STRING  = 8,
            ARRAY   = 9,
            UINT64  = 10,
            INT64   = 11,
            FLOAT64 = 12,
            GGUF_TYPE_COUNT, // marks the end of the enum
        };

        // map: GGUF_TYPE -> size_t
        static constexpr size_t sizes[GGUF_TYPE_COUNT]= {
            sizeof(uint8_t),
            sizeof(int8_t),
            sizeof(uint16_t),
            sizeof(int16_t),
            sizeof(uint32_t),
            sizeof(int32_t),
            sizeof(float),
            sizeof(uint8_t),// BOOL
            0,              // STRING
            0,              // ARRAY
            sizeof(uint64_t),
            sizeof(int64_t),
            sizeof(double),
        };

        // map: GGUF_TYPE -> size_t
        static constexpr size_t get_size(GGUF_TYPE x){
            // desc: return the # of bytes required to store each GGUF_TYPE
            return (x >= 0 && x < GGUF_TYPE_COUNT) ? sizes[x] : 0;
        }

        // compile-time checks
        static_assert(MEMORY_ALIGNMENT % 32 == 0, "Memory-alignment must be a multiple of 32");
        static_assert(13 == GGUF_TYPE_COUNT, "GGUF_TYPE_COUNT != 13");
    };

    struct GGMLRegistry{
        /*
        desc: this is a static class. it stores information from
            fpath: llama.cpp/ggml/include/ggml.h
        */

        // refer: enum GGML_TYPE {
        enum struct GGML_TYPE {
            F32     = 0,
            F16     = 1,
            I8      = 24,
            I16     = 25,
            I32     = 26,
            I64     = 27,
            F64     = 28,
            GGML_TYPE_COUNT   = 42, // marks the end of the enum
        };

        // methods
        static constexpr size_t get_size(GGML_TYPE x){
            // desc: return the # of bytes required to store each GGMLRegistry::GGML_TYPE
            switch(x){
                case(GGML_TYPE::F32): return sizeof(float);
                case(GGML_TYPE::F16): return sizeof(float)/2;
                case(GGML_TYPE::I8) : return sizeof(int8_t);
                case(GGML_TYPE::I16): return sizeof(int16_t);
                case(GGML_TYPE::I32): return sizeof(int32_t);
                case(GGML_TYPE::I64): return sizeof(int64_t);
                case(GGML_TYPE::F64): return sizeof(double);
                default:
                    throw runtime_error("gguf:: Unsupported GGML_TYPE");
            }
        }

        // compile-time check
        static_assert(static_cast<int>(GGML_TYPE::GGML_TYPE_COUNT) == 42, "GGML_TYPE_COUNT != 42");
    };

    class KV{
        // desc: stores key-value pairs

        // stores the key
        const string k;
        // stores the value; it is stored in either 'bytes' or 'strings'
        vector<byte> bytes;
        vector<string> strings;
        // interpret the bytes as an array?
        const bool is_array_;
        // dtype of the value
        const GGUFRegistry::GGUF_TYPE dtype;

        // map: cpp data_type -> GGUF_TYPE
        template<typename T>
        inline static constexpr bool always_false_v= false;

        public:
        template<typename T>
        constexpr GGUFRegistry::GGUF_TYPE get_type();

        // overloaded constructors
        KV(string k, string val);
        KV(string k, vector<string> val);
        template<typename T>
        requires is_trivially_copyable_v<T> // SFINAE; T \not in string
        KV(string k, const T val);
        template<typename T>
        requires is_trivially_copyable_v<T> // SFINAE; T \not in string
        KV(string k, const vector<T>& val);

        // methods
        string const& get_key() const;
        const size_t get_ne() const;
        const bool is_array() const;
        const vector<string>& get_strings();
        template<typename T>
        const T& get_val(const size_t i= 0) const;
        const GGUFRegistry::GGUF_TYPE& get_type() const;

        template<typename T>
        requires is_trivially_copyable_v<T> // to ensure that memcpy() is safe to use
        vector<T> get_array(){
            vector<T> vec(get_ne());
            memcpy(vec.data(), bytes.data(), bytes.size());
            return vec;
        }
    };

    struct alignas(common::MEMORY_ALIGNMENT) Tensor{ // if not read_only, then use struct alignas(32) Tensor
        const string name;
        const GGMLRegistry::GGML_TYPE dtype;
        const uint32_t n_dims;
        uint64_t shape[GGUFRegistry::MAX_N_DIMS]= {1, 1, 1, 1};
        uint64_t offset;

        Tensor(string name, GGMLRegistry::GGML_TYPE dtype, uint32_t n_dims, uint64_t const* shape_tensor, uint64_t offset);

        const uint64_t get_nbytes();
    };

    struct Header{
        // stores the .gguf file's metadata
        uint32_t magic, version;
        int64_t n_tensors, n_kv;
        size_t n_bytes;
    };

    class GGUFReader{
        // stores fpath to .gguf file
        const string fpath;
        FILE* fptr;

        // stores the .gguf file's (i.e,, the LLM's) metadata
        unique_ptr<Header> header;
        vector<KV> kv;
        // tensors' metadata
        vector<Tensor> tensors;
        // tensors
        common::aligned_ptr llm;

        const bool load_llm;
        map<string, size_t> index_key;


        // overloaded 'read()': read() is used to read 1 element from the .gguf file
        template<typename T>
        bool read(T&);
        template<typename T>
        bool read(vector<T>&, const size_t);
        bool read(bool&);
        bool read(string&);
        bool read(void* , const size_t);
        bool read(GGUFRegistry::GGUF_TYPE&);
        bool read(GGMLRegistry::GGML_TYPE&);

        bool fread();
        bool fclose();
        bool read_kv();
        bool read_llm();
        bool read_tensor();
        bool load_tensors();
        uint64_t read_fbytes();
        template<typename T>
        bool util_read_kv(string const&, const bool is_array, const size_t n);

        public:
        GGUFReader(string const& fpath, bool load_llm= true);
        ~GGUFReader();

        // methods
        void print_metadata();
        KV* get_kv(string const&);
        common::aligned_ptr move_llm();
        vector<Tensor> move_tensors();
        void print_tensors(bool compress= true);
    };
}

// contains templates
#include "gguf_reader.tpp"
