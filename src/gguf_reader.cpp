#include "gguf_reader.hpp"

namespace gguf{

    KV::KV(string k, string val) : k(move(k)), is_array_(false), dtype(get_type<string>()){
        strings.push_back(move(val));
    }

    KV::KV(string k, vector<string> val) : k(move(k)), is_array_(true), dtype(get_type<string>()), strings(move(val)){}

    // methods
    string const& KV::get_key() const {
        // desc: return the key's name
        return k;
    }

    const GGUFRegistry::GGUF_TYPE& KV::get_type() const {
        // desc: return the GGUF_TYPE
        return dtype;
    }

    const size_t KV::get_ne() const {
        // desc: return the # of elements, contained in the value

        DEBUG_ERROR_CHECK(dtype != GGUFRegistry::ARRAY, "gguf:: The 'type' of a KV object cannot be GGUF_TYPE::ARRAY. The member 'is_array_' stores this detail.");

        if (dtype == GGUFRegistry::STRING)
            return strings.size();

        size_t n= GGUFRegistry::get_size(dtype);
        DEBUG_ERROR_CHECK(n > 0, "gguf:: Unexpected error: # of elements in this KV is == 0");
        return bytes.size() / n;
    }

    const bool KV::is_array() const{
        return is_array_;
    }

    const vector<string>& KV::get_strings(){
        if (!is_array_)
            throw runtime_error("gguf:: The value != a vector of strings, of size > 1.");
        return strings;
    }

    Tensor::Tensor(string name, GGMLRegistry::GGML_TYPE dtype, uint32_t n_dims, uint64_t const* shape_tensor, uint64_t offset) : \
        name(move(name)), dtype(dtype), n_dims(n_dims), offset(offset){
        DEBUG_ERROR_CHECK(0 < n_dims && n_dims <= GGUFRegistry::MAX_N_DIMS, "GGUF: n_dims \\notin {1, 2, 3, 4}");
        for(int i= 0; i < n_dims; ++i)
            shape[i]= shape_tensor[i];
    }

    const uint64_t Tensor::get_nbytes(){
        // desc: return the # of bytes occupied by this tensor's data
        
        uint64_t n_bytes= static_cast<uint64_t>(GGMLRegistry::get_size(dtype));
        for(int i= 0; i < GGUFRegistry::MAX_N_DIMS; ++i)
            n_bytes*= shape[i];
        
        // round-up towards the nearest multiple of 'memory_alignment'
        return n_bytes;
    }

    // overloading 'read()'
    // read() is used to read 1 element from the .gguf file
    bool GGUFReader::read(string& dst){
        // read length
        uint64_t n_str;
        if (1 != std::fread(&n_str, 8, 1, fptr))
            return false;

        // read characters
        dst.resize(static_cast<size_t>(n_str));
        return n_str == std::fread(dst.data(), 1, n_str, fptr);
    }

    bool GGUFReader::read(bool& dst){
        // precaution against the byte \notin {0, 1}
        //cout << "bool\n";
        int8_t tmp= -1;
        READ_OR_RETURN(tmp);
        dst= tmp != 0; // == 0 => false, else true
        return true;
    }

    bool GGUFReader::read(GGUFRegistry::GGUF_TYPE& dst){
        int32_t tmp= -1; // ensures I read 4 bytes
        READ_OR_RETURN(tmp);
        if (tmp < 0 || tmp >= GGUFRegistry::GGUF_TYPE::GGUF_TYPE_COUNT){
            cerr << "gguf:: Invalid gguf type\n";
            return false;
        }
        dst= GGUFRegistry::GGUF_TYPE(tmp);
        return true;
    }

    bool GGUFReader::read(GGMLRegistry::GGML_TYPE& dst){
        //cout << "ggmltype\n";
        int32_t tmp= -1; // ensures I read 4 bytes
        READ_OR_RETURN(tmp);
        if (tmp < 0 || tmp >= static_cast<int32_t>(GGMLRegistry::GGML_TYPE::GGML_TYPE_COUNT)){
            cerr << "gguf:: Invalid ggml type\n";
            return false;
        }
        dst= GGMLRegistry::GGML_TYPE(tmp);
        return true;
    }

    bool GGUFReader::read(void* dst, const size_t n){
        const size_t m= std::fread(dst, 1, n, fptr); 
        if (m != n)
            cerr << format("gguf:: Bytes 1. Expected: {} 2. Read: {}\n", n, m);
        return m == n;
    }

    bool GGUFReader::read_kv(){
        // desc: read a key-value pair from a .gguf file & store into the member (vector<KV>) kv

        // init
        string k;
        GGUFRegistry::GGUF_TYPE type;
        size_t n= 1;
        bool is_array_= false;

        // read & store
        READ_OR_RETURN(k);
        READ_OR_RETURN(type);
        if (type == GGUFRegistry::ARRAY){
            is_array_= true;
            READ_OR_RETURN(type);
            READ_OR_RETURN(n);
        }

        switch (type){
            case GGUFRegistry::UINT8:
                return util_read_kv<uint8_t>(k, is_array_, n); break;
            case GGUFRegistry::INT8:
                return util_read_kv<int8_t>(k, is_array_, n); break;
            case GGUFRegistry::UINT16:
                return util_read_kv<uint16_t>(k, is_array_, n); break;
            case GGUFRegistry::INT16:
                return util_read_kv<int16_t>(k, is_array_, n); break;
            case GGUFRegistry::UINT32:
                return util_read_kv<uint32_t>(k, is_array_, n); break;
            case GGUFRegistry::INT32:
                return util_read_kv<int32_t>(k, is_array_, n); break;
            case GGUFRegistry::FLOAT32:
                return util_read_kv<float>(k, is_array_, n); break;
            case GGUFRegistry::BOOL:
                return util_read_kv<bool>(k, is_array_, n); break;
            case GGUFRegistry::STRING:
                return util_read_kv<string>(k, is_array_, n); break;
            case GGUFRegistry::UINT64:
                return util_read_kv<uint64_t>(k, is_array_, n); break;
            case GGUFRegistry::INT64:
                return util_read_kv<int64_t>(k, is_array_, n); break;
            case GGUFRegistry::FLOAT64:
                return util_read_kv<double>(k, is_array_, n); break;
            case GGUFRegistry::ARRAY:
                cerr << "gguf:: a .gguf file must not contain nested arrays" << endl;
                return false;
            default:
                cerr << "gguf:: unsupported GGUF_TYPE" << endl;
                return false;
        }
    }

    bool GGUFReader::read_tensor(){
        /*
        desc: read a tensor's metadata from a .gguf file
        storage: |name|n_dims|shape|GGMLType|offset|
        */

        // init
        string name;
        uint32_t n_dims;
        uint64_t shape[4], offset; // since 'n_dims' is un-initialized, I cannot write shape[n_dims]
        GGMLRegistry::GGML_TYPE type;

        // read
        READ_OR_RETURN(name);
        READ_OR_RETURN(n_dims);
        uint64_t ne= 1;
        for(uint64_t i= 0, tmp; i < n_dims; ++i){
            READ_OR_RETURN(tmp);
            shape[i]= tmp;
            ne*=tmp;
        }
        if (ne > static_cast<uint64_t>(GGUFRegistry::MAX_ELEMENTS_ARRAY)){
            cerr << "gguf:: Error: With the tensor at index " + to_string(tensors.size()) + " in the .gguf file.\n";
            throw runtime_error("gguf:: The # of elements in this tensor exceeds the hardcoded-limit");
        }
        READ_OR_RETURN(type);
        READ_OR_RETURN(offset);

        // store
        tensors.emplace_back(move(name), type, n_dims, shape, offset);
        return true;
    }

    bool GGUFReader::load_tensors(){
        /*
        desc: read [all] tensors' data into the buffer 'llm', at addresses aligned to common::MEMORY_ALIGNMENT [instead of the native GGUFRegistry::MEMORY_ALIGNMENT]
        - consequently, the offset [stored] in each tensor must be updated

        fact: In the .gguf file, the addresses of [all] tensors' data are aligned to GGUFRegistry::MEMORY_ALIGNMENT.
        \implies b/w subsequent tensors' data \exists padding.
        */

        static_assert(common::MEMORY_ALIGNMENT >= GGUFRegistry::MEMORY_ALIGNMENT, "This function was designed for this relation.");

        if (llm.get() == nullptr){
            cerr << "gguf:: \\nexists an arena for 'GGUFReader::llm'\n";
            return false;
        }

        uint8_t* ptr= static_cast<uint8_t*>(llm.get());
        uint64_t offset= 0;
        for(uint32_t i= 0, n= static_cast<uint64_t>(tensors.size()); i < n; ++i){
            
            Tensor& t= tensors[i];
            
            // read the tensor's data into the arena 'llm'
            const uint64_t
                sizeofTensor   = t.get_nbytes(),
                expected_memory= common::pad_bytes(sizeofTensor, GGUFRegistry::MEMORY_ALIGNMENT),
                reserved_memory= common::pad_bytes(sizeofTensor,       common::MEMORY_ALIGNMENT);

            // error check: for tensors \in [0, n-2], does expected_memory == the difference b/w the offsets of 2 consecutive tensors' data
            if (i < n-1 && tensors[i+1].offset - t.offset != expected_memory){
                cerr << format("gguf:: For the tensor at index {}, ", i) << \
                    format("expected_memory (i.e., sizeofTensor + padding) != difference b/w the offsets of tensors: {}, {}\n", i, i+1);
                DEBUG_LOG(format("expectation: {}, difference : {}\n", expected_memory, tensors[i+1].offset - t.offset));
                return false;
            }

            // set the extra-padding to 0x00
            memset(ptr+expected_memory, 0, reserved_memory - expected_memory);
            
            // read tensor's data to the [destination-address] ptr
            if (!read(ptr, expected_memory)){
                cerr << format("gguf:: Failed to read the {}^th tensor's data, named {}, into the arena 'llm'.\n", i, t.name);
                cerr << "todo: if this was the last tensor, then i know the cause. the .gguf file format does not require padding for the last tensor, whereas i attempted to read GGUFRegistry::MEMORY_ALIGNMENT | bytes.";
                return false;
            }

            // set tensor's offset
            t.offset= offset;

            // update offsets
            offset+= reserved_memory;
            ptr   += reserved_memory;
        }

        // error check: have i reached the EoF, after reading the last tensor's data?
        uint8_t tmp;
        if (std::fread(&tmp, 1, 1, fptr) == 0){
            if (feof(fptr)){ // true => We are at the EoF
                DEBUG_LOG("gguf:: Success. After reading the last tensor's data, we reached the EoF.");
            }
            else if (ferror(fptr)){
                cerr << "gguf:: Expected EoF. But an error occured, while reading.\n";
                return false;
            }
        }
        else{
            cerr << "gguf:: Expected EoF. But bytes remain in the .gguf file. Thus the tensors' data is corrupt.\n";
            return false;
        }

        return true;
    }

    bool GGUFReader::read_llm(){
        /*
        desc: reads the llm into RAM, from the .gguf file
        refer: https://en.cppreference.com/c/memory/aligned_alloc

        detail: GGUF uses 32-byte alignment, whereas I use 64-byte alignment
        thus, I must increase the padding b/w subsequent tensors.
        
        mechanism:
        1. allocate an arena
        2. Iterate over all tensors:
            - read 1 tensor's data into RAM, at a 64-byte aligned address
        */

        // ascertain size of the arena 'llm'
        uint64_t n_bytes= 0;
        for(Tensor& t: tensors) // sizeofTensor rounded-up to a multiple of common::MEMORY_ALIGNMENT
           n_bytes+= common::pad_bytes(t.get_nbytes(), common::MEMORY_ALIGNMENT);
        
        // set metadata
        header->n_bytes= n_bytes;

        // if load_llm == false, then do not load the LLM into RAM
        if (!load_llm){
            DEBUG_LOG("gguf:: User does not wish to load the LLM's tensors into RAM.");
            return true;
        }
        
        // create a buffer
        llm= common::malloc(n_bytes);
        
        // load tensors' data into this buffer
        if (!load_tensors())
            return false;

        DEBUG_LOG(format("gguf:: LLM loaded successfully. Occupies {} MiB", n_bytes/(1<<20)));
        return true;
    }

    uint64_t GGUFReader::read_fbytes(){
        /*
        desc: used to ascertain the # of remaining-bytes.
            - process: from the current position in 'ftptr', read till the EOF. return the no. of bytes, after restoring the current position.
            - used in llama.cpp, to ascertain the # of bytes which compose the LLM

        refer: https://man7.org/linux/man-pages/man3/ftell.3p.html
            - i use ftello because the returned-type is int64_t, whereas for ftell it is int32_t (which is limited to 2GB).
        */

        // read current-position
        int64_t cur= ftello(fptr);
        if (-1LL == cur){
            perror("gguf:: Failed to read the current-offset in the file");
            return 0;
        }

        // go to EOF
        if (-1LL == fseeko(fptr, 0, SEEK_END)){
            perror("gguf:: failed to set the current-offset to EOF");
            return 0;
        }

        // read current-position
        int64_t end= ftello(fptr);
        if (-1LL == end){
            perror("gguf:: Failed to get the offset at EOF");
            return 0;
        }

        // restore posistion [to original]
        if (-1LL == fseeko(fptr, cur, SEEK_SET)){
            perror("gguf:: Failed to restore the current-offset to the original.");
            return 0;
        }
        return static_cast<uint64_t>(end-cur);
    }

    GGUFReader::GGUFReader(string const& fpath, bool load_llm) : fpath(fpath), load_llm(load_llm){
        fptr= fopen(fpath.c_str(), "r");
        if (fptr == nullptr){
            perror("gguf:: Failed to open file");
            exit(EXIT_FAILURE);
        }
        
        // init
        header= make_unique<struct Header>();

        // read the .gguf file, then close it.
        if (!GGUFReader::fread())
            throw runtime_error("gguf:: An error occured while reading the .gguf file. View preceding errors");
    }

    GGUFReader::~GGUFReader(){

        //if (llm != nullptr)
        //    free(llm);

        /*
        if (tensors != nullptr)
            because i created each 'struct Tensor' with '::new'
            i must explicitly call its destructor, to ensure that
            the destructors of its members (specifically string) are called.
            Else each string will not free the heap.
            for(int64_t i= 0; i < header->n_tensors; ++i)
                tensors[i].~Tensor();
            free(tensors);
        */

        if (fptr != nullptr && std::fclose(fptr) == EOF)
            perror("gguf:: Error while closing file");
    }

    /*
    // Meyers' Singleton i.e., \exists 1 global instance of this class
    GGUFReader& GGUFReader::instance(string const& fpath){
        static GGUFReader obj(fpath);
        return obj;
    }
    */

    bool GGUFReader::fread(){
        /*
        desc: read the .gguf file, load the LLM & metadata into RAM, then close the file.
        structure: | 1. file's Metadata | 2. key-value pairs  | 3. tensors' metadata | 4. padding | 5. tensors' data i.e., the LLM | 
        */
        
        // 1. read the file's metadata
        READ_OR_RETURN(header->magic);
        READ_OR_RETURN(header->version);
        READ_OR_RETURN(header->n_tensors);
        READ_OR_RETURN(header->n_kv);

        if (header->magic != GGUFRegistry::MAGIC_INT){
            cerr << "gguf:: Magic number mismatch. Not a gguf file." << endl;
            return false;
        }

        if (header->version < 2 || header->version > 3){
            cerr << format("gguf:: version {} is not supported.", header->version) << endl;
            return false;
        }

        // 2. read all key-value pairs
        kv.reserve(header->n_kv);
        for(int64_t i= 0; i < header->n_kv; ++i){
            try{
                read_kv();
                index_key[kv[i].get_key()]= i; // store this key's index in the (vector<KV>) kv
            }
            catch(const exception& e){
                cerr << "gguf:: Exception in reading key-value pairs, at index: " << i << "/" << header->n_kv << endl;
                cerr << "gguf:: Type: " << typeid(e).name() << endl;
                cerr << "gguf:: Message: " << e.what() << endl;
                return false;
            }
        }

        // 3. read tensors' metadata
        tensors.reserve(header->n_tensors);
        for(int64_t i= 0; i < header->n_tensors; ++i){
            try{
                read_tensor();
            }
            catch(const exception& e){
                cerr << "gguf:: Exception in reading tensors' metadata, at index: " << i << "/" << header->n_tensors << endl;
                cerr << "gguf:: Type: " << typeid(e).name() << endl;
                cerr << "gguf:: Message: " << e.what() << endl;
                return false;
            }
        }

        /*
        4. Skip padding to reach the LLM. Round-up the offset in the .gguf file, to the nearest multiple of GGUFRegistry::MEMORY_ALIGNMENT
        because the tensor' data begins there.
        */
        // a. read current offset
        int64_t cur= ftello(fptr);
        if (-1LL == cur){
            perror("gguf:: Failed to read the current-offset in the file");
            return false;
        }
        // b. ascertain the new position
        int64_t offset= common::pad_bytes(cur, GGUFRegistry::MEMORY_ALIGNMENT);
        // c. offset
        if (-1LL == fseeko(fptr, offset, SEEK_SET)){
            perror(format("gguf:: Failed to move the current-offset to position {}.", offset).c_str());
            return false;
        }

        // 5. read the llm
        if (!read_llm())
            return false;

        // close the file stream
        return fclose();
    }

    bool GGUFReader::fclose(){
        // refer: https://en.cppreference.com/cpp/io/c/fclose
      if (fptr != nullptr && std::fclose(fptr) == EOF){
          perror("gguf:: Error while closing file");
          return false;
      }

      fptr= nullptr;
      return true;
    }

    KV* GGUFReader::get_kv(string const& k){
        auto it = index_key.find(k);
        if (it == index_key.end()){
            cerr << format("gguf:: Key not found: {}\n", k);
            return nullptr;
        }
        return &kv[it->second];
    }

    void GGUFReader::print_metadata(){

        string magic(reinterpret_cast<char*>(&(header->magic)), 4);
        cout << "\nmagic : " << magic;
        cout << "\nversion : " << header->version;
        cout << "\nn_tensors : " << header->n_tensors;
        cout << "\nn_kv : " << header->n_kv;
        cout << "\nSize of LLM: " << (header->n_bytes>>20) << "MB\n";

        for(int64_t i= 0; i < kv.size(); ++i){
            struct KV x= kv[i];
            cout << x.get_key() << " : ";

            if (x.is_array())
                cout << "Array of length: " << x.get_ne() << "; arr[0]= ";
            switch (x.get_type()){
                case GGUFRegistry::UINT8:
                    cout << x.get_val<uint8_t>() << "; dtype= UINT8\n";
                    break;
                case GGUFRegistry::INT8:
                    cout << x.get_val<int8_t>() << "; dtype= INT8\n";
                    break;
                case GGUFRegistry::UINT16:
                    cout << x.get_val<uint16_t>() << "; dtype= UINT16\n";
                    break;
                case GGUFRegistry::INT16:
                    cout << x.get_val<int16_t>() << "; dtype= INT16\n";
                    break;
                case GGUFRegistry::UINT32:
                    cout << x.get_val<uint32_t>() << "; dtype= UINT32\n";
                    break;
                case GGUFRegistry::INT32:
                    cout << x.get_val<int32_t>() << "; dtype= INT32\n";
                    break;
                case GGUFRegistry::FLOAT32:
                    cout << x.get_val<float>() << "; dtype= FLOAT32\n";
                    break;
                case GGUFRegistry::BOOL:
                    cout << x.get_val<bool>() << "; dtype= BOOL\n";
                    break;
                case GGUFRegistry::STRING:
                {
                    string y;
                    y= x.get_val<string>();
                    if (y.size() > 50)
                        cout << "String of length: " << y.size() << "\n";
                    else
                        cout << y << "; dtype= STRING\n";
                    break;
                }
                case GGUFRegistry::UINT64:
                    cout << x.get_val<uint64_t>() << "; dtype= UINT64\n";
                    break;
                case GGUFRegistry::INT64:
                    cout << x.get_val<int64_t>() << "; dtype= INT64\n";
                    break;
                case GGUFRegistry::FLOAT64:
                    cout << x.get_val<double>() << "; dtype= FLOAT64\n";
                    break;
                case GGUFRegistry::ARRAY:
                default:
                    cerr << "gguf:: unsupported type\n";
            }
        }
    }

    void GGUFReader::print_tensors(bool compress){

        bool flag= true;
        for(int64_t i= 0, n= header->n_tensors, j= 5; i < n; ++i){
            if (compress && (j < i  && i < n-j)){
                if (flag){
                    flag= false;
                    cout << "\n.\n.\n.\n\n";
                }
                continue;
            }
            struct Tensor t= tensors[i];
            cout << "\nname: " << t.name << "\n";
            cout << "GGMLtype: " << static_cast<int>(t.dtype) << "\n";
            cout << "n_dims: " << t.n_dims << "\n";
            cout << "shape: (" << t.shape[0] << ", " << t.shape[1] << ", " << t.shape[2] << ", " << t.shape[3] << ")\n";
            cout << "offset: " << t.offset << "\n";
        }
    }

    common::aligned_ptr GGUFReader::move_llm(){
        return move(llm);
    }
    vector<gguf::Tensor> GGUFReader::move_tensors(){
        return move(tensors);
    }
}
