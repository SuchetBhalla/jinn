namespace gguf{

    template<typename T>
        constexpr GGUFRegistry::GGUF_TYPE KV::get_type(){
            // desc: map: cpp data-type -> gguf-type

            // removes qualifiers (e.g., const, voltaile) & references (&, &&) from T
            using dt= decay_t<T>;

            if constexpr (is_same_v<dt, uint8_t>) return GGUFRegistry::UINT8;
            else if constexpr (is_same_v<dt, int8_t>) return GGUFRegistry::INT8;
            else if constexpr (is_same_v<dt, uint16_t>) return GGUFRegistry::UINT16;
            else if constexpr (is_same_v<dt, int16_t>) return GGUFRegistry::INT16;
            else if constexpr (is_same_v<dt, uint32_t>) return GGUFRegistry::UINT32;
            else if constexpr (is_same_v<dt, int32_t>) return GGUFRegistry::INT32;
            else if constexpr (is_same_v<dt, uint64_t>) return GGUFRegistry::UINT64;
            else if constexpr (is_same_v<dt, int64_t>) return GGUFRegistry::INT64;
            else if constexpr (is_same_v<dt, float>) return GGUFRegistry::FLOAT32;
            else if constexpr (is_same_v<dt, double>) return GGUFRegistry::FLOAT64;
            else if constexpr (is_same_v<dt, bool>) return GGUFRegistry::BOOL;
            else if constexpr (is_same_v<dt, string>) return GGUFRegistry::STRING;
            else static_assert(always_false_v<dt>, "Unsupported GGUF_TYPE");
        }

    // [overloaded-]constructors for 'class KV'
    template<typename T>
    requires is_trivially_copyable_v<T> // SFINAE; T \not in string
    KV::KV(string k, const T val) : k(move(k)), is_array_(false), dtype(get_type<T>()){
        bytes.resize(sizeof(T));
        memcpy(bytes.data(), &val, sizeof(T));
    }

    template<typename T>
    requires is_trivially_copyable_v<T> // SFINAE; T \not in string
    KV::KV(string k, const vector<T>& val) : k(move(k)), is_array_(true), dtype(get_type<T>()){
        if constexpr (is_same_v<T, bool>){ // vector<bool> is a "bitset"
            bytes.resize(val.size());
            for(size_t i= 0; i < val.size(); ++i)
                bytes[i]= static_cast<byte>(val[i]); // val[i] invokes std::vector<bool>::reference::operator=(bool)
        }
        else{
            const size_t s= sizeof(T)*val.size();
            bytes.resize(s);
            memcpy(bytes.data(), val.data(), s);
        }
    }

    template<typename T>
    const T& KV::get_val(const size_t i) const{
        if constexpr (is_same_v<T, string>)
            return strings[i];
        else
            return reinterpret_cast<const T*>(bytes.data())[i];
    }

    // overloaded method 'read()': used to read 1 element from the .gguf file
    template<typename T>
    bool GGUFReader::read(T& dst){
        return 1 == std::fread(&dst, sizeof(T), 1, fptr);
    }

    template<typename T>
    bool GGUFReader::read(vector<T>& dst, const size_t n){
        dst.resize(n);
        for(size_t i= 0; i < n; ++i){
            if constexpr(is_same_v<T, bool>){
                /*
                1. refer: refer: https://en.cppreference.com/cpp/types/is_same

                2.
                Q. Why create a separate compile-time] branch for T == bool?
                Ans. Without it, this program cannot compile.
                i.  dst[i] does not return a bool&, because vector<bool> is a "bitset", i.e.,
                an array of bits, i.e., \exists 8 boolean values in 1 byte.

                ii. dst[i] returns a temporary proxy-object std::vector<bool>::reference.
                C++ denies binding a non-const reference (bool &) to: temporary objects, aka rvalue.
                The compiler throws an error.
                */
                bool tmp;
                READ_OR_RETURN(tmp);
                dst[i]= tmp; // invokes std::vector<bool>::reference::operator=(bool)
            }
            else {
                READ_OR_RETURN(dst[i]);
            }
        }
        return true;
    }

    template<typename T>
    bool GGUFReader::util_read_kv(const string& k, const bool is_array, const size_t n){
        // desc: read a key-value pair from a .gguf file & store into the vector kv
        if (is_array){
            vector<T> val;
            if (!read(val, n))
                return false;
            kv.emplace_back(k, val);
        }
        else{
            T val;
            READ_OR_RETURN(val);
            kv.emplace_back(k, val);
        }
        return true;
    }
}
