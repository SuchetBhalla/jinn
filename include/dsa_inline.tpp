#include <type_traits>

namespace dsa {

    template<typename T, uint32_t MEMORY_ALIGNMENT= common::MEMORY_ALIGNMENT>
    class StaticVector{
        /*
        desc:
            1. Static capacity: set at runtime
            2. Lazy: 
                - expanding the underlying-array does not initialize the elements to a value (for e.g., to 0)
                - .clear() resets the vector's size to 0, without modifying the data
                - the data can be set to 0, using .reset()
            3. SIMD:
                a. MA | the base-address of data
                b. data is padded with extra-bytes, to occupy a cache-line (== 64 bytes)
            4. Quite: Does not throw an error, when the user tries to:
                - access data out-of-bounds; the OS may
                - push-back new data, when the capacity [of the array] is full; that is a NOOP
                - increase size beyond the vector's capacity
        */
        
        /*
        1. Can objects of type 'T' be safely copied with the function "memcpy", i.e., as bits, aka trivially
        2. Does T require execution of its destructor to relinquish the acquired memory?
        - for e.g.
            - true: int, double, string_view, etc.
            - false: string, vector<int>, etc. because the object stores a pointer, to data on the heap.
                - that memory must be relinquished 
        - my implementaion of .clear() & .resize() only support trivially destructible types

        refer:
            1. https://en.cppreference.com/cpp/types/is_trivially_copyable
            2. https://en.cppreference.com/cpp/types/is_destructible
        */
        static_assert(is_trivially_copyable_v<T> && is_trivially_destructible_v<T>);

        const uint32_t _capacity;
        uint32_t _size{0};
        common::aligned_ptr _data;

        T* ptr() const noexcept {
            // map: void* -> T*
            return static_cast<T*>(_data.get());
        }

        public:
        StaticVector(uint32_t capacity) : _capacity(capacity), _data( common::malloc( common::pad_bytes(capacity * sizeof(T)), MEMORY_ALIGNMENT ) ){}
        
        // map: vector[i] -> vector._data[i]
        T& operator[](uint32_t i) noexcept{
            return ptr()[i];
        }

        T const& operator[](uint32_t i) const noexcept{
            return ptr()[i];
        }

        // to match the UI of vector
        void push_back(T const& val) noexcept {
            // desc: pushes values into the vector, if \exists capacity
            if (_size < _capacity)
                ptr()[_size++]= val;
        }

        void pop_back() noexcept {
            // desc: pops a value from the vector's end
            if (_size >= 0)
                _size--;
        }

        void reset() noexcept{
            memset(ptr(), 0, _size * sizeof(T));
        }

        void clear() noexcept {
            // desc: clear the vector
            _size= 0;
        }

        uint32_t size() const noexcept {
            return _size;
        }

        uint32_t capacity() const noexcept {
            return _capacity;
        }

        void resize() noexcept {
            _size= _capacity;
        }

        void resize(uint32_t n) noexcept {
            // desc: resets _size. neither truncation nor expansion alters the underlying data
            if (n <= _capacity)
                _size= n;
        }

        T* data() noexcept{
            return ptr();
        }

        T const* data() const noexcept {
            return ptr();
        }

        T* begin() noexcept{
            return ptr();
        }

        T const* begin() const noexcept{
            return ptr();
        }

        T* end() noexcept{
            return ptr() + _size;
        }

        T const* end() const noexcept{
            return ptr() + _size;
        }
    };
}