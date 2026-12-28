namespace dsa {

    class FrozenSet{
        /*
        utility:
        - if the data is read-only, i.e., never modified, it should be stored in contiguous-memory to optimize-reads.
        - membership is checked via binary-search
        */

        public:
        static constexpr uint32_t MAX_SIZE= common::pad(64, 16);
        
        private:
        // members
        alignas(common::MEMORY_ALIGNMENT) uint32_t _data[MAX_SIZE];
        uint32_t _size;

        public:
        // methods
        FrozenSet(vector<uint32_t> const& vec) {
            DEBUG_ERROR_CHECK(_size <= MAX_SIZE, format("common:: your requirement (n == {}) exceeds Set::MAX_SIZE == {}. you may increase Set::MAX_SIZE.", _size, MAX_SIZE));
            
            // desc: create a set from the provided vector
            
            // copy data
            uint32_t i= 0;
            for(uint32_t n= vec.size(); i < n; ++i)
                _data[i]= vec[i];

            // sort the data
            sort(_data, _data + i);

            // retain unique values
            uint32_t* end= unique(_data, _data + i);

            // set size
            _size= static_cast<uint32_t>(end - _data);            

            // set the remaining buffer to UINT32_MAX
            memset(end, -1, (MAX_SIZE - _size) * sizeof(uint32_t));
        }

        bool contains(uint32_t x) const noexcept {
            // desc: uses binary search to check if x \in data; assumption that the data is sorted in ascending order
            
            uint32_t low= 0, high= _size;
            
            while(low < high){
                uint32_t mid= low + (high - low) / 2;
                
                if (x == _data[mid])
                    return true;

                if (x > _data[mid])
                    low = mid + 1;
                else
                    high= mid;
            }

            return false;
        }

        uint32_t const& operator[](uint32_t i) const noexcept {
            return _data[i];
        }

        uint32_t size() const noexcept {
            return _size;
        }

        uint32_t const* data() const noexcept {
            return _data;
        }

        uint32_t const* begin() const noexcept {
            return data();
        }

        uint32_t const* end() const noexcept {
            return data() + _size;
        }
    };

    class FlatSet{
        /*
        utility:
        - stores unique-data in contiguous memory
        - used to impose repetition-penalty on logits
            - guarantee: the first (_size / THRESHOLD * THRESHOLD) elements exist sorted, in ascending order
                - to reduce random-accesses on logits, which is a large array 
        - Time complexity:
            - reads  in O(1)
            - writes in
                - amortized-cost: O(N.logN / THRESHOLD)
                - total cost: O(N) [insertions] + \sum_i=1^m O(i.T) * log(i.T) [sort an arry of size i*T, total m times]
                    - where T = THRESHOLD
                    - m = N / T

                    - log(i.T) <= log(N) \implies
                    total cost <= O(N) + T * O(logN) * \sum_i=1^m O(i)
                    RHS = O(N) + T * O(logN) * O(m^2)
                        = O(N) + T * O(logN) * O(N^2 / T^2)
                        = O(N) + O(N^2 * logN / T)
                - amortized cost = total cost / N
        - space-complexity is O(V + N), where
            - V = size of the LLM's vocabulary 
            - N = size of the LLM's context-window 
        */

        public:
        // namespace
        static constexpr uint32_t THRESHOLD{256}; // threshold for sorting the data

        private:
        // members
        const uint32_t n_vocab, n_context, _capacity;
        vector<bool> bitmask;
        common::aligned_ptr _data;
        uint32_t _size{0};

        uint32_t* ptr() noexcept {
            return static_cast<uint32_t*>(_data.get());
        }

        uint32_t const* ptr() const noexcept {
            return static_cast<uint32_t*>(_data.get());
        }

        public:
        // methods
        FlatSet(uint32_t n_vocab, uint32_t n_context) :
            n_vocab(n_vocab),
            n_context(n_context),
            _capacity( min(n_vocab, n_context) ),
            _data(common::malloc( _capacity * sizeof(uint32_t) ))
        {
            bitmask.assign(n_vocab, false); // sets it to {false}
        }

        uint32_t size() const noexcept {
            return _size;
        }

        void sort() noexcept {
            std::sort(ptr(), ptr() + _size);
        }

        void sort(uint32_t n) noexcept {
            if (n > _size)
                n= _size;

            std::sort(ptr(), ptr() + n);
        }

        void insert(uint32_t x) noexcept {
            
            // decline; cannot exceed data's capacity
            if (_size >= _capacity || x >= n_vocab)
                return;

            if (bitmask[x] == false){
                
                // update & insert
                bitmask[x]    = true;
                ptr()[_size++]= x;

                // sort the data conditionally
                if (_size % THRESHOLD == 0)
                    sort();
            }
        }

        void insert(vector<uint32_t> const& vec) noexcept {
            for(uint32_t x : vec)
                insert(x);
        }

        bool contains(uint32_t x) const noexcept {
            return x < n_vocab ? bitmask[x] : false;
        }

        //uint32_t find(uint32_t x) const noexcept;
        //void erase(uint32_t x) noexcept;
        
        void clear() noexcept{
            _size= 0;
            bitmask.assign(n_vocab, false);
        }

        uint32_t const& operator[](uint32_t i) const noexcept {
            return ptr()[i];
        }

        uint32_t const* data() const noexcept {
            return ptr();
        }

        uint32_t const* begin() const noexcept {
            return ptr();
        }

        uint32_t const* end() const noexcept {
            return ptr() + _size;
        }
    };

    class MinHeap{
        /*
        utility: used to identify the top-k logits whilst sampling.
        - the underlyind data \in array, rather than a vector to aid the process.
        - useful when k is small
        */
        public:
        // namespace
        static constexpr uint32_t MAX_CAPACITY{512};

        struct Pair{
            float logit{0};
            uint32_t token_id{0};

            constexpr Pair() = default;
            constexpr Pair(float l, uint32_t t) : logit(l), token_id(t) {}
        };
        
        private:
        // members
        array<Pair, MAX_CAPACITY> _data;
        const uint32_t _capacity;
        uint32_t _size{0};

        // methods

        // methods defined in the header file are implicitly "inline"
        uint32_t parent(uint32_t i) const noexcept {
            return (i - 1) / 2;
        }

        uint32_t left_child(uint32_t i) const noexcept {
            return 2*i + 1;
        }

        uint32_t right_child(uint32_t i) const noexcept {
            return 2*i + 2;
        }

        void sift_up(uint32_t i) noexcept;
        void sift_down(uint32_t i) noexcept;

        public:
        MinHeap(uint32_t capacity);

        uint32_t size() const noexcept{
            return _size;
        }

        uint32_t capacity() const noexcept{
            return _capacity;
        }

        Pair* data() noexcept{
            return &_data[0];
        }

        Pair const* data() const noexcept{
            return &_data[0];
        }

        Pair* begin() noexcept {
            return data();
        }

        Pair const* begin() const noexcept {
            return data();
        }

        Pair* end() noexcept {
            return data() + _size;
        }

        Pair const* end() const noexcept {
            return data() + _size;
        }

        Pair const& top() const noexcept {
            // desc: to view the root
            return _data[0];
        }

        void clear() noexcept{
            // desc: clear the heap
            _size= 0;
        }

        span<const Pair> view() const noexcept{
            // desc; to access the data
            return {&_data[0], _size};
        }

        void push(float logit, uint32_t token_id) noexcept;
        void pop() noexcept;
    };
}