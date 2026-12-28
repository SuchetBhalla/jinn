#include "dsa.hpp"

namespace dsa {
    
    MinHeap::MinHeap(uint32_t capacity) : _capacity(capacity) {}

    void MinHeap::sift_up(uint32_t i) noexcept {
        // desc: heapify after inserting a new Pair
        while(i > 0 && _data[i].logit < _data[parent(i)].logit){
            swap(_data[i], _data[parent(i)]);
            i= parent(i);
        }
    }

    void MinHeap::sift_down(uint32_t i) noexcept {
        // desc.: heapify after replacing the root
        while(true){
            uint32_t smallest= i;
            const uint32_t
                left = left_child(i),
                right= right_child(i);
            
            if (left  < _size && _data[left].logit  < _data[smallest].logit)
                smallest= left;
            
            if (right < _size && _data[right].logit < _data[smallest].logit)
                smallest= right;

            if (i == smallest)
                break;
            
            swap(_data[i], _data[smallest]);
            i= smallest;
        }
    }

    void MinHeap::push(float logit, uint32_t token_id) noexcept {
        // desc: to insert a new Pair [onto the heap]
        
        // if \exists capacity, include it unconditionally
        if (_size < _capacity){
            _data[_size]= Pair(logit, token_id);
            sift_up(_size++);
            //return;
        }
        // else, conditionally replace
        else if (logit > _data[0].logit){
            _data[0].logit   = logit;
            _data[0].token_id= token_id;
            sift_down(0);
        }
    }

    void MinHeap::pop() noexcept {
        // desc: to remove the root
        if (0 == _size)
            return;

        _data[0]= _data[--_size];
        if (_size > 0)
            sift_down(0);
    }
}