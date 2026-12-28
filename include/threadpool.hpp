#pragma once
#include "kernels.hpp"
#include "tensor.hpp"
#include "node.hpp"
#include <barrier>
#include <atomic>
#include <format>
//#include <shed.h>
#include <thread>
#include <vector>

using namespace std;

namespace threadpool{

    class ThreadPool; // forward declaration

    // class declarations
    class Worker{
        const uint32_t id;          // thread id \in [1, n_threads)
        const uint32_t n_threads;   // total # of threads 
        ThreadPool * const pool;    // pointer to the coordinator [i.e., the main-process]

        public:

        void operator()();

        Worker(uint32_t id, uint32_t n_threads, ThreadPool* pool);
    };

    struct ThreadPool{
        bool terminate;             // used to terminate the threads
        const uint32_t n_threads;   // n_threads = 1 main-process + (n_threads - 1) threads
        vector<thread> threads;     // the collection of threads
        mutable cgraph::Node* node; // the threads compute this node
        barrier<> sync_barrier;     // to synchronize the threads; rests inactive-threads [to sleep], rather than occupy a CPU
        //atomic<uint64_t> counter{0};// to enable dynamic-allocation of workload

        ThreadPool(const uint32_t n_threads);
        ~ThreadPool();

        //void set(cgraph::Node* t);
        //void reset();
    };

    // function declarations
    void set_affinity_thread(uint32_t thread_id);
}
