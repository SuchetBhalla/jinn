#include "threadpool.hpp"

using namespace std;

namespace threadpool{

    Worker::Worker(uint32_t id, uint32_t n_threads, ThreadPool* pool) : id(id), n_threads(n_threads), pool(pool){}

    void Worker::operator()(){
        // desc: each thread sleeps, till the main-process allocates work to the thread-pool
        
        /*
        0. init
        a. set thread_local variables (including a pointer to the threadpool's barrier) in the namespace "kernels",
        to enable the kernels to use multithreading
        */
        kernels::setup(id, pool->sync_barrier);
        // b. set the threads' affinities to distinct physical cores, to aid parallel-processing
        set_affinity_thread(id);

        // 1. each thread sleeps, till the main-process allocates work to the thread-pool
        while(true){
            // [all threads must] wait for the main-process to initiate a job
            pool->sync_barrier.arrive_and_wait();
            //DEBUG_LOG(format("Thread #{} awakened!", id));
            
            // terminate the thread-pool?
            if(pool->terminate)
                return;

            // perform the computation
            pool->node->kernel(&pool->node->tensor);

            // wait for the computation to complete
            pool->sync_barrier.arrive_and_wait();
            //DEBUG_LOG(format("Thread #{} rested!", id));
        }
    }

    ThreadPool::ThreadPool(const uint32_t n_threads) : n_threads(n_threads), \
        sync_barrier(n_threads), // set the barrier's size = n_threads= 1 main-process + (n_threads-1) threads
        terminate(false), node(nullptr)
    {
        // desc: fork (n_threads-1) threads to assist the main-process in its computations

        // 0. init; main process' id is 0
        kernels::setup(0, sync_barrier);
        set_affinity_thread(0);
        
        // Worker::id \in [1, n_threads)
        for(uint32_t i= 1; i < n_threads; ++i){
            Worker worker(i, n_threads, this);
            threads.emplace_back(worker);
        }

        DEBUG_LOG(format("Created instance of Threadpool, with {} workers (= 1 main + {} threads)", n_threads, n_threads-1));
    }

    ThreadPool::~ThreadPool(){
        // desc: terminates the threads
        terminate= true;
        // the main-process awakens the threadpool for termination
        sync_barrier.arrive_and_wait();

        for(auto& thread: threads)
            if(thread.joinable())
                thread.join();

        DEBUG_LOG("Deleted the Threadpool");
    }

    /*
    void ThreadPool::set(cgraph::Node* n){
        // initiate a workload
        //counter.store(0, std::memory_order_relaxed);
        node= n;
        sync_barrier.arrive_and_wait();
    }

    void ThreadPool::reset(){
        // signal to the threads that the workload has completed
        sync_barrier.arrive_and_wait();
        node= nullptr;
        //counter.store(0, std::memory_order_relaxed);
    }
    */

    void set_affinity_thread(uint32_t thread_id){

        /*
        desc: sets [the calling] thread's affinity to the 2 logical CPUs: {2 * thread_id, 2 * thread_id + 1}

        goal: set the threads' affinities to distinct physical-cores, to aid parallel-processing

        refer: bash command `lscpu -e=cpu,core`
        */
        
        // create an uninitialized bitmask
        cpu_set_t cpuset;
        // set all bits to 0
        CPU_ZERO(&cpuset);
        // set the bits at these 2 indices
        CPU_SET(2 * thread_id,     &cpuset);
        CPU_SET(2 * thread_id + 1, &cpuset);

        // the thread applies its affinity
        int result= pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

        if (0 != result)
            DEBUG_LOG( format("Failed to set thread ID's {} affinity", thread_id) );
        else
            DEBUG_LOG( format("thread ID {}: has affinity for logical-CPUs: {}, {}", thread_id, 2*thread_id, 2*thread_id+1) );

    }
}

