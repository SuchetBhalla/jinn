# JINN

an LLM inference engine for AVX512 & Linux, written from scratch in C++23

no external tensor or BLAS libraries are used

there is 1 external dependency: [PCRE2](https://github.com/PCRE2Project/pcre2) for RegEx

## Status

released `v0.1.0`: a prototype, which runs [Qwen2.5 0.5B f16](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/blob/c6f6d6134e86f8c53897f3d892b3a3da0143e8bc/Qwen2.5-0.5B-Instruct-f16.gguf)
- decode @ $21.58 \pm 0.23$ tokens/second
- prefill @ $115.51 \pm 0.96$ tokens/second
   - for details, see [docs/metrics.md](docs/metrics.md)
- for a comparison with [llama.cpp](https://github.com/ggml-org/llama.cpp), see [docs/comparison.md](docs/comparison.md)
   - jinn / llama.cpp: decode $0.64\times$, prefill $0.53\times$
- tested on: Intel i5-1135G7 - WSL - 4 threads


## Demo

disclaimer: a 0.5B model may hallucinate

https://github.com/user-attachments/assets/a0b23d81-1336-4749-9c81-4b1be2147163

## Build & Run
### Pre-requisites

- CPU: x86_64 with AVX512
- Kernel: Linux
- GCC: 15.2.0, CMake: 3.22
- [PCRE2](https://github.com/PCRE2Project/pcre2): `sudo apt install libpcre2-dev`


```
# build; with debug logs ON to see: engine startup, arenae acquisition, cgraph construction
cmake -B build -DCMAKE_BUILD_TYPE=Release -DDEBUG=ON
cmake --build build -j

# run
./build/summon <fpath-to-model.gguf>
```

## Objectives
1. to understand the mathematics of *large language models*
2. to develop ability in engineering systems, using
   - proactive acquisition of memory aka arenae
   - effective memory I/O
   - accelerated numerical computing with AVX512
   - persistent threadpool; without contention for: physical-cores or cache lines
   - RAII

comment: wrote kernels from first principles. chose to not copy optimized kernels from [llamafile](https://jart.dev/matmul/).

> "An expert is a man who has made all the mistakes in his field of work."

## Architecture

View the [overview](docs/overview.md)

## Roadmap
- `v0.1.0`: a prototype, for an f16 LLM 
- `v0.2.0`: support an int8 LLM, faster kernels, publish metrics on hardware utilization
- `v0.3.0`: enable batching of requests, so 1 LLM can engage multiple conversations simultaneously

## License

[MIT](./LICENSE.txt)
