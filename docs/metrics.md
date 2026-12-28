## System

Brief: Intel i5-1135G7 - WSL - 4 threads

Detail:

- Intel's Tiger Lake processor 
    - i5-1135G7 @ 2.40GHz, 4 Physical Cores
    - note: it lacks hardware for f16 arithmetic, so the computations are performed in f32
- WSL
- *jinn*: v0.1.0
    - compiled with: `-O3`, `-march=native`, GCC: 15.2.0, CMake: 3.22
    - executed with: 4 threads, each pinned to a different physical core
    ```
    # build, with debug logs ON
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DDEBUG=ON
    cmake --build build -j

    # summon the LLM
    ./build/summon <fpath-to-model.gguf>
    ```

Model: [Qwen2.5 0.5B f16](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/blob/c6f6d6134e86f8c53897f3d892b3a3da0143e8bc/Qwen2.5-0.5B-Instruct-f16.gguf)

Sampler's settings:

| Parameter | Value |
| --- | --- |
| temperature | 0.7 |
| top-k | 16 |
| min-p | 0.1 |
| top-p | 0.7 |
| presence-penalty | 0.5 |
| repetition-penalty | 1.15 |

## Results

Sample's size = 9

| Category | Statistic | Decode | Prefill |
| --- | --- | --- | --- |
| Throughput (tokens / second) | mean | 21.58 | 115.51 |
|  | std | 0.23 | 0.96 |
| No. of tokens generated/processed | max | 1284 | 1138 |
|  | min | 711 | 855 |

## Data
1. Decode
    - tokens: [711, 725, 784, 838, 878, 947, 1142, 1208, 1284]
    - seconds: [33, 33, 36, 39, 41, 44, 53, 57, 59]
    - Tested with prompts such as: "An essay on \<topic\>"
2. Prefill
    - tokens: [855, 892, 906, 947, 979, 986, 997, 1075, 1138]
    - milliseconds: [7399, 7611, 7886, 8247, 8483, 8559, 8642, 9411, 9735]
    - Tested with random articles; not retained