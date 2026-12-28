## System

Brief: Intel i5-1135G7 - WSL - 4 threads

Detail:

- Intel's Tiger Lake processor 
    - i5-1135G7 @ 2.40GHz, 4 Physical Cores
    - note: it lacks hardware for f16 arithmetic, so the computations are performed in f32
- WSL
    - [llama.cpp](https://github.com/ggml-org/llama.cpp): build `13731`, commit `3c13a6e30`, GNU 11.4.0, `-O3`, `GGML_NATIVE=ON`
        - command used:
        ```bash
        ./build/bin/llama-completion -m "../llms/Qwen2.5-0.5B-Instruct-f16.gguf" --temp 0.7 --top-k 16 --top-p 0.7 --min-p 0.1 --repeat-penalty 1.15 --presence-penalty 0.5 --repeat-last-n 32768 -t 4 --seed 7
        ```
        - comment: both engines scan the entire *context* (with $\leq 2^{15}$ tokens) to penalize repetition
    - *jinn*: v0.1.0, GCC 15.2.0, `-O3`, `-march=native`
        - executed with: 4 threads
        - comment: *jinn* (automatically) pins its (4) threads to (4) different physical cores; *llama.cpp* was run with its default affinity.

Model: [Qwen2.5 0.5B f16](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/blob/c6f6d6134e86f8c53897f3d892b3a3da0143e8bc/Qwen2.5-0.5B-Instruct-f16.gguf)

Sampler's settings

| Parameter | Value |
| --- | --- |
| temperature | 0.7 |
| top-k | 16 |
| min-p | 0.1 |
| top-p | 0.7 |
| presence-penalty | 0.5 |
| repetition-penalty | 1.15 |

Identical prompts. [refer](#data)

## Summary (tokens/second)

Sample's size = 5

| Phase | jinn | llama.cpp | jinn / llama.cpp |
| --- | --- | --- | --- |
| decode | 21.8 $\pm$ 0.1 | 34.3 $\pm$ 0.5 | 0.64 |
| prefill | 114.7 $\pm$ 1.9 | 218.3 $\pm$ 31.9 | 0.53 |

## [Data](../data/comparison.md)
### Decode (tokens/second)

| Min. tokens generated | jinn | llama.cpp |
| --- | --- | --- |
| 322 | 21.9 | 33.9 |
| 461 | 21.9 | 34.6 |
| 505 | 21.7 | 34.5 |
| 609 | 21.8 | 33.7 |
| 286 | 21.8 | 34.8 |


### Prefill (tokens/second)

| Tokens processed | jinn | llama.cpp |
| --- | --- | --- |
| 1203 | 112.1 | 252.7 |
| 1776 | 114.5 | 182.8 |
| 974 | 113.8 | 189.4 |
| 948 | 116.4 | 220.4 |
| 1168 | 116.6 | 246.2 |

observation: for *llama.cpp*, the prefill rate $\in [182.8, 252.7]$ tokens/sec across (5) prompts.

comment: slower prompts were rerun thrice after the cores cooled; throughput remained similar. Cause not investigated.