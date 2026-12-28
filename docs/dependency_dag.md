# DAG of .hpp files
```
| common |
    |___________________________________________________________
    |                                                           |
| gguf_reader |                                                 |
    |                                                           |
    |                                                           |
| tensor |                                                      |
    |                                                           |
    |                                                           |
| architecture |                                             | dsa |
    |_______________________________________                    |
    |                                       |                   |
| kvcache |                                 |                   |
    |                                       |                   |
    |                                       |                   |
| kernels |                                 |                   |
    |___________________                    |                   |
    |                   |                   |___________________|
| dispatcher |          |                   |
    |                   |                   |
    |                   |                   |
| node |                |                   |
    |                   |                   |
    |                   |                   |
| threadpool |    | tokenizer |        | sampler |
    |                   |                   |
    |                   |                   |
| cgraph |              |                   |
    |                   |                   |
    |                   |                   |
| <LLMs> |              |                   |
    |                   |                   |
    |                   |                   |
| platform |            |                   |
    |___________________|___________________|
    |
| engine |
```