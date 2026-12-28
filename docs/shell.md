# CMake
```bash
# debug build: compile with -O0; debug logs print with ON
cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug -DDEBUG=ON
cmake --build build-debug -j

# release build: compile with -O3, asserts are removed; to print debug logs, use ON 
cmake -B build -DCMAKE_BUILD_TYPE=Release -DDEBUG=OFF
cmake --build build -j

# execute the program
./build-debug/summon <fpath-to-model.gguf>  # debug
./build/summon <fpath-to-model.gguf>        # release
```

# git squash

Condense commits into 2; preserve the 1st & squash commits 2 till latest into commit #2

```bash
# scroll to the bottom of this repository's history, to find the [7-character] hash of the 1st commit
git log --oneline
git reset --soft <first-commit-hash>
git status
git commit -m "squashed commits"
git push -f
```

# copy project from WSL to Windows
```bash
cd .. &&  tar --exclude='jinn/build' --exclude='.git' -czvf jinn.tar.gz jinn && mv jinn.tar.gz "/mnt/c/Users/Suchet Bhalla/Desktop/python/"
```

# PCRE2
## install

```bash
sudo apt update
sudo apt install libpcre2-dev
```

## compile
```bash
g++ -std=c++23 -O3 main.cpp -lpcre2-8 -o tiktoken_split
```

## test
```bash
echo -n "Hello, world! 123 's" | ./tiktoken_split
```

# display info. on CPU's architecture
```bash
lscpu
```

## info. on cache
```bash
lscpu | grep -i cache
```

## info. on the physical & logical cores
```bash
lscpu -e=cpu,core,socket,online
```

# display all AVX512 features supported by your CPU
```bash
lscpu | grep -oE 'avx512[a-z0-9_]*' | sort -u
```

# use *llama.cpp*
```bash
./build/bin/llama-cli -m "model.gguf" --temp 0.7 --top-k 16 --top-p 0.7 --min-p 0.1 --repeat-penalty 1.15 --presence-penalty 0.5 -t 4

./build/bin/llama-completion -m "model.gguf" --temp 0.7 --top-k 16 --top-p 0.7 --min-p 0.1 --repeat-penalty 1.15 --presence-penalty 0.5 --repeat-last-n 32768 -t 4 --seed 7
```
## how to build

[refer](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)

## get details on build
```bash
grep -E "^(CMAKE_BUILD_TYPE|CMAKE_C(XX)?_FLAGS(_RELEASE)?|GGML_NATIVE):" build/CMakeCache.txt
```