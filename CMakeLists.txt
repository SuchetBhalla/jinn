# to process this file, the user requires CMake's version 3.22+
cmake_minimum_required(VERSION 3.22)

# project's name, version, language: jinn, 0.1, C++
project(jinn VERSION 0.1 LANGUAGES CXX)

# compile the programs as C++23
set(CMAKE_CXX_STANDARD 23)
# fail if the compiler lacks C++23
set(CMAKE_CXX_STANDARD_REQUIRED ON)
#? no GNU extensions: passes -std=c++23, not -std=gnu++23
set(CMAKE_CXX_EXTENSIONS OFF)

# declare the MACRO. ON by default. change it with -DDEBUG=OFF
option(DEBUG "Enable print statements for debugging" ON)
# if ON, CMake defines the macro DEBUG, which enables #ifdef DEBUG in the programs
if(DEBUG)
    add_compile_definitions(DEBUG)
endif()

# build these programs into a library named "engine"
add_library(engine
    src/common.cpp
    src/gguf_reader.cpp
    src/tensor.cpp
    src/architecture.cpp
    src/kvcache.cpp
    src/kernels.cpp
    src/dispatcher.cpp
    src/node.cpp
    src/threadpool.cpp
    src/cgraph.cpp
    src/models/qwen2.cpp
    src/tokenizer.cpp
    src/dsa.cpp
    src/sampler.cpp
    src/engine.cpp
)

# for the engine library, enables every available instruction-set of the CPu e.g., AVX2, AVX-512
target_compile_options(engine PUBLIC -march=native)

# where the compiler looks for headers
target_include_directories(engine
    PUBLIC  # include/: visible to engine & its users
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE # src/: visible only to engine
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# link engine with the available pcre2-8 library (-lpcre2-8)
target_link_libraries(engine PRIVATE pcre2-8)

# build main.cpp & link it with engine
add_executable(summon src/main.cpp)
target_link_libraries(summon PRIVATE engine)

#add_executable(kernels test/kernels.cpp)
#target_link_libraries(kernels PRIVATE engine)

#add_executable(tokenizer test/tokenizer.cpp)
#target_link_libraries(tokenizer PRIVATE engine)
