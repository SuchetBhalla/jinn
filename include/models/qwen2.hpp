#pragma once
#include "architecture.hpp"
#include "cgraph.hpp"

namespace qwen2{

    arch::LLM_MODEL identify_model(arch::Architecture&);

    void build_architecture(arch::Architecture&);

    void build_network(arch::Architecture const&, cgraph::CGraph&);

    void reserve_capacity(arch::Architecture const& arch, cgraph::CGraph& cgraph);
}