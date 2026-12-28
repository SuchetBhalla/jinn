#pragma once
#include "dispatcher.hpp"
#include "kernels.hpp"
#include "tensor.hpp"

namespace cgraph{
    struct Node{
        // desc: each node [in the DAG] comprises: a tensor & a kernel, to compute the data of this tensor from its source-tensors
        const tensor::Tensor tensor;
        const kernels::Kernel kernel;

        Node(const tensor::ACTIVATION act, const tensor::OP op, vector<tensor::Tensor const*> const& source,
            const tensor::RESIDENCY residency, const tensor::DTYPE type, vector<uint32_t> const& shape, string const& name);
    };

}