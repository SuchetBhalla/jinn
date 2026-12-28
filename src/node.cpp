#include "node.hpp"

namespace cgraph{

    Node::Node(const tensor::ACTIVATION act, const tensor::OP op, vector<tensor::Tensor const*> const& src,
        const tensor::RESIDENCY residency, const tensor::DTYPE type, vector<uint32_t> const& shape, string const& name) : 
        tensor(tensor::Tensor(op, src, residency, type, shape, name)),
        kernel(dispatcher::find(op, src, shape, act, residency))
    {
        /*
        DEBUG_LOG(tensor.name);
        cout << endl;
        */
    }
}