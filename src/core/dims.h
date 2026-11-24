#pragma once

#include <string>
#include <type_traits>

#include "core/common.h"

template <int D>
using Dim = std::integral_constant<int, D>;

namespace detail {
template <int D, class F>
void dispatch_dim(int d, F& f) {
    if constexpr (D > MAX_DIM)
        throw KMeansError("unsupported number of dimensions: " + std::to_string(d));
    else if (d == D)
        f(Dim<D>{});
    else
        dispatch_dim<D + 1>(d, f); // recursion to avoid creating an ugly switch with 20 cases
}
}  // namespace detail

template <class F>
void dispatch_dim(int d, F&& f) {
    detail::dispatch_dim<1>(d, f);
}
