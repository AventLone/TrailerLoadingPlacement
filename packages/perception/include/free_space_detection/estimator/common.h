#pragma once
#include <vector>
#include <algorithm>

namespace estimator
{
template<typename T>
T quantile(std::vector<T> values, const double fraction)
{
    const auto index = static_cast<long>(fraction * static_cast<double>(values.size() - 1));
    std::ranges::nth_element(values, values.begin() + index);
    return values[index];
}
}
