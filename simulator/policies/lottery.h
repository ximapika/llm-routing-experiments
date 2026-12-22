#pragma once

// Weighted choice using the uniform draw supplied for this routing or engine decision.

namespace prefill {

inline int lottery(const int *order, const double *shares, int count, double u) {
    double total = 0;
    for (int i = 0; i < count; ++i) total += shares[i];
    double t = u * total;
    for (int i = 0; i < count; ++i)
        if ((t -= shares[i]) < 0) return order[i];
    return order[count - 1];
}

} // namespace prefill
