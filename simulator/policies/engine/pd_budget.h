#pragma once

#include "../../prefill/types.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

namespace prefill {

// The two admissible input ranges are [0, len1] and [len2, infinity).
// They guide the initial bucket only and never change execution admission.
struct PDBudget {
    int len1 = INT_MAX, len2 = 0;
    double reset_at = infinity;

    // Apply a due report before processing a completion or reading this bucket.
    // The next 100 ms boundary also precedes or equals the next 15 s refresh.
    void advance(double now) {
        if (now >= reset_at) *this = PDBudget{};
    }

    void emptied(double now) {
        advance(now);
        reset_at = (std::floor(now / 100.) + 1) * 100.;
    }

    bool feasible(int input) const { return input <= len1 || input >= len2; }

    int64_t score(int token_ref) const {
        int ref = std::max(token_ref, 1);
        return int64_t(ref) - std::min(len1, ref) + std::min(len2, ref);
    }

    int penalty(int input) const {
        return feasible(input) ? 0 : std::min(input - len1, len2 - input);
    }

    // Java narrows floating-point values by saturation, but integer arithmetic
    // wraps. Use wide intermediates to avoid signed overflow in C++.
    static int ceil_int(double x) {
        return int(std::clamp(std::ceil(x), double(INT_MIN), double(INT_MAX)));
    }

    static int wrap(int64_t x) {
        const uint32_t low = uint32_t(x);
        return int(low <= INT_MAX ? int64_t(low) : int64_t(low) - (int64_t(1) << 32));
    }

    static int bound(int x) { return x < 0 ? INT_MAX : x; }

    // PrefillBudgetEstimator.predictAfterInsert. The input is the full length,
    // independent of cache reuse and the simulator's execution chunk size.
    void insert(const Input &r, const Settings &cfg) {
        const int cs = cfg.pd_chunk_size;
        if (cs <= 0) return;
        len1 = bound(len1);
        len2 = bound(len2);
        const double a = cfg.pd_slo_a, b = cfg.pd_slo_b;
        const int px = std::max(1, ceil_int(double(r.input) / cs));
        if (len2 == 0 || r.input < len2) {
            const int slo = wrap(int64_t(std::max(0, ceil_int((a - 1) * px + b))) * cs);
            const int head = len1 == INT_MAX ? INT_MAX : std::max(0, wrap(len1 - int64_t(px) * cs));
            len1 = bound(std::min(head, slo));
        }
        if (a > 1) {
            const double old = len2 == 0 ? b : b + (a - 1) * ceil_int(double(len2) / cs);
            const double next = old + px;
            const int steps = next <= b ? 0 : ceil_int((next - b) / (a - 1));
            len2 = steps <= 1 ? 0 : bound(wrap(int64_t(steps - 1) * cs + 1));
        }
        // A new prediction does not cancel a pending empty-engine report.
        reset_at = std::min(reset_at, (std::floor(r.arrival / 15000.) + 1) * 15000.);
    }
};

} // namespace prefill
