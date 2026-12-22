#pragma once

// Choose the initial queue for a request within a selected service.
#include "../../prefill/types.h"
#include "../lottery.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace prefill {

using PDDraw = int (*)(double, int, int, int *);
inline PDDraw pd_draw = nullptr;

struct EngineSelector {
    static constexpr int split = 24576;
    static constexpr double engine_hit_weight = 20.;
    std::vector<int> ids;
    std::vector<double> score, centers, affinity, weights;

    static bool needs_cache(int policy) { return policy == Cache || policy == Multi; }

    static bool bucketed(int policy) {
        return policy == Cache || policy == Length || policy == Isolated || policy == Sticky ||
               policy == Multi || policy == PD;
    }

    static int owner(int bucket, int n) {
        int width = 1000 / n, extra = 1000 % n, cap = (width + 1) * extra;
        return bucket < cap ? bucket / (width + 1) : extra + (bucket - cap) / width;
    }

    int pd(const Engine *e, const Settings &cfg, double draw) {
        int n = cfg.engines, low = INT_MAX;
        auto penalty = [&](int i) {
            return e[i].running() + int(e[i].prefills.size()) + e[i].prefill_tokens;
        };
        for (int i = 0; i < n; i++) {
            if (int(e[i].prefills.size()) < cfg.max_prefills && e[i].prefill_tokens < cfg.prefill_tokens)
                ids.push_back(i);
            low = std::min(low, penalty(i));
        }
        if (ids.empty())
            for (int i = 0; i < n; ++i)
                if (penalty(i) == low) ids.push_back(i);
        int size = int(ids.size()), k = std::min(size, std::clamp(int(std::ceil(size * .1)), 3, 16));
        int positions[16];
        if (size > k && (!pd_draw || !pd_draw(draw, size, k, positions)))
            throw std::runtime_error("failed to sample PD positions");
        auto rank = [&](int i) {
            return std::make_tuple(e[i].prefills.size(), e[i].running(), e[i].prefill_tokens, i);
        };
        int best = -1;
        for (int j = 0; j < k; ++j) {
            int i = ids[k < size ? positions[j] : j];
            if (best < 0 || rank(i) < rank(best)) best = i;
        }
        return best;
    }

    void cache_scores(const Engine *e, const Settings &cfg) {
        int n = cfg.engines;
        for (int i = 0; i < n; ++i) ids.push_back(i);
        auto filter = [&](auto value, int limit) {
            int least = INT_MAX;
            for (auto i : ids) least = std::min(least, value(i));
            ids.erase(std::remove_if(ids.begin(), ids.end(),
                                     [&](int i) { return value(i) >= limit && value(i) != least; }),
                      ids.end());
        };
        filter([&](int i) { return int(e[i].prefills.size()); }, cfg.max_prefills);
        filter([&](int i) { return e[i].prefill_tokens; }, cfg.prefill_tokens);
        for (int i : ids) score[i] = engine_hit_weight * e[i].hit - e[i].running();
    }

    void length_scores(const Engine *e, const Queue *q, int tokens, int n) {
        if (int(centers.size()) != n) {
            centers.clear();
            for (int i = 0; i < n; ++i) centers.push_back(split * std::pow(4., double(i) / n));
            affinity.resize(n);
        }
        double lo = infinity, hi = -infinity;
        int wlo = INT_MAX, whi = 0, tlo = INT_MAX, thi = 0;
        for (int i = 0; i < n; ++i) {
            double a = .5 - std::abs(tokens - centers[i]) / (2 * split);
            affinity[i] = a;
            lo = std::min(lo, a);
            hi = std::max(hi, a);
            int w = e[i].running() + int(q[i].size()), t = e[i].tokens / 10000;
            wlo = std::min(wlo, w);
            whi = std::max(whi, w);
            tlo = std::min(tlo, t);
            thi = std::max(thi, t);
            if (q[i].size() < 2) ids.push_back(i);
        }
        if (ids.empty())
            for (int i = 0; i < n; ++i) ids.push_back(i);
        for (int i : ids) {
            double a = (affinity[i] - lo) / std::max(hi - lo, 1e-9);
            double w = (e[i].running() + int(q[i].size()) - wlo) / std::max(double(whi - wlo), 1e-9);
            double t = (e[i].tokens / 10000 - tlo) / std::max(double(thi - tlo), 1e-9);
            score[i] = a - w - t;
        }
    }

    int bucket(const Input &r, const Settings &cfg, const Engine *e, const Queue *q, Usage &usage) {
        const int p = cfg.policy, n = cfg.engines;
        if (p == Sticky || p == Isolated) {
            ++usage.random_bucket;
            const int ab = int(r.bucket_draw * 1000);
            if (p == Sticky || n == 1) return owner(ab, n);
            int large = std::min(n - 1, std::max(1, int(n * .1)));
            return r.input > split ? owner(ab, large) : large + owner(ab, n - large);
        }
        ids.clear();
        if (p == PD) return pd(e, cfg, r.bucket_draw);
        score.resize(n);
        if (p == Length)
            length_scores(e, q, r.input, n);
        else if (p == Cache || p == Multi)
            cache_scores(e, cfg);
        else
            throw std::runtime_error("unrecognized bucket policy");
        int k = std::min(int(ids.size()), std::max(5, int(std::sqrt(n))));
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
            return score[a] == score[b] ? a < b : score[a] > score[b];
        });
        double peak = score[ids[0]];
        weights.resize(k);
        std::sort(ids.begin(), ids.begin() + k);
        for (int j = 0; j < k; ++j)
            weights[j] = std::pow(p == Length ? std::exp(1.) : 2., score[ids[j]] - peak);
        return lottery(ids.data(), weights.data(), k, r.bucket_draw);
    }
};

} // namespace prefill
