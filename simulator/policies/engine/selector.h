#pragma once

// Choose the initial queue for a request within a selected service.
#include "../../prefill/types.h"
#include "../lottery.h"
#include "pd_budget.h"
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
    std::vector<PDBudget> pd_budgets;
    std::vector<int> pd_positions;

    static bool needs_cache(int policy) { return policy == Cache || policy == Multi; }

    static bool bucketed(int policy) {
        return policy == Cache || policy == Length || policy == Isolated || policy == Sticky ||
               policy == Multi || policy == PD;
    }

    static int owner(int bucket, int n) {
        int width = 1000 / n, extra = 1000 % n, cap = (width + 1) * extra;
        return bucket < cap ? bucket / (width + 1) : extra + (bucket - cap) / width;
    }

    int pd(const Engine *e, const Settings &cfg, const Input &r, int service) {
        const int n = cfg.engines;
        PDBudget *budget = nullptr;
        if (cfg.revised && cfg.pd_budget) {
            if (pd_budgets.empty()) pd_budgets.resize(n * std::max(1, cfg.services));
            budget = pd_budgets.data() + service * n;
        }
        int64_t low = INT64_MAX;
        auto penalty = [&](int i) {
            return int64_t(e[i].running()) + int(e[i].prefills.size()) + e[i].prefill_tokens;
        };
        for (int i = 0; i < n; i++) {
            if (budget) budget[i].advance(r.arrival);
            if ((!budget || cfg.max_requests <= 0 || e[i].running() < cfg.max_requests) &&
                ((budget && cfg.max_prefills <= 0) || int(e[i].prefills.size()) < cfg.max_prefills) &&
                ((budget && cfg.prefill_tokens <= 0) || e[i].prefill_tokens < cfg.prefill_tokens))
                ids.push_back(i);
            low = std::min(low, penalty(i));
        }
        if (ids.empty())
            for (int i = 0; i < n; ++i)
                if (penalty(i) == low) ids.push_back(i);

        // All instances are serving. With no feasible interval the Java
        // fallback compares every candidate, without sampling.
        bool fallback = false;
        if (budget) {
            auto feasible = [&](int i) { return budget[i].feasible(r.input); };
            fallback = std::none_of(ids.begin(), ids.end(), feasible);
            if (!fallback)
                ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int i) { return !feasible(i); }),
                          ids.end());
        }
        const int size = int(ids.size());
        const int lower = budget ? std::max(1, cfg.pd_min_sample) : 3;
        const int upper = budget ? std::max(lower, cfg.pd_max_sample) : 16;
        const double ratio = budget ? cfg.pd_sample_ratio : .1;
        const int k = fallback ? size : std::min(size, std::clamp(PDBudget::ceil_int(size * ratio), lower, upper));
        if (size > k) {
            pd_positions.resize(k);
            if (!pd_draw || !pd_draw(r.bucket_draw, size, k, pd_positions.data()))
                throw std::runtime_error("failed to sample PD positions");
        }
        auto rank = [&](int i) {
            return std::make_tuple(fallback ? budget[i].penalty(r.input) : 0,
                                   budget ? budget[i].score(cfg.pd_score_token_ref) : 0,
                                   e[i].prefills.size(), e[i].running(), e[i].prefill_tokens, i);
        };
        int best = -1;
        for (int j = 0; j < k; ++j) {
            int i = ids[k < size ? pd_positions[j] : j];
            if (best < 0 || rank(i) < rank(best)) best = i;
        }
        if (budget) budget[best].insert(r, cfg);
        return best;
    }

    void cache_scores(const Engine *e, const Queue *q, const Settings &cfg) {
        int n = cfg.engines;
        for (int i = 0; i < n; ++i) ids.push_back(i);
        auto filter = [&](auto value, int limit) {
            int least = INT_MAX;
            for (auto i : ids) least = std::min(least, value(i));
            ids.erase(std::remove_if(ids.begin(), ids.end(),
                                     [&](int i) { return value(i) >= limit && value(i) != least; }),
                      ids.end());
        };
        auto queued = [&](int i) { return cfg.revised ? int(q[i].size()) : 0; };
        filter([&](int i) { return int(e[i].prefills.size()) + queued(i); }, cfg.max_prefills);
        filter([&](int i) { return e[i].prefill_tokens; }, cfg.prefill_tokens);
        for (int i : ids)
            score[i] = cfg.revised
                ? cfg.engine_hit_weight * e[i].hit - cfg.load_weight * (e[i].running() + queued(i)) / 40.
                : engine_hit_weight * e[i].hit - e[i].running();
    }

    void length_scores(const Engine *e, const Queue *q, int tokens, const Settings &cfg) {
        const int n = cfg.engines;
        if (int(centers.size()) != n) {
            centers.clear();
            for (int i = 0; i < n; ++i) centers.push_back(split * std::pow(4., double(i) / n));
            affinity.resize(n);
        }
        int start = cfg.revised ? n : 0, end = cfg.revised ? 0 : n - 1;
        for (int i = 0; i < n; ++i) {
            if (!cfg.revised) {
                affinity[i] = .5 - std::abs(tokens - centers[i]) / (2 * split);
                continue;
            }
            const double scale = std::expm1(cfg.length_c * i / n);
            const double lower = cfg.length_z + cfg.length_a * scale;
            const double upper = cfg.length_d + cfg.length_b * scale;
            affinity[i] = .5 - std::abs(tokens - (lower + upper) / 2) / (upper - lower);
            if (affinity[i] > -1e-5) {
                start = std::min(start, i);
                end = i;
            }
            if (i == n - 1 && tokens > upper) start = end = n - 1;
        }
        if (cfg.revised) {
            start = std::max(0, start - int(cfg.extension_e * n / 100));
            end = std::min(n - 1, end + int(cfg.extension_f * n / 100));
        }
        double lo = infinity, hi = -infinity;
        int wlo = INT_MAX, whi = 0, tlo = INT_MAX, thi = 0;
        for (int i = start; i <= end; ++i) {
            lo = std::min(lo, affinity[i]);
            hi = std::max(hi, affinity[i]);
            int w = e[i].running() + int(q[i].size()), t = e[i].tokens / 10000;
            wlo = std::min(wlo, w);
            whi = std::max(whi, w);
            tlo = std::min(tlo, t);
            thi = std::max(thi, t);
            if (q[i].size() < 2) ids.push_back(i);
        }
        if (ids.empty())
            for (int i = start; i <= end; ++i) ids.push_back(i);
        for (int i : ids) {
            double a = (affinity[i] - lo) / std::max(hi - lo, 1e-9);
            double w = (e[i].running() + int(q[i].size()) - wlo) / std::max(double(whi - wlo), 1e-9);
            double t = (e[i].tokens / 10000 - tlo) / std::max(double(thi - tlo), 1e-9);
            score[i] = a - w - t;
        }
    }

    static int isolated_owner(const Input &r, const Settings &cfg, int large) {
        const int ab = int(r.bucket_draw * 1000);
        return r.input > (cfg.revised ? cfg.length_split : split)
            ? owner(ab, large) : large + owner(ab, cfg.engines - large);
    }

    int bucket(const Input &r, const Settings &cfg, const Engine *e, const Queue *q, Usage &usage,
               int long_count, int service = 0) {
        const int p = cfg.policy, n = cfg.engines;
        if (p == Sticky || p == Isolated) {
            ++usage.random_bucket;
            const int ab = int(r.bucket_draw * 1000);
            if (p == Sticky || n == 1) return owner(ab, n);
            return isolated_owner(r, cfg, long_count);
        }
        ids.clear();
        if (p == PD) return pd(e, cfg, r, service);
        score.resize(n);
        if (p == Length)
            length_scores(e, q, r.input, cfg);
        else if (p == Cache || p == Multi)
            cache_scores(e, q, cfg);
        else
            throw std::runtime_error("unrecognized bucket policy");
        if (ids.empty()) return int(r.bucket_draw * n);
        int k = std::min(int(ids.size()), cfg.revised && p != Length && cfg.top_k_buckets > 0
                                         ? cfg.top_k_buckets : std::max(5, int(std::sqrt(n))));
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
