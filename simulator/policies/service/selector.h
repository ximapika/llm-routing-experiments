#pragma once

// Route each new prefill request to one service.
#include "../../prefill/types.h"
#include "../lottery.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace prefill {

struct ServiceSelector {
    static constexpr double service_hit_weight = 10.;
    static bool needs_cache(int policy) {
        return policy == CacheAware || policy == LengthAware || policy == Pure || policy == Balanced;
    }

    // Balanced sees completed uncached tokens in the current 5s bin plus five
    // prior bins. IDs avoid stale observations after a long idle gap.
    struct Bin {
        int id = -1;
        long long tokens[max_services] = {};
    } bins[6];

    // Call once on the final chunk, using the entire input minus actual reuse.
    void observe(double now, int s, int uncached) {
        int current = int(now / 5000);
        auto &bin = bins[current % 6];
        if (bin.id != current) {
            bin = {};
            bin.id = current;
        }
        bin.tokens[s] += uncached;
    }

    int balanced(int services, double u, double now, const double *hits, double best) const {
        const int current = int(now / 5000);
        long long tokens[max_services] = {};
        for (auto &bin : bins)
            if (bin.id > current - 6 && bin.id <= current)
                for (int i = 0; i < services; ++i) tokens[i] += bin.tokens[i];
        const long long sum = std::accumulate(tokens, tokens + services, 0LL);
        const double target = 1. / services;
        const double alpha = std::clamp((best - .25) / .30, 0., 1.);
        int indices[max_services];
        std::iota(indices, indices + services, 0);
        double shares[max_services];
        for (int i = 0; i < services; ++i) {
            const double actual = sum ? double(tokens[i]) / sum : target;
            const double dev = std::clamp((target - actual) / target, -1., 1.);
            const double exponent = alpha * service_hit_weight * hits[i] + (1 - alpha) * 2 * dev;
            shares[i] = target * std::pow(2., exponent);
        }
        return lottery(indices, shares, services, u);
    }

    static double scale(double n) { return n / (n + 10000.); }
    static double length_affinity(int n, bool longer, double best, const Settings &cfg) {
        double x = scale(n), a = scale(longer ? cfg.min_long : 0);
        double lo = scale(longer ? cfg.prefer_split : 1), hi = longer ? 1. : scale(cfg.prefer_split);
        if (x <= lo) return (x - a) / (lo - a);
        if (x <= hi) return 1. - (1. - best) * (x - lo) / (hi - lo);
        // Only a short service has a finite upper endpoint.
        return best * (scale(cfg.max_short) - x) / (scale(cfg.max_short) - hi);
    }

    int choose(const Input &r, const Settings &cfg, const Engine *e, const Queue *q, double now,
               Usage &usage) const {
        const int policy = cfg.traffic, n = cfg.engines, services = cfg.services;
        const double u = r.service_draw;
        if (policy == Weighted) return int(u * services);
        if (policy == User || policy == HRW) {
            // The request schema carries neither user nor session keys.
            ++usage.fallback;
            return int(u * services);
        }
        double hits[max_services] = {}, loads[max_services] = {}, best = 0.;
        for (int s = 0; s < services; ++s) {
            int pending = 0;
            bool queued = false;
            for (int i = s * n; i < (s + 1) * n; ++i) {
                if (policy != BinPack) hits[s] = std::max(hits[s], e[i].hit);
                if (policy == BinPack && !q[i].empty()) queued = true;
                pending += int(e[i].prefills.size());
            }
            loads[s] = double(pending) / (n * cfg.max_prefills);
            if (policy == BinPack && loads[s] < .6 && !queued) return s;
            best = std::max(best, hits[s]);
        }
        if (policy == BinPack) {
            ++usage.fallback;
            return int(u * services);
        }
        if (policy == Balanced) return balanced(services, u, now, hits, best);

        int order[max_services], count = 0;
        double shares[max_services], peak = -infinity;
        if (policy == Pure) {
            // Pure suppresses all lower-scoring services on a full hit.
            for (int s = 0; s < services; ++s) {
                if (best >= 1. && hits[s] != best) continue;
                order[count] = s;
                shares[count++] = best >= 1. ? 1. : std::pow(2., service_hit_weight * hits[s]);
            }
            return lottery(order, shares, count, u);
        }
        if (policy != CacheAware && policy != LengthAware)
            throw std::runtime_error("unrecognized traffic policy");
        for (int s = 0; s < services; ++s) {
            double z = 20 * (1 - loads[s]) + service_hit_weight * hits[s];
            if (policy == LengthAware) {
                const bool longer = cfg.long_mask & (1 << s);
                if (longer ? r.input < cfg.min_long : r.input > cfg.max_short) continue;
                if (loads[s] > .6 && (longer ? r.input < cfg.prefer_split : r.input > cfg.prefer_split))
                    continue;
                // The global best includes services filtered out for length.
                z += cfg.affinity_weight * length_affinity(r.input, longer, best, cfg);
            }
            order[count] = s;
            shares[count++] = z;
            peak = std::max(peak, z);
        }
        if (!count) throw std::runtime_error("no eligible service");
        for (int i = 0; i < count; ++i) shares[i] = std::pow(2., shares[i] - peak);
        return lottery(order, shares, count, u);
    }
};

} // namespace prefill
