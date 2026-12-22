#pragma once

// Route each new prefill request to one service.
#include "../../prefill/types.h"
#include "../lottery.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace prefill {

struct ServiceSnapshot {
    double hits[max_services] = {}, loads[max_services] = {};
    bool queued[max_services] = {};
};

struct ServiceSelector {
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
    void observe(double now, int s, long long uncached) {
        int current = int(now / 5000);
        auto &bin = bins[current % 6];
        if (bin.id != current) {
            bin = {};
            bin.id = current;
        }
        bin.tokens[s] += uncached;
    }

    int balanced(const Settings &cfg, double u, double now, const double *hits, double best) const {
        const int services = cfg.services;
        const int current = int(now / 5000);
        long long tokens[max_services] = {};
        for (auto &bin : bins)
            if (bin.id > current - 6 && bin.id <= current)
                for (int i = 0; i < services; ++i) tokens[i] += bin.tokens[i];
        const long long sum = std::accumulate(tokens, tokens + services, 0LL);
        const double total = std::accumulate(cfg.weights, cfg.weights + services, 0.);
        const double alpha = std::clamp((best - .25) / .30, 0., 1.);
        int indices[max_services];
        std::iota(indices, indices + services, 0);
        double shares[max_services];
        for (int i = 0; i < services; ++i) {
            const double target = cfg.revised ? cfg.weights[i] / total : 1. / services;
            const double actual = sum ? double(tokens[i]) / sum : target;
            const double dev = std::clamp((target - actual) / target, -1., 1.);
            const double exponent = alpha * (cfg.revised ? cfg.service_hit_weight : 10.) * hits[i]
                                    + (1 - alpha) * 2 * dev;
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

    int choose(const Input &r, const Settings &cfg, const ServiceSnapshot &snapshot, double now,
               Usage &usage) const {
        const int policy = cfg.traffic, services = cfg.services;
        const double u = r.service_draw;
        const double *loads = snapshot.loads, *hits = snapshot.hits;
        int order[max_services], count = 0;
        double shares[max_services], peak = -infinity;
        if (policy == BinPack) {
            double first = infinity;
            for (int s = 0; s < services; ++s) {
                if (snapshot.queued[s] || loads[s] >= .6) continue;
                if (!cfg.revised && !cfg.service_order) return s;
                const double priority = cfg.service_order ? cfg.service_order[s] : 0.;
                if (priority > first) continue;
                if (priority < first) count = 0;
                first = priority;
                order[count] = s;
                shares[count++] = cfg.weights[s];
            }
            if (count) return lottery(order, shares, count, u);
        }
        if (policy == Weighted || policy == User || policy == HRW || policy == BinPack) {
            // W2 lacks user/session keys. BinPack falls back when no tier is eligible.
            if (policy != Weighted) ++usage.fallback;
            if (!cfg.revised) return int(u * services);
            std::iota(order, order + services, 0);
            return lottery(order, cfg.weights, services, u);
        }
        const double best = *std::max_element(hits, hits + services);
        const double service_hit_weight = cfg.revised ? cfg.service_hit_weight : 10.;
        if (policy == Balanced) return balanced(cfg, u, now, hits, best);

        if (policy == Pure) {
            // Pure suppresses all lower-scoring services on a full hit.
            for (int s = 0; s < services; ++s) {
                if (best >= 1. && hits[s] != best) continue;
                order[count] = s;
                shares[count++] = (cfg.revised ? cfg.weights[s] : 1.) *
                                  (best >= 1. ? 1. : std::pow(2., service_hit_weight * hits[s]));
            }
            return lottery(order, shares, count, u);
        }
        if (policy != CacheAware && policy != LengthAware)
            throw std::runtime_error("unrecognized traffic policy");
        for (int s = 0; s < services; ++s) {
            double z = (cfg.revised ? std::log2(cfg.weights[s]) : 0.)
                       + (cfg.revised ? cfg.prefill_bs_weight : 20.) * (1 - loads[s])
                       + service_hit_weight * hits[s];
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
