#pragma once

// Routing metadata is advisory. It never reserves KV, changes physical
// admission counters or changes when the execution cache publishes a block.
#include "types.h"
#include "../policies/service/selector.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <unordered_map>
#include <vector>

namespace prefill {

class PrefixIndex {
    struct Entry {
        double expires = 0;
        std::vector<int> owners;
    };
    std::unordered_map<uint64_t, Entry> keys;
    std::vector<Entry *> pending;

public:
    // A segment is shared only along a common prefix. A single compressed
    // segment can contain several probe depths, so depth is part of the key.
    // W2 has no data for sub-block probes (64, 128 and 384 tokens).
    void lookup(int begin, int end, const Segment *path, int length, bool service,
                double now, double ttl, double *hits) {
        pending.clear();
        int k = begin;
        auto probe = [&](int depth) {
            while (k < end && path[k].depth < depth) ++k;
            if (k == end) throw std::invalid_argument("incomplete prefix path");
            const auto key = (uint64_t(path[k].id) << 32) | unsigned(depth);
            auto &entry = keys[key];
            if (entry.expires <= now) entry.owners.clear();
            entry.expires = now + ttl; // both read and write refresh the entire Redis key
            for (int owner : entry.owners) hits[owner] = double(depth * block) / length;
            pending.push_back(&entry);
        };
        const int blocks = length / block;
        for (int depth = 1; depth <= blocks; depth *= 2) {
            probe(depth);
            if (service && depth >= 2 && depth + depth / 2 <= blocks) probe(depth + depth / 2);
        }
    }

    // Even if work is later stolen, the index keeps the original target.
    void remember(int target) {
        for (auto entry : pending) {
            auto &ids = entry->owners;
            if (std::find(ids.begin(), ids.end(), target) == ids.end()) ids.push_back(target);
        }
    }
};

class LoadReports {
    struct ServiceChange {
        double time;
        int service, pending;
        long long uncached;
        bool arrival;
    };
    struct EngineChange {
        double time;
        int index, pending, tokens, prefill_tokens;
    };
    const Settings &cfg;
    std::deque<ServiceChange> services;
    std::deque<EngineChange> engines;
    int sampled[max_services] = {};
    std::vector<Engine> view;

    void update(const EngineChange &r) {
        // W2 running equals the prefill count. Request IDs stay in the real
        // queues and are never consumed from this read-only selection view.
        auto &e = view[r.index];
        e.prefills.resize(r.pending);
        e.tokens = r.tokens;
        e.prefill_tokens = r.prefill_tokens;
    }

public:
    explicit LoadReports(const Settings &params)
        : cfg(params), view(params.services * params.engines) {}

    // Event history permits sampling an idle interval without scheduling
    // ticks. Completions and waiting work are visible at a sample boundary,
    // while arrivals on that boundary appear only in the following sample.
    void record(double now, int s, const Engine *actual, bool arrival, long long uncached,
                ServiceSelector &routing) {
        if (!cfg.reported) {
            if (uncached) routing.observe(now, s, uncached);
            return;
        }
        int pending = 0;
        for (int i = s * cfg.engines; i < (s + 1) * cfg.engines; ++i) {
            const auto &e = actual[i];
            pending += e.running();
            if (cfg.report_delay_ms > 0)
                engines.push_back({now, i, e.running(), e.tokens, e.prefill_tokens});
        }
        services.push_back({now, s, pending, uncached, arrival});
    }

    double advance(double now, ServiceSelector &routing) {
        if (!cfg.reported) return now;
        double visible = now - cfg.report_delay_ms;
        while (!engines.empty() && engines.front().time <= visible) {
            update(engines.front());
            engines.pop_front();
        }
        if (cfg.report_ms > 0) visible = std::floor(visible / cfg.report_ms) * cfg.report_ms;
        while (!services.empty()) {
            const auto &r = services.front();
            if (r.time > visible || (cfg.report_ms > 0 && r.time == visible && r.arrival)) break;
            sampled[r.service] = r.pending;
            if (r.uncached) routing.observe(r.time, r.service, r.uncached);
            services.pop_front();
        }
        return std::max(0., visible);
    }

    double utilization(int s, int actual) const {
        return double(cfg.reported ? sampled[s] : actual) / (cfg.engines * cfg.max_prefills);
    }

    const Engine *engine_view(int s, const Engine *actual, const double *hits) {
        const bool delayed = cfg.reported && cfg.report_delay_ms > 0;
        if (!delayed && !hits) return actual;
        for (int i = s * cfg.engines; i < (s + 1) * cfg.engines; ++i) {
            if (!delayed) update({0., i, actual[i].running(), actual[i].tokens, actual[i].prefill_tokens});
            view[i].hit = hits ? hits[i - s * cfg.engines] : actual[i].hit;
        }
        return view.data();
    }
};

} // namespace prefill
