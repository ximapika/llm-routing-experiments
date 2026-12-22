#pragma once

// Service-local queues, admission limits, batch timers and work stealing.
#include "selector.h"
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace prefill {

class Admission {
    const Settings &cfg;
    const Input *in;
    Job *out;
    std::vector<Engine> &engines;
    std::vector<int> &ready;
    Usage &usage;
    const int n;
    const bool bucketed;
    EngineSelector selector;
    // Shared policies use only queue zero of each service. Bucketed
    // policies keep one FIFO per engine, then optionally steal work.
    std::vector<Queue> queues;
    std::vector<double> deadline;
    std::vector<int> ties, waiting;

    bool available(const Engine &e) const {
        return e.running() < cfg.max_requests && int(e.prefills.size()) < cfg.max_prefills &&
               (cfg.policy == Fixed ||
                (e.tokens < cfg.max_tokens && e.prefill_tokens < cfg.prefill_tokens));
    }

    void admit(int s, int destination, int source, double now) {
        Queue &q = queues[s * n + source];
        const int j = q.front();
        q.pop_front();
        --waiting[s];
        Engine &e = engines[s * n + destination];
        if (!e.running()) ready.push_back(s * n + destination);
        e.prefills.push_back(j);
        e.prefill_tokens += in[j].input;
        e.tokens += in[j].input;
        usage.steals += bucketed && source != destination;
        out[j].engine = destination;
        out[j].admitted = now;
    }

    void shared(int s, double now) {
        auto *e = engines.data() + s * n;
        auto &q = queues[s * n];
        while (!q.empty()) {
            int least = cfg.max_requests, count = 0;
            for (int i = 0; i < n; ++i) {
                const int load = e[i].running();
                if (cfg.policy == Batch) {
                    if (load) continue;
                } else {
                    if (!available(e[i])) continue;
                }
                if (load < least) {
                    least = load;
                    count = 0;
                }
                if (load == least) ties[count++] = i;
            }
            if (!count) return;
            int amount = 1;
            if (cfg.policy == Batch) {
                if (deadline[s] == infinity) deadline[s] = now + 100;
                if (q.size() < 4 && now < deadline[s]) return;
                deadline[s] = infinity;
                amount = std::min(4, int(q.size()));
                ++usage.batch_count;
            }
            int i = ties[int(in[q.front()].tie * count)];
            for (int k = 0; k < amount; ++k) admit(s, i, 0, now);
        }
    }

public:
    Admission(const Settings &config, const Input *inputs, Job *jobs, std::vector<Engine> &workers,
              std::vector<int> &pending, Usage &meter)
        : cfg(config), in(inputs), out(jobs), engines(workers), ready(pending), usage(meter),
          n(config.engines), bucketed(EngineSelector::bucketed(config.policy)),
          queues(n * config.services), deadline(config.services, infinity), ties(n),
          waiting(config.services) {}

    const Queue *snapshot() const { return queues.data(); }
    bool due(int service, double now) const { return deadline[service] <= now; }

    void enqueue(int s, int j, double now) {
        int bucket = -1;
        if (bucketed) {
            bucket = selector.bucket(in[j], cfg, engines.data() + s * n, queues.data() + s * n, usage);
            if (bucket < 0 || bucket >= n) throw std::runtime_error("invalid engine bucket");
        }
        out[j] = {-1, -1, -1, s, -1, bucket, 0};
        queues[s * n + std::max(0, bucket)].push_back(j);
        ++waiting[s];
        drain(s, now);
    }

    void drain(int s, double now) {
        if (!waiting[s]) return;
        if (!bucketed) return shared(s, now);
        auto *e = engines.data() + s * n;
        auto *q = queues.data() + s * n;
        for (int i = 0; i < n && waiting[s]; ++i)
            while (!q[i].empty() && available(e[i])) admit(s, i, i, now);
        // Isolation allows stealing within each group even with only one
        // request waiting. Sticky considers the next bucket before the rest.
        int split = std::max(1, n / 10);
        int first = 0;
        for (int i = 0; i < n && waiting[s]; ++i) {
            bool isolate = cfg.policy == Isolated;
            if (isolate && i == split) first = split;
            int end = isolate && i < split ? split : n;
            while (waiting[s] && available(e[i])) {
                int source = (i + 1) % n;
                if (cfg.policy != Sticky || int(q[source].size()) <= cfg.steal) {
                    if (!isolate && waiting[s] <= (cfg.policy == Sticky ? 9 : cfg.steal)) break;
                    while (first < end && q[first].empty()) ++first;
                    if (first == end) break;
                    source = first;
                }
                admit(s, i, source, now);
            }
        }
    }

    double wakeup() const {
        if (cfg.policy == Batch) return *std::min_element(deadline.begin(), deadline.end());

        return infinity;
    }
};

} // namespace prefill
