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
    std::vector<double> long_share, next_adjust;
    std::vector<bool> unlocked;

    int long_count(int s) const {
        return std::min(n - 1, std::max(1, int(n * long_share[s])));
    }

    void adjust_isolation(int s, int j, double now) {
        if (n < 2 || now < next_adjust[s]) return;
        auto *q = queues.data() + s * n;
        const int previous = long_count(s);
        const bool large = in[j].input > cfg.length_split;
        int queued = 0;
        for (int i = large ? 0 : previous; i < (large ? previous : n); ++i)
            queued += int(q[i].size());
        if (queued < cfg.batch_queue_size / 4 || queued >= cfg.batch_queue_size) return;
        long_share[s] = std::clamp(long_share[s] + (large ? .1 : -.1), .1, .9);
        next_adjust[s] = now + 30000;
        const int split = long_count(s);
        if (split == previous) return;
        // Repartition the pending queue only. Input indices preserve arrival order.
        std::vector<int> pending;
        for (int i = 0; i < n; ++i) {
            pending.insert(pending.end(), q[i].begin(), q[i].end());
            q[i].clear();
        }
        std::sort(pending.begin(), pending.end());
        for (int k : pending) q[EngineSelector::isolated_owner(in[k], cfg, split)].push_back(k);
    }

    bool select_sorted(Queue &q, const Engine *e) const {
        int minimum = cfg.max_tokens;
        for (int i = 0; i < n; ++i) minimum = std::min(minimum, e[i].tokens);
        const int remaining = cfg.max_tokens - minimum;
        std::vector<int> eligible;
        if (remaining > 1)
            for (int j : q)
                if (in[j].input <= remaining) eligible.push_back(j);
        if (eligible.empty()) {
            if (!minimum) throw std::runtime_error("no sorted request fits the empty engine's token budget");
            return false;
        }
        std::sort(eligible.begin(), eligible.end(), [&](int a, int b) {
            return in[a].input == in[b].input ? a < b : in[a].input < in[b].input;
        });
        const int j = eligible[int(in[q.front()].bucket_draw * 100) % eligible.size()];
        auto pos = std::find(q.begin(), q.end(), j);
        std::rotate(q.begin(), pos, pos + 1);
        return true;
    }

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
                if (!unlocked[s]) {
                    if (deadline[s] == infinity) deadline[s] = now + 100;
                    if (q.size() < 4 && now < deadline[s]) return;
                    deadline[s] = infinity;
                    unlocked[s] = cfg.revised;
                }
                amount = std::min(4, int(q.size()));
                ++usage.batch_count;
            } else if (cfg.revised && cfg.dynamic_sorted && (cfg.policy == Dynamic || cfg.policy == TPS)) {
                if (!select_sorted(q, e)) return;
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
          waiting(config.services), long_share(config.services, .1),
          next_adjust(config.services, -infinity), unlocked(config.services) {}

    const Queue *snapshot() const { return queues.data(); }
    bool due(int service, double now) const { return deadline[service] <= now; }

    void emptied(int index, double now) {
        if (!selector.pd_budgets.empty()) selector.pd_budgets[index].emptied(now);
    }

    void enqueue(int s, int j, double now, const Engine *view) {
        int bucket = -1;
        if (bucketed) {
            if (cfg.revised && cfg.policy == Isolated) adjust_isolation(s, j, now);
            bucket = selector.bucket(in[j], cfg, view + s * n, queues.data() + s * n, usage, long_count(s), s);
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
        int split = cfg.revised ? long_count(s) : std::max(1, n / 10);
        const int global_after = cfg.revised ? int(cfg.batch_queue_size * .9) : 9;
        const int seize_after = cfg.revised ? std::max(cfg.steal, global_after) : cfg.steal;
        int first = 0;
        for (int i = 0; i < n && waiting[s]; ++i) {
            bool isolate = cfg.policy == Isolated;
            if (isolate && i == split) first = split;
            int end = isolate && i < split ? split : n;
            while (waiting[s] && available(e[i])) {
                int source = (i + 1) % n;
                if (cfg.policy == Length && cfg.revised) {
                    const int start = std::max(0, i - int(n * cfg.extension_f / 100));
                    const int stop = std::min(n, i + std::max(2, int(n * cfg.extension_e / 100)) + 1);
                    int queued = 0;
                    for (int k = start; k < stop; ++k) queued += int(q[k].size());
                    if (queued <= cfg.length_steal_after) break;
                    source = start;
                    while (source < stop && q[source].empty()) ++source;
                    if (source == stop) break;
                } else if (cfg.policy != Sticky || int(q[source].size()) <= seize_after) {
                    if (!isolate && waiting[s] <= (cfg.policy == Sticky ? global_after : cfg.steal)) break;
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
