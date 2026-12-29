// W2 P-pool replay. Admission queues and prefix caches are local to each service.
// No generated-length field, decode kernel, KV transport, or decode feedback.
#include "../policies/engine/admission.h"
#include "../policies/service/selector.h"
#include "observations.h"
#include "types.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <list>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prefill {
namespace {
using Event = std::pair<double, int>;

struct Bracket {
    int lo, hi;
    double weight;
    Bracket(const int *axis, int size, double value) {
        hi = int(std::lower_bound(axis, axis + size, value) - axis);
        if (hi == size || value < axis[0]) throw std::runtime_error("outside the timing grid");
        lo = hi - (axis[hi] != value);
        weight = lo == hi ? 0. : (value - axis[lo]) / (axis[hi] - axis[lo]);
    }
    template <class F> double interpolate(F get) const {
        if (lo == hi) return get(lo);
        return (1 - weight) * get(lo) + weight * get(hi);
    }
};

// Each radix segment is present on a set of engines. Its retained prefix can
// end inside the segment after LRU eviction. All ancestors are always at
// least as recent as their children, so a retained block proves its ancestry.
class Caches {
    struct Entry {
        int id, begin, end, owner, slot;
        int64_t pinned_step = 0;
    };
    struct Pool {
        int used = 0;
        std::list<Entry> lru; // most recent first
        std::unordered_map<int, std::list<Entry>::iterator> index;
    };
    std::vector<Pool> pools;
    std::vector<std::vector<Entry *>> holders;
    std::vector<int64_t> scheduled;
    const int *offsets;
    const Segment *path;
    const int capacity;
    Usage &usage;
    std::vector<int> dirty;

public:
    struct Reservations {
        int pinned = 0, reserved = 0;
    };
    Caches(int n, int segments, const int *o, const Segment *p, int cap, Usage &stats)
        : pools(n), holders(segments), scheduled(segments), offsets(o), path(p), capacity(cap), usage(stats) {}

    void snapshot(Engine *engines, int j, int tokens) {
        for (int i : dirty) engines[i].hit = 0;
        dirty.clear();
        const int max_hit = (tokens - 1) / block;
        for (int k = offsets[j]; k < offsets[j + 1] && max_hit; ++k) {
            const auto &list = holders[path[k].id];
            if (list.empty()) break;
            for (auto a : list) {
                auto &e = engines[a->owner];
                if (!e.hit) dirty.push_back(a->owner);
                e.hit = double(std::min(a->end, max_hit) * block) / tokens;
            }
            if (path[k].depth >= max_hit) break;
        }
    }

    // A later row of this forward can share complete blocks scheduled by
    // earlier rows. The step ID is unique across engines. Route snapshots
    // consult holders only, so no other arrival can see these blocks yet.
    void offer(int j) {
        for (int k = offsets[j]; k < offsets[j + 1]; ++k)
            scheduled[path[k].id] = usage.prefill_steps + 1;
    }

    int reserve(int i, int j, int length, Reservations &batch) {
        auto &p = pools[i];
        int present = 0, shared = 0;
        const int64_t step = usage.prefill_steps + 1;
        // Move resident ancestors to the front in reverse order to pin them
        // while the missing suffix and private partial block are reserved.
        int k = offsets[j];
        for (; k < offsets[j + 1]; ++k) {
            auto a = p.index.find(path[k].id);
            if (a == p.index.end()) break;
            present = a->second->end;
            if (a->second->pinned_step == step) shared += present - a->second->begin;
        }
        int available = present;
        for (int h = offsets[j]; h < offsets[j + 1] && scheduled[path[h].id] == step; ++h)
            available = std::max(available, path[h].depth);
        const int extra = ((length + 15) / 16) * 16 - available * block;
        const int pinned = batch.pinned + extra + (present - shared) * block;
        if (pinned > capacity) {
            if (batch.pinned) return -1;  // defer this FIFO suffix until the next step
            throw std::runtime_error("prompt larger than KV pool");
        }
        batch.pinned = pinned;
        batch.reserved += extra;
        usage.peak_pinned_tokens = std::max<int64_t>(usage.peak_pinned_tokens, pinned);
        while (k > offsets[j]) {
            auto a = p.index.at(path[--k].id);
            a->pinned_step = step;
            p.lru.splice(p.lru.begin(), p.lru, a);
        }
        while (p.used * block + batch.reserved > capacity) {
            auto &old = p.lru.back();
            if (old.pinned_step == step) throw std::runtime_error("attempt to evict live KV");
            int evict =
                std::min(old.end - old.begin, (p.used * block + batch.reserved - capacity + block - 1) / block);
            old.end -= evict;
            p.used -= evict;
            usage.evicted_blocks += evict;
            if (old.end == old.begin) {
                auto &v = holders[old.id];
                v[old.slot] = v.back();
                v.back()->slot = old.slot;
                v.pop_back();
                p.index.erase(old.id);
                p.lru.pop_back();
            }
        }
        usage.peak_tokens = std::max<int64_t>(usage.peak_tokens, p.used * block + batch.reserved);
        const int cap = (length - 1) / block;
        const int reused = std::min(available, cap) * block;
        const int additional = reused - std::min(present, cap) * block;
        usage.same_step_reused_tokens += additional;
        usage.same_step_hits += additional > 0;
        return reused;
    }

    void publish(int i, int j) {
        auto &p = pools[i];
        for (int k = offsets[j + 1]; k > offsets[j];) {
            const auto &v = path[--k];
            auto a = p.index.find(v.id);
            if (a == p.index.end()) {
                auto &owners = holders[v.id];
                int begin = k == offsets[j] ? 0 : path[k - 1].depth;
                p.lru.push_front({v.id, begin, v.depth, i, int(owners.size())});
                p.index.emplace(v.id, p.lru.begin());
                owners.push_back(&p.lru.front());
                p.used += v.depth - begin;
            } else {
                p.used += v.depth - a->second->end;
                a->second->end = v.depth;
                p.lru.splice(p.lru.begin(), p.lru, a->second);
            }
        }
        if (p.used * block > capacity) throw std::runtime_error("KV budget exceeded");
    }
};

class Replay {
    ServiceSelector routing{};
    const int services;
    const Input *in;
    Job *out;
    const Settings &cfg;
    const Grid &g;
    Caches cache;
    Usage &usage;
    const int n;
    std::vector<Engine> engines;
    std::vector<int> ready;
    Admission admission;
    const int *offsets;
    const Segment *path;
    PrefixIndex service_index;
    std::vector<PrefixIndex> engine_indices;
    std::vector<double> bucket_hits;
    LoadReports reports;
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events;
    double now = 0;

    int complete(int index) {
        auto &e = engines[index];
        int uncached = 0;
        for (int k = 0; k < e.finishing; ++k) {
            int j = e.prefills.front();
            cache.publish(index, j);
            e.prefills.pop_front();
            e.prefill_tokens -= in[j].input;
            e.tokens -= in[j].input;
            out[j].first = now;
            if (cfg.traffic == Balanced) uncached += in[j].input - out[j].reused;
        }
        e.last_end = now;
        if (e.running()) ready.push_back(index);
        else if (cfg.policy == PD) admission.emptied(index, now);
        return uncached;
    }

    void arrive(int j) {
        const auto &r = in[j];
        const bool by_service = ServiceSelector::needs_cache(cfg.traffic);
        const bool by_engine = EngineSelector::needs_cache(cfg.policy);
        if (by_service || by_engine) cache.snapshot(engines.data(), j, r.input);
        const double sampled_at = reports.advance(now, routing);
        const auto *queues = admission.snapshot();
        ServiceSnapshot snapshot;
        double actual_hits[max_services] = {};
        int pending[max_services] = {};
        for (int s = 0; s < services; ++s) {
            for (int i = s * n; i < (s + 1) * n; ++i) {
                actual_hits[s] = std::max(actual_hits[s], engines[i].hit);
                pending[s] += engines[i].running();
                if (!queues[i].empty()) snapshot.queued[s] = true;
            }
            snapshot.loads[s] = reports.utilization(s, pending[s]);
            if (!cfg.estimated) snapshot.hits[s] = actual_hits[s];
        }
        if (cfg.estimated && by_service)
            service_index.lookup(offsets[j], offsets[j + 1], path, r.input, true,
                                 now, cfg.prefix_ttl_ms, snapshot.hits);
        const int s = routing.choose(r, cfg, snapshot, sampled_at, usage);
        if (s < 0 || s >= services) throw std::runtime_error("invalid service assignment");
        if (cfg.estimated && by_service) service_index.remember(s);

        const double *predictions = nullptr;
        if (cfg.estimated && by_engine) {
            std::fill(bucket_hits.begin(), bucket_hits.end(), 0.);
            engine_indices[s].lookup(offsets[j], offsets[j + 1], path, r.input, false,
                                     now, cfg.prefix_ttl_ms, bucket_hits.data());
            predictions = bucket_hits.data();
        }
        const auto *view = reports.engine_view(s, engines.data(), predictions);
        admission.enqueue(s, j, now, view);
        if (cfg.estimated && by_engine) engine_indices[s].remember(out[j].bucket);
        reports.record(now, s, engines.data(), true, 0, routing);

        // Compare only the chosen targets against their arrival-time state.
        // Execution may occur later, or on another engine after stealing.
        if (now < cfg.start) return;
        ++usage.load_n;
        usage.load_ae += std::abs(snapshot.loads[s] - double(pending[s]) / (n * cfg.max_prefills));
        if (by_service) {
            ++usage.service_n;
            usage.service_hit_ae += std::abs(snapshot.hits[s] - actual_hits[s]);
            usage.service_predicted += snapshot.hits[s] > 0;
            usage.service_false += snapshot.hits[s] > 0 && actual_hits[s] == 0;
        }
        if (by_engine) {
            const int i = s * n + out[j].bucket;
            ++usage.engine_n;
            usage.engine_hit_ae += std::abs(view[i].hit - engines[i].hit);
            usage.engine_predicted += view[i].hit > 0;
            usage.engine_false += view[i].hit > 0 && engines[i].hit == 0;
        }
    }

    double work(int q, int c, bool final) const {
        return g.linear * q + g.attention * (double(q) * c + q * (q + 1) / 2) +
               (final ? g.logits : 0.);
    }

    void account(Engine &e, double at, double ms, double device, double flops,
                 int count, int tokens) {
        if (!(ms > 0 && std::isfinite(ms) && device >= 0 && device <= ms + 1e-8))
            throw std::runtime_error("invalid chunk latency");
        double overlap = std::max(0., std::min(at + ms, cfg.stop) - std::max(at, cfg.start));
        if (overlap > 0) {
            usage.device += overlap / ms * device;
            usage.flops += overlap / ms * flops;
            e.busy += overlap;
        }
        usage.prefill_tokens += tokens;
        usage.prefill_chunks += count;
        ++usage.prefill_steps;
        usage.multi_prefill_steps += count > 1;
        usage.max_prefill_batch = std::max<int64_t>(usage.max_prefill_batch, count);
    }

    // Share complete blocks within this pass. Routing sees a new prefix only
    // at completion. Arrivals during a full chunk can join a later tail step.
    void launch_batch(int index) {
        auto &e = engines[index];
        Caches::Reservations pins;
        int q[32], c[32], count = 0, left = g.chunk;
        const int limit = std::min({32, cfg.max_requests, e.running()});
        double flops = 0.;
        e.finishing = 0;
        for (; count < limit && left; ++count) {
            const int j = e.prefills[count], length = in[j].input;
            const int reused = cache.reserve(index, j, length, pins);
            if (reused < 0) break;
            if (!e.partial_context) {
                out[j].prefill_start = now;
                out[j].reused = reused;
            }
            c[count] = e.partial_context ? e.partial_context : reused;
            q[count] = std::min(left, length - c[count]);
            left -= q[count];
            const int end = c[count] + q[count];
            const bool final = end == length;
            flops += work(q[count], c[count], final);
            e.finishing += final;
            e.partial_context = final ? 0 : end;
            if (final && left && count + 1 < limit) cache.offer(j);
        }
        double ms = 0., device = 0.;
        const bool idle = now - e.last_end >= 500;
        if (!count || g.predict_batch(count, q, c, idle, &ms, &device) != 1)
            throw std::runtime_error("Frontier batch predictor failed");
        account(e, now, ms, device, flops, count, g.chunk - left);
        events.emplace(now + ms, index);
    }

    // Serial compatibility mode can collapse all chunks into one event.
    void launch(int index) {
        if (cfg.multi_prefill) return launch_batch(index);
        auto &e = engines[index];
        e.finishing = 1;
        const int j = e.prefills.front(), length = in[j].input;
        out[j].prefill_start = now;
        Caches::Reservations pins;
        int c = out[j].reused = cache.reserve(index, j, length, pins);
        double at = now;
        while (c < length) {
            int q = std::min(g.chunk, length - c);
            bool idle = at - e.last_end >= 500 && c == out[j].reused;
            double ms = 0., device = 0.;
            if (g.predict) {
                if (g.predict(q, c, idle, &ms, &device) != 1)
                    throw std::runtime_error("Frontier predictor failed");
            } else {
                Bracket query(g.q, g.nq, q), context(g.c, g.nc, c);
                auto value = [&](const double *table) {
                    return query.interpolate([&](int qi) {
                        return context.interpolate([&](int ci) { return table[qi * g.nc + ci]; });
                    });
                };
                ms = value(idle ? g.idle : g.prefill);
                device = value(idle ? g.device_idle : g.device_prefill);
            }
            account(e, at, ms, device, work(q, c, c + q == length), 1, q);
            at += ms;
            c += q;
        }
        events.emplace(at, index);
    }

public:
    Replay(const Input *x, Job *y, const Settings &params, const Grid &grid, int segments,
           const int *offsets, const Segment *path, Usage &meter)
        : services(params.services), in(x), out(y), cfg(params), g(grid),
          cache(services * params.engines, segments, offsets, path, params.cache_tokens, meter),
          usage(meter), n(params.engines), engines(n * services),
          admission(cfg, in, out, engines, ready, usage), offsets(offsets), path(path),
          engine_indices(services), bucket_hits(n), reports(cfg) {}

    void run(int count) {
        int cursor = 0;
        auto next = [&]() { return cursor < count ? in[cursor].arrival : infinity; };
        double timer = infinity;
        while (cursor < count || !events.empty() || timer < infinity) {
            now = std::min(next(), events.empty() ? infinity : std::get<0>(events.top()));
            now = std::min(now, timer);
            bool retry[max_services] = {};
            long long uncached[max_services] = {};
            while (!events.empty() && std::get<0>(events.top()) == now) {
                auto [when, index] = events.top();
                events.pop();
                uncached[index / n] += complete(index);
                if (engines[index].finishing) retry[index / n] = true;
            }
            for (int s = 0; s < services; ++s) {
                if (!retry[s] && !admission.due(s, now)) continue;
                admission.drain(s, now);
                if (cursor < count) reports.record(now, s, engines.data(), false, uncached[s], routing);
            }
            while (next() == now) arrive(cursor++);
            // Same ordering as W1's scan of all idle engines, without a
            // global scan per completion on deployments with many engines.
            if (ready.size() > 1) std::sort(ready.begin(), ready.end());
            timer = admission.wakeup();
            if (timer <= now) throw std::runtime_error("scheduler timer stuck");
            for (int index : ready) launch(index);
            ready.clear();
        }
        for (auto &e : engines) {
            usage.busy += e.busy;
            if (e.running() || e.tokens || e.prefill_tokens)
                throw std::runtime_error("inconsistent drained engine");
        }
        for (int i = 0; i < count; ++i)
            if (out[i].first <= out[i].prefill_start || out[i].prefill_start < out[i].admitted ||
                out[i].admitted < in[i].arrival)
                throw std::runtime_error("invalid job timestamps");
    }
};
} // namespace

extern "C" void set_pd_draw(PDDraw draw) { pd_draw = draw; }

extern "C" int replay(int count, const Input *inputs, Job *jobs, const Settings *cfg, const Grid *grid,
                      int segments, const int *offsets, const Segment *path, Usage *usage, char *error,
                      int capacity) {
    try {
        if (cfg->multi_prefill && !grid->predict_batch)
            throw std::invalid_argument("missing Frontier batch predictor");
        if (cfg->services < 2 || cfg->services > max_services || cfg->engines < 1)
            throw std::invalid_argument("invalid replay topology");
        for (int j = 0; j < count; ++j) {
            const auto &r = inputs[j];
            if (!(r.arrival >= 0 && r.arrival < cfg->stop) || (j && r.arrival < inputs[j - 1].arrival) ||
                r.input <= 0 || (!grid->predict && r.input > grid->c[grid->nc - 1]) ||
                offsets[j + 1] < offsets[j] ||
                !(r.tie >= 0 && r.tie < 1) || !(r.service_draw >= 0 && r.service_draw < 1) ||
                !(r.bucket_draw >= 0 && r.bucket_draw < 1))
                throw std::invalid_argument("bad replay input");
        }
        Replay(inputs, jobs, *cfg, *grid, segments, offsets, path, *usage).run(count);
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
        return -1;
    }
}

} // namespace prefill
