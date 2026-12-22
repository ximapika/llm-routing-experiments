// W2 P-pool replay. Admission queues and prefix caches are local to each service.
// No generated-length field, decode kernel, KV transport, or decode feedback.
#include <list>
#include <cstdint>
#include <numeric>
#include <climits>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {
// Service roles use the positive bits of the length-routing mask.
constexpr int max_services = std::numeric_limits<int>::digits;
constexpr double infinity = std::numeric_limits<double>::infinity();
enum Policy { Fixed, Dynamic, Cache, Length, Batch, Isolated, Sticky, TPS, Multi, PD };

struct Input {
    double arrival, tie, service_draw, bucket_draw;
    int input;
};
struct Job {
    double first, prefill_start, admitted;
    int service, engine, bucket, reused;
};
struct Settings {
    int engines, policy, max_requests, max_tokens, max_prefills, prefill_tokens, steal, cache_tokens;
    double start, stop;
    int traffic, services;
    int long_mask, prefer_split, min_long, max_short;
    double affinity_weight;
};
struct Grid {
    int nq, nc, nk, chunk, page;
    double linear, attention, logits;
    const int *q, *c, *kv;
    const double *prefill, *idle, *device_prefill, *device_idle, *step, *device_step;
};

struct Usage {
    double busy, device, flops;
    int fallback, random_bucket, batch_count, steals;
    int64_t prefill_chunks, prefill_tokens, evicted_blocks, peak_tokens;
};
struct Segment { int id, depth; }; // end depth in 256-token blocks
constexpr int block=256;
struct Bracket {
    int lo, hi;
    double weight;
    Bracket(const int *axis, int size, double value) {
        hi = int(std::lower_bound(axis,axis+size,value)-axis);
        if (hi==size || value<axis[0]) throw std::runtime_error("outside the timing grid");
        lo = hi - (axis[hi]!=value);
        weight = lo==hi ? 0. : (value-axis[lo])/(axis[hi]-axis[lo]);
    }
    template<class F> double interpolate(F get) const {
        if (lo==hi) return get(lo);
        return (1-weight)*get(lo) + weight*get(hi);
    }
};


struct Engine {
    std::deque<int> prefills;
    int tokens = 0, prefill_tokens = 0;
    double last_end = -infinity, busy = 0, hit = 0;
    int running() const { return int(prefills.size()); }
};

using Event = std::pair<double, int>;
using Queue = std::deque<int>;
#include "selectors.h"

// Each radix segment is present on a set of engines. Its retained prefix can
// end inside the segment after LRU eviction. All ancestors are always at
// least as recent as their children, so a retained block proves its ancestry.
class Caches {
    struct Entry { int id, begin, end, owner, slot; };
    struct Pool {
        int used = 0;
        std::list<Entry> lru; // most recent first
        std::unordered_map<int,std::list<Entry>::iterator> index;
    };
    std::vector<Pool> pools;
    std::vector<std::vector<Entry*>> holders;
    const int *offsets;
    const Segment *path;
    const int capacity;
    Usage &usage;
    std::vector<int> dirty;
public:
    Caches(int n, int segments, const int *o, const Segment *p, int cap, Usage &stats)
        : pools(n), holders(segments), offsets(o), path(p), capacity(cap), usage(stats) {}

    void snapshot(Engine *engines, int j, int tokens) {
        for (int i:dirty) engines[i].hit=0;
        dirty.clear();
        const int max_hit=(tokens-1)/block;
        for (int k=offsets[j];k<offsets[j+1] && max_hit;++k) {
            const auto &list=holders[path[k].id];
            if (list.empty()) break;
            for (auto a:list) {
                auto &e=engines[a->owner];
                if (!e.hit) dirty.push_back(a->owner);
                e.hit=double(std::min(a->end,max_hit)*block)/tokens;
            }
            if (path[k].depth>=max_hit) break;
        }
    }

    int reserve(int i, int j, int length) {
        auto &p=pools[i];
        int present=0;
        // Move resident ancestors to the front in reverse order to pin them
        // while the missing suffix and private partial block are reserved.
        int k=offsets[j];
        for (;k<offsets[j+1];++k) {
            auto a=p.index.find(path[k].id);
            if (a==p.index.end()) break;
            present=a->second->end;
        }
        while (k>offsets[j]) {
            auto a=p.index.at(path[--k].id);
            p.lru.splice(p.lru.begin(),p.lru,a);
        }
        int extra=((length+15)/16)*16-present*block;
        if (length>capacity) throw std::runtime_error("prompt larger than KV pool");
        while (p.used*block+extra>capacity) {
            auto &old=p.lru.back();
            int evict=std::min(old.end-old.begin,(p.used*block+extra-capacity+block-1)/block);
            old.end-=evict;
            p.used-=evict;
            usage.evicted_blocks+=evict;
            if (old.end==old.begin) {
                auto &v=holders[old.id];
                v[old.slot]=v.back(); v.back()->slot=old.slot; v.pop_back();
                p.index.erase(old.id);
                p.lru.pop_back();
            }
        }
        usage.peak_tokens=std::max<int64_t>(usage.peak_tokens,p.used*block+extra);
        return std::min(present,(length-1)/block)*block;
    }

    void publish(int i, int j) {
        auto &p=pools[i];
        for (int k=offsets[j+1];k>offsets[j];) {
            const auto &v=path[--k];
            auto a=p.index.find(v.id);
            if (a==p.index.end()) {
                auto &owners=holders[v.id];
                int begin=k==offsets[j] ? 0 : path[k-1].depth;
                p.lru.push_front({v.id,begin,v.depth,i,int(owners.size())});
                p.index.emplace(v.id,p.lru.begin());
                owners.push_back(&p.lru.front());
                p.used+=v.depth-begin;
            } else {
                p.used+=v.depth-a->second->end;
                a->second->end=v.depth;
                p.lru.splice(p.lru.begin(),p.lru,a->second);
            }
        }
        if (p.used*block>capacity) throw std::runtime_error("KV budget exceeded");
    }
};

class Replay {
    Selectors sel{};
    const bool bucketed;
    const int services;
    std::vector<double> deadline;
    const Input *in;
    Job *out;
    const Settings &cfg;
    const Grid &g;
    Caches cache;
    Usage &usage;
    const int n;
    std::vector<Engine> engines;
    std::vector<Queue> queues;
    std::vector<int> ties, ready;
    std::vector<int> waiting;
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events;
    double now = 0;

    bool available(const Engine &e) const {
        return e.running() < cfg.max_requests && int(e.prefills.size()) < cfg.max_prefills &&
               (cfg.policy == Fixed || (e.tokens < cfg.max_tokens && e.prefill_tokens < cfg.prefill_tokens));
    }

    void admit(int s, int destination, int source) {
        Queue &q = queues[s*n+source];
        const int j = q.front();
        q.pop_front();
        --waiting[s];
        Engine &e = engines[s*n+destination];
        if (!e.running()) ready.push_back(s*n+destination);
        e.prefills.push_back(j);
        e.prefill_tokens += in[j].input;
        e.tokens += in[j].input;
        usage.steals += bucketed && source!=destination;
        out[j].engine = destination;
        out[j].admitted = now;
    }

    void shared(int s) {
        auto *e = engines.data()+s*n;
        auto &q = queues[s*n];
        while (!q.empty()) {
            int least = cfg.max_requests, count = 0;
            for (int i=0; i<n; ++i) {
                const int load = e[i].running();
                if (cfg.policy==Batch) {
                    if (load) continue;
                } else {
                    if (!available(e[i])) continue;
                }
                if (load < least) { least = load; count = 0; }
                if (load == least) ties[count++] = i;
            }
            if (!count) return;
            int amount = 1;
            if (cfg.policy==Batch) {
                if (deadline[s]==infinity) deadline[s] = now+100;
                if (q.size()<4 && now<deadline[s]) return;
                deadline[s] = infinity;
                amount = std::min(4,int(q.size()));
                ++usage.batch_count;
            }
            int i = ties[int(in[q.front()].tie * count)];
            for (int k=0; k<amount; ++k) admit(s,i,0);
        }
    }

    void drain(int s) {
        if (!waiting[s]) return;
        if (!bucketed) return shared(s);
        auto *e = engines.data()+s*n;
        auto *q = queues.data()+s*n;
        for (int i=0; i<n && waiting[s]; ++i)
            while (!q[i].empty() && available(e[i])) admit(s,i,i);
        // Isolation allows stealing within each group even with only one
        // request waiting. Sticky considers the next bucket before the rest.
        int split = std::max(1, n/10);
        int first = 0;
        for (int i=0; i<n && waiting[s]; ++i) {
            bool isolate = cfg.policy==Isolated;
            if (isolate && i==split) first=split;
            int end = isolate && i<split ? split : n;
            while (waiting[s] && available(e[i])) {
                int source = (i+1)%n;
                if (cfg.policy!=Sticky || int(q[source].size())<=cfg.steal) {
                    if (!isolate && waiting[s]<=(cfg.policy==Sticky?9:cfg.steal)) break;
                    while (first<end && q[first].empty()) ++first;
                    if (first==end) break;
                    source = first;
                }
                admit(s,i,source);
            }
        }
    }

    double wakeup() const {
        if (cfg.policy==Batch)
            return *std::min_element(deadline.begin(),deadline.end());

        return infinity;
    }

    void complete(int index) {
        auto &e=engines[index];
        int j=e.prefills.front();
        cache.publish(index,j);
        if (cfg.traffic==5) sel.observe(now,index/n,in[j].input-out[j].reused);
        e.last_end=now;
        e.prefills.pop_front();
        e.prefill_tokens-=in[j].input;
        e.tokens-=in[j].input;
        out[j].first=now;
        if (e.running()) ready.push_back(index);
    }

    // With no decoders, neither admission nor prefix visibility changes
    // between consecutive chunks of a prompt. Account for each chunk while
    // keeping just its final completion event in the scheduler heap.
    void launch(int index) {
        auto &e=engines[index];
        const int j=e.prefills.front(), length=in[j].input;
        out[j].prefill_start=now;
        int c=out[j].reused=cache.reserve(index,j,length);
        double at=now;
        while (c<length) {
            int q=std::min(g.chunk,length-c);
            Bracket query(g.q,g.nq,q), context(g.c,g.nc,c);
            auto value = [&](const double *table) {
                return query.interpolate([&](int qi) {
                    return context.interpolate([&](int ci) {return table[qi*g.nc+ci];});
                });
            };
            bool idle=at-e.last_end>=500 && c==out[j].reused;
            double ms=value(idle ? g.idle : g.prefill);
            if (!(ms>0 && std::isfinite(ms))) throw std::runtime_error("invalid chunk latency");
            double overlap=std::max(0.,std::min(at+ms,cfg.stop)-std::max(at,cfg.start));
            if (overlap>0) {
                double work=g.linear*q+g.attention*(double(q)*c+q*(q+1)/2)+(c+q==length ? g.logits : 0.);
                usage.device+=overlap/ms*value(idle ? g.device_idle : g.device_prefill);
                usage.flops+=overlap/ms*work;
                e.busy+=overlap;
            }
            at+=ms; c+=q;
            usage.prefill_tokens+=q;
            ++usage.prefill_chunks;
        }
        events.emplace(at,index);
    }

public:
    Replay(const Input *x, Job *y, const Settings &params, const Grid &grid, int segments, const int *offsets, const Segment *path, Usage &meter)
        : bucketed(params.policy==Cache || params.policy==Length || params.policy==Isolated ||
                   params.policy==Sticky || params.policy==Multi || params.policy==PD),
          services(params.services), deadline(services,infinity),
          in(x), out(y), cfg(params), g(grid), cache(services*params.engines,segments,offsets,path,params.cache_tokens,meter), usage(meter), n(params.engines),
          engines(n*services), queues(n*services), ties(n), waiting(services) {}

    void run(int count) {
        int cursor = 0;
        auto next = [&]() { return cursor<count ? in[cursor].arrival : infinity; };
        double timer = infinity;
        while (cursor<count || !events.empty() || timer<infinity) {
            now = std::min(next(),events.empty() ? infinity : std::get<0>(events.top()));
            now = std::min(now,timer);
            bool retry[max_services] = {};
            while (!events.empty() && std::get<0>(events.top())==now) {
                auto [when,index] = events.top();
                events.pop();
                complete(index); retry[index/n] = true;
            }
            for (int s=0; s<services; ++s) if (retry[s] || deadline[s]<=now) drain(s);
            while (next()==now) {
                int j = cursor++;
                const auto &r = in[j];
                if (cfg.traffic==1 || cfg.traffic==2 || cfg.traffic==4 ||
                    cfg.traffic==5 || cfg.policy==Cache || cfg.policy==Multi)
                    cache.snapshot(engines.data(),j,r.input);
                int s = sel.service(r,cfg,engines.data(),queues.data(),now,usage);
                if (s<0 || s>=services) throw std::runtime_error("invalid service assignment");
                int bucket = bucketed ? sel.bucket(r,cfg,engines.data()+s*n,queues.data()+s*n,now,usage) : -1;
                if (bucketed && (bucket<0 || bucket>=n)) throw std::runtime_error("invalid engine bucket");
                out[j] = {-1,-1,-1,s,-1,bucket,0};
                queues[s*n+std::max(0,bucket)].push_back(j);
                ++waiting[s];
                drain(s);
            }
            // Same ordering as W1's scan of all idle engines, without a
            // global scan per completion on deployments with many engines.
            if (ready.size()>1) std::sort(ready.begin(),ready.end());
            timer = wakeup();
            if (timer<=now) throw std::runtime_error("scheduler timer stuck");
            for (int index : ready) launch(index);
            ready.clear();
        }
        for (auto &e : engines) {
            usage.busy += e.busy;
            if (e.running() || e.tokens || e.prefill_tokens)
                throw std::runtime_error("inconsistent drained engine");
        }
        for (int i=0; i<count; ++i)
            if (out[i].first<=out[i].prefill_start ||
                out[i].prefill_start<out[i].admitted || out[i].admitted<in[i].arrival)
                throw std::runtime_error("invalid job timestamps");
    }
};
}  // namespace


extern "C" int replay(int count, const Input *inputs, Job *jobs, const Settings *cfg,
                      const Grid *grid, int segments, const int *offsets, const Segment *path,
                      Usage *usage, char *error, int capacity) {
    try {
        if (cfg->services < 2 || cfg->services > max_services || cfg->engines < 1)
            throw std::invalid_argument("invalid replay topology");
        for (int j=0;j<count;++j) {
            const auto &r=inputs[j];
            if (!(r.arrival>=0 && r.arrival<cfg->stop) || (j && r.arrival<inputs[j-1].arrival)
                || r.input<=0 || r.input>grid->c[grid->nc-1] || offsets[j+1]<offsets[j]
                || !(r.tie>=0 && r.tie<1) || !(r.service_draw>=0 && r.service_draw<1)
                || !(r.bucket_draw>=0 && r.bucket_draw<1)) throw std::invalid_argument("bad replay input");
        }
        Replay(inputs,jobs,*cfg,*grid,segments,offsets,path,*usage).run(count);
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error,capacity,"%s",e.what());
        return -1;
    }
}
