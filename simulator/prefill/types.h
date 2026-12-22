#pragma once

// Shared prefill request, accounting and engine state.
#include <cstdint>
#include <deque>
#include <limits>

namespace prefill {

// Service roles use the positive bits of the length-routing mask.
constexpr int max_services = std::numeric_limits<int>::digits;
constexpr double infinity = std::numeric_limits<double>::infinity();
// The integer policy IDs cross the Python/C++ boundary. Keep the order
// synchronized with the routing and engine matrices used by W2.
enum ServicePolicy { Weighted, CacheAware, LengthAware, BinPack, Pure, Balanced, User, HRW };
enum EnginePolicy { Fixed, Dynamic, Cache, Length, Batch, Isolated, Sticky, TPS, Multi, PD };

// These structs mirror the native arrays and ctypes fields supplied by the caller.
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
struct Segment {
    int id, depth;
}; // end depth in 256-token blocks
constexpr int block = 256;

struct Engine {
    std::deque<int> prefills;
    int tokens = 0, prefill_tokens = 0;
    double last_end = -infinity, busy = 0;
    // Both placement decisions see the resident fraction at arrival.
    // Execution rechecks the cache after any queueing delay.
    double hit = 0;
    int running() const { return int(prefills.size()); }
};

using Queue = std::deque<int>;

} // namespace prefill
