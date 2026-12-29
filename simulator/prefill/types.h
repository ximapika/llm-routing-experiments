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
    int revised, estimated, reported;
    double report_ms, report_delay_ms, prefix_ttl_ms;
    const double *weights, *service_order;
    double service_hit_weight, prefill_bs_weight, engine_hit_weight, load_weight;
    int top_k_buckets, length_split;
    double length_z, length_a, length_b, length_c, length_d, extension_e, extension_f;
    int length_steal_after, batch_queue_size, dynamic_sorted;
    int pd_budget, pd_score_token_ref, pd_chunk_size, pd_min_sample, pd_max_sample;
    double pd_slo_a, pd_slo_b, pd_sample_ratio;
    int multi_prefill;
};
struct Grid {
    int nq, nc, nk, chunk, page;
    double linear, attention, logits;
    const int *q, *c, *kv;
    const double *prefill, *idle, *device_prefill, *device_idle, *step, *device_step;
    int (*predict)(int q, int c, int idle, double *wall, double *device);
    int (*predict_batch)(int count, const int *q, const int *c, int idle, double *wall, double *device);
};

struct Usage {
    double busy, device, flops;
    int fallback, random_bucket, batch_count, steals;
    int64_t prefill_chunks, prefill_tokens, evicted_blocks, peak_tokens;
    int service_n, service_predicted, service_false, engine_n, engine_predicted, engine_false, load_n;
    double service_hit_ae, engine_hit_ae, load_ae;
    int64_t prefill_steps, multi_prefill_steps, max_prefill_batch, peak_pinned_tokens;
    int64_t same_step_reused_tokens, same_step_hits;
};
struct Segment {
    int id, depth;
}; // end depth in 256-token blocks
constexpr int block = 256;

struct Engine {
    std::deque<int> prefills;
    int tokens = 0, prefill_tokens = 0;
    // A packed step finishes a FIFO prefix and can leave one partial head.
    int finishing = 0, partial_context = 0;
    double last_end = -infinity, busy = 0;
    // On a physical engine this is the resident fraction at arrival.
    // The separate selection view can instead hold a prefix prediction.
    double hit = 0;
    int running() const { return int(prefills.size()); }
};

using Queue = std::deque<int>;

} // namespace prefill
