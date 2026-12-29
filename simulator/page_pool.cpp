// Native inner loops for frontier_cache.PagePool. Input IDs are positive,
// dense and parent-specific. Index zero anchors a circular LRU list.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

struct Entry {
    uint32_t prev = 0, next = 0;
    uint16_t pins = 0;
    bool present = false;
};
struct Pool {
    std::vector<Entry> table;
    int idle = 0, resident = 0;
    explicit Pool(uint32_t n) : table(std::size_t(n) + 1) {}
    void remove(uint32_t key) {
        auto &e = table[key];
        table[e.prev].next = e.next;
        table[e.next].prev = e.prev;
        --idle;
    }
    void append(uint32_t key) {
        auto &e = table[key];
        e.prev = table[0].prev;
        e.next = 0;
        table[e.prev].next = key;
        table[0].prev = key;
        ++idle;
    }
};

extern "C" {
Pool *pool_new(uint32_t n) {
    try { return new Pool(n); }
    catch (...) { return nullptr; }
}
void pool_free(Pool *p) { delete p; }
int pool_idle(const Pool *p) { return p->idle; }
int pool_pinned_in(const Pool *p, const uint32_t *ids, int n) {
    int count = 0;
    for (int i = 0; i < n; ++i)
        if (ids[i] < p->table.size() && p->table[ids[i]].pins) ++count;
    return count;
}
int pool_peek(const Pool *p, const uint32_t *ids, int n, int scheduled) {
    int i = 0;
    while (i < n && ids[i] < p->table.size()) {
        const auto &e = p->table[ids[i]];
        if (!e.present && !(scheduled && e.pins)) break;
        ++i;
    }
    return i;
}
int pool_reserve(Pool *p, const uint32_t *ids, int n) {
    int missing = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t k = ids[i];
        if (!k || k > 16000000) return -1;
        if (k >= p->table.size()) {
            try { p->table.resize(std::max(std::size_t(k)+1, p->table.size()*2)); }
            catch (...) { return -1; }
        }
        auto &e = p->table[k];
        // Shared pages scheduled earlier in the same pass cost one allocation.
        if (e.pins == UINT16_MAX) return -1;
        if (!e.pins) {
            if (e.present) p->remove(k);
            else ++missing;
        }
        ++e.pins;
    }
    return missing;
}
int pool_publish(Pool *p, const uint32_t *ids, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t k = ids[i];
        if (!k || k >= p->table.size() || !p->table[k].pins) return -1;
        auto &e = p->table[k];
        if (!e.present) {
            e.present = true;
            ++p->resident;
        }
    }
    return p->resident;
}
int pool_release(Pool *p, const uint32_t *ids, int n) {
    for (int i = n-1; i >= 0; --i) {
        uint32_t k = ids[i];
        if (k >= p->table.size() || !p->table[k].pins) return -1;
        if (--p->table[k].pins == 0) p->append(k);
    }
    return 0;
}
int pool_evict(Pool *p, int n) {
    if (n > p->idle) return -1;
    for (int i=0; i<n; ++i) {
        uint32_t k = p->table[0].next;
        p->remove(k);
        p->table[k].present = false;
    }
    return p->resident -= n;
}
}
