#pragma once
#include <map>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include "common.hpp"
#include "distance.hpp"

namespace vf {

using Metadata = std::map<std::string, std::string>;
using Params = std::map<std::string, long>;

struct SearchParams {
    size_t ef = 64;          // HNSW: size of the candidate list
    size_t nprobe = 8;       // IVF: number of clusters scanned
    size_t rerank = 0;       // IVF-PQ: candidates re-scored with exact distances
    size_t probes = 4;       // LSH: buckets probed per table
    double prefilter = 0.10; // filtered search: exact scan if matches <= this fraction
};

struct Result { int64_t id; float distance; };

// Row storage shared by every index: vectors, external ids, tombstones, metadata.
struct VectorStore {
    size_t dim = 0;
    bool keep_raw = true;
    std::vector<float> data;  // rows * dim, empty when keep_raw is false
    std::vector<int64_t> ids;
    std::vector<uint8_t> deleted;
    std::vector<Metadata> meta;
    std::unordered_map<int64_t, uint32_t> slot_of;                    // live ids only
    std::unordered_map<std::string, std::vector<uint32_t>> postings;  // "key\x1fvalue" -> rows
    int64_t next_id = 0;

    const float* vec(uint32_t slot) const { return data.data() + size_t(slot) * dim; }
    static std::string term(const std::string& k, const std::string& v) { return k + '\x1f' + v; }

    void append(int64_t id, const float* v, const Metadata& m) {
        const auto slot = static_cast<uint32_t>(ids.size());
        ids.push_back(id);
        deleted.push_back(0);
        meta.push_back(m);
        slot_of[id] = slot;
        for (const auto& kv : m) postings[term(kv.first, kv.second)].push_back(slot);
        if (keep_raw) data.insert(data.end(), v, v + dim);
        next_id = std::max(next_id, id + 1);
    }
    bool matches(uint32_t slot, const Metadata& filter) const {
        for (const auto& kv : filter) {
            const auto it = meta[slot].find(kv.first);
            if (it == meta[slot].end() || it->second != kv.second) return false;
        }
        return true;
    }
    size_t bytes() const {
        size_t b = data.size() * sizeof(float) + ids.size() * (sizeof(int64_t) + 1);
        for (const auto& m : meta)
            for (const auto& kv : m) b += kv.first.size() + kv.second.size() + sizeof(uint32_t);
        return b;
    }
};

// Decides whether a row may appear in results (not deleted, passes the filter).
struct Accept {
    const VectorStore& store;
    const Metadata* filter;
    bool operator()(uint32_t slot) const {
        return !store.deleted[slot] && (!filter || store.matches(slot, *filter));
    }
};

// Base class: validation, ids, metadata, deletion, filtering, locking, persistence.
// Subclasses only implement the index structure itself.
// Concurrency: any number of searches may run together; writes are exclusive.
class Index {
public:
    Index(size_t dim, Metric metric, bool keep_raw = true) : metric_(metric) {
        if (dim == 0 || dim > 65536) throw std::invalid_argument("dim must be in [1, 65536]");
        store_.dim = dim;
        store_.keep_raw = keep_raw;
    }
    virtual ~Index() = default;

    virtual std::string kind() const = 0;
    virtual Params params() const { return {}; }

    size_t dim() const { return store_.dim; }
    Metric metric() const { return metric_; }
    size_t size() const { std::shared_lock<std::shared_mutex> g(mutex_); return store_.slot_of.size(); }
    int64_t next_id() const { std::shared_lock<std::shared_mutex> g(mutex_); return store_.next_id; }
    size_t memory_bytes() const {
        std::shared_lock<std::shared_mutex> g(mutex_);
        return store_.bytes() + index_bytes();
    }

    // All-or-nothing bulk insert: the batch is validated before anything changes.
    void add(const float* x, const int64_t* ids, size_t n, const std::vector<Metadata>& meta, int threads = 0) {
        std::unique_lock<std::shared_mutex> g(mutex_);
        if (!meta.empty() && meta.size() != n) throw std::invalid_argument("metadata length must match vectors");
        if (store_.ids.size() + n >= std::numeric_limits<uint32_t>::max()) throw std::length_error("index is full");
        std::unordered_set<int64_t> seen;
        for (size_t i = 0; i < n; ++i)
            if (ids[i] < 0 || store_.slot_of.count(ids[i]) || !seen.insert(ids[i]).second)
                throw std::invalid_argument("ids must be unique and non-negative: " + std::to_string(ids[i]));
        std::vector<float> batch(x, x + n * dim());
        for (float v : batch)
            if (!std::isfinite(v)) throw std::invalid_argument("vectors must not contain NaN or inf");
        if (metric_ == Metric::Cosine)
            for (size_t i = 0; i < n; ++i) normalize(&batch[i * dim()], dim());
        if (n == 0) return;
        const auto first = static_cast<uint32_t>(store_.ids.size());
        for (size_t i = 0; i < n; ++i)
            store_.append(ids[i], &batch[i * dim()], meta.empty() ? Metadata{} : meta[i]);
        insert(first, n, batch.data(), threads);
    }

    // Tombstones the row; compact() reclaims the space.
    bool remove(int64_t id) {
        std::unique_lock<std::shared_mutex> g(mutex_);
        const auto it = store_.slot_of.find(id);
        if (it == store_.slot_of.end()) return false;
        const uint32_t slot = it->second;
        store_.deleted[slot] = 1;
        store_.slot_of.erase(it);
        erase(slot);
        return true;
    }

    // Rebuilds the index from live rows only.
    void compact(int threads = 0) {
        std::unique_lock<std::shared_mutex> g(mutex_);
        if (!store_.keep_raw) throw std::logic_error("compact() needs raw vectors (keep_raw=1)");
        VectorStore old = std::move(store_);
        store_ = VectorStore{};
        store_.dim = old.dim;
        store_.next_id = old.next_id;
        reset();
        std::vector<float> batch;
        for (uint32_t s = 0; s < old.ids.size(); ++s)
            if (!old.deleted[s]) {
                store_.append(old.ids[s], old.vec(s), old.meta[s]);
                batch.insert(batch.end(), old.vec(s), old.vec(s) + old.dim);
            }
        if (!store_.ids.empty()) insert(0, store_.ids.size(), batch.data(), threads);
    }

    std::vector<Result> search(const float* query, size_t k, const SearchParams& p,
                               const Metadata& filter = {}) const {
        std::shared_lock<std::shared_mutex> g(mutex_);
        if (k == 0 || store_.slot_of.empty()) return {};
        const std::vector<float> q = prepare(query);
        const Accept accept{store_, filter.empty() ? nullptr : &filter};
        std::vector<Neighbor> found;
        const std::vector<uint32_t>* rows = filter.empty() ? nullptr : rarest_posting(filter);
        if (!filter.empty() && !rows) return {};
        // Selective filters starve graph/cluster traversal, so scan the matching rows exactly.
        if (rows && store_.keep_raw && rows->size() <= p.prefilter * store_.ids.size()) {
            TopK top(k);
            for (uint32_t s : *rows)
                if (accept(s)) top.push(distance(metric_, q.data(), store_.vec(s), dim()), s);
            found = top.sorted();
        } else {
            found = search_impl(q.data(), k, p, accept);
        }
        std::vector<Result> out;
        for (const auto& n : found) out.push_back({store_.ids[n.slot], n.dist});
        return out;
    }

    void save_state(Writer& w) const {
        std::shared_lock<std::shared_mutex> g(mutex_);
        w.pod<uint64_t>(store_.ids.size());
        w.pod(store_.next_id);
        w.vec(store_.data);
        w.vec(store_.ids);
        w.vec(store_.deleted);
        for (const auto& m : store_.meta) {
            w.pod<uint64_t>(m.size());
            for (const auto& kv : m) { w.str(kv.first); w.str(kv.second); }
        }
        write_index(w);
    }

    void load_state(Reader& r) {
        std::unique_lock<std::shared_mutex> g(mutex_);
        const auto rows = r.count(sizeof(int64_t));
        const auto next_id = r.pod<int64_t>();
        const auto data = r.vec<float>();
        const auto ids = r.vec<int64_t>();
        const auto deleted = r.vec<uint8_t>();
        if (ids.size() != rows || deleted.size() != rows || data.size() != (store_.keep_raw ? rows * dim() : 0))
            throw std::runtime_error("corrupt index file: store sizes disagree");
        for (size_t s = 0; s < rows; ++s) {
            Metadata m;
            for (auto n = r.count(16); n > 0; --n) { auto k = r.str(); m[k] = r.str(); }
            store_.append(ids[s], store_.keep_raw ? &data[s * dim()] : nullptr, m);
            if (deleted[s]) { store_.deleted[s] = 1; store_.slot_of.erase(ids[s]); }
        }
        store_.next_id = next_id;
        read_index(r);
    }

protected:
    virtual void insert(uint32_t first, size_t n, const float* x, int threads) = 0;
    virtual std::vector<Neighbor> search_impl(const float* q, size_t k, const SearchParams& p,
                                              const Accept& accept) const = 0;
    virtual void erase(uint32_t) {}
    virtual void reset() {}
    virtual size_t index_bytes() const { return 0; }
    virtual void write_index(Writer&) const {}
    virtual void read_index(Reader&) {}

    std::vector<float> prepare(const float* query) const {
        std::vector<float> q(query, query + dim());
        for (float v : q)
            if (!std::isfinite(v)) throw std::invalid_argument("query must not contain NaN or inf");
        if (metric_ == Metric::Cosine) normalize(q.data(), dim());
        return q;
    }

    VectorStore store_;
    Metric metric_;
    mutable std::shared_mutex mutex_;

private:
    // Shortest posting list among the filter terms; nullptr if some term matches nothing.
    const std::vector<uint32_t>* rarest_posting(const Metadata& filter) const {
        const std::vector<uint32_t>* best = nullptr;
        for (const auto& kv : filter) {
            const auto it = store_.postings.find(VectorStore::term(kv.first, kv.second));
            if (it == store_.postings.end()) return nullptr;
            if (!best || it->second.size() < best->size()) best = &it->second;
        }
        return best;
    }
};

// Exact O(N*D) baseline.
class FlatIndex : public Index {
public:
    using Index::Index;
    std::string kind() const override { return "flat"; }
protected:
    void insert(uint32_t, size_t, const float*, int) override {}
    std::vector<Neighbor> search_impl(const float* q, size_t k, const SearchParams&,
                                      const Accept& accept) const override {
        TopK top(k);
        for (uint32_t s = 0; s < store_.ids.size(); ++s)
            if (accept(s)) top.push(distance(metric_, q, store_.vec(s), dim()), s);
        return top.sorted();
    }
};

}  // namespace vf
