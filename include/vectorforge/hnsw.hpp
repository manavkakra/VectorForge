#pragma once
// Hierarchical Navigable Small World graph (Malkov & Yashunin, arXiv:1603.09320).
#include <array>
#include <random>
#include "index.hpp"

namespace vf {

struct TraceStep { int layer; int64_t from, to; float distance; };

class HNSWIndex : public Index {
public:
    HNSWIndex(size_t dim, Metric metric, size_t M = 16, size_t ef_construction = 200,
              bool heuristic = true, uint64_t seed = 42)
        : Index(dim, metric), M_(M), M0_(2 * M), efc_(ef_construction), heuristic_(heuristic),
          seed_(seed), rng_(seed) {
        if (M < 2 || M > 256) throw std::invalid_argument("M must be in [2, 256]");
        if (efc_ < M) efc_ = M;
    }
    std::string kind() const override { return "hnsw"; }
    Params params() const override {
        return {{"M", long(M_)}, {"ef_construction", long(efc_)}, {"heuristic", heuristic_}, {"seed", long(seed_)}};
    }

    // Records every edge followed while answering one query (used by the visualiser).
    std::vector<TraceStep> trace(const float* query, size_t ef) const {
        std::shared_lock<std::shared_mutex> g(mutex_);
        std::vector<TraceStep> steps;
        if (max_level_ < 0) return steps;
        const auto q = prepare(query);
        uint32_t ep = entry_;
        for (int l = max_level_; l > 0; --l) ep = greedy(q.data(), ep, l, false, &steps);
        search_layer(q.data(), ep, ef, 0, Accept{store_, nullptr}, false, &steps);
        return steps;
    }

    // Edges of every layer, as (layer, id_a, id_b).
    std::vector<TraceStep> edges() const {
        std::shared_lock<std::shared_mutex> g(mutex_);
        std::vector<TraceStep> out;
        for (uint32_t s = 0; s < level_.size(); ++s)
            for (int l = 0; l <= level_[s]; ++l) {
                const uint32_t* list = links(s, l);
                for (uint32_t i = 1; i <= list[0]; ++i)
                    out.push_back({l, store_.ids[s], store_.ids[list[i]], 0.f});
            }
        return out;
    }

protected:
    void insert(uint32_t first, size_t n, const float*, int threads) override {
        const size_t total = first + n;
        links0_.resize(total * (M0_ + 1), 0);
        upper_.resize(total);
        level_.resize(total, 0);
        // Levels are drawn sequentially (geometric distribution) so they are reproducible.
        std::uniform_real_distribution<double> uni(std::numeric_limits<double>::min(), 1.0);
        const double mult = 1.0 / std::log(double(M_));
        for (size_t s = first; s < total; ++s) {
            level_[s] = static_cast<uint8_t>(std::min(31.0, -std::log(uni(rng_)) * mult));
            upper_[s].assign(level_[s] * (M_ + 1), 0);
        }
        size_t start = first;
        if (max_level_ < 0) { entry_ = first; max_level_ = level_[first]; ++start; }
        parallel_for(total - start, threads, [&](size_t i) { insert_one(uint32_t(start + i)); });
    }

    std::vector<Neighbor> search_impl(const float* q, size_t k, const SearchParams& p,
                                      const Accept& accept) const override {
        if (max_level_ < 0) return {};
        uint32_t ep = entry_;
        for (int l = max_level_; l > 0; --l) ep = greedy(q, ep, l, false, nullptr);
        auto found = search_layer(q, ep, std::max(p.ef, k), 0, accept, false, nullptr);
        if (found.size() > k) found.resize(k);
        return found;
    }

    void reset() override {
        links0_.clear(); upper_.clear(); level_.clear();
        max_level_ = -1; entry_ = 0; rng_.seed(seed_);
    }
    size_t index_bytes() const override {
        size_t b = links0_.size() * sizeof(uint32_t) + level_.size();
        for (const auto& u : upper_) b += u.size() * sizeof(uint32_t) + sizeof(u);
        return b;
    }
    void write_index(Writer& w) const override {
        w.pod(entry_); w.pod(max_level_); w.vec(links0_); w.vec(level_);
        for (const auto& u : upper_) w.vec(u);
    }
    void read_index(Reader& r) override {
        entry_ = r.pod<uint32_t>(); max_level_ = r.pod<int>();
        links0_ = r.vec<uint32_t>(); level_ = r.vec<uint8_t>();
        const size_t n = store_.ids.size();
        if (level_.size() != n || links0_.size() != n * (M0_ + 1) || (n && entry_ >= n))
            throw std::runtime_error("corrupt index file: graph sizes disagree");
        upper_.resize(n);
        for (auto& u : upper_) u = r.vec<uint32_t>();
        rng_.seed(seed_);
        rng_.discard(n);  // one draw per row, so load-then-add equals one continuous build
    }

private:
    const uint32_t* links(uint32_t s, int layer) const {
        return layer == 0 ? &links0_[size_t(s) * (M0_ + 1)] : &upper_[s][(layer - 1) * (M_ + 1)];
    }
    uint32_t* links(uint32_t s, int layer) {
        return const_cast<uint32_t*>(static_cast<const HNSWIndex*>(this)->links(s, layer));
    }
    std::mutex& lock_of(uint32_t s) const { return locks_[s % locks_.size()]; }
    float dist_to(const float* q, uint32_t s) const { return distance(metric_, q, store_.vec(s), dim()); }

    // Copies a neighbour list; `locked` is needed only while other threads are inserting.
    void neighbours(uint32_t s, int layer, bool locked, std::vector<uint32_t>& out) const {
        std::unique_lock<std::mutex> g(lock_of(s), std::defer_lock);
        if (locked) g.lock();
        const uint32_t* list = links(s, layer);
        out.assign(list + 1, list + 1 + list[0]);
    }

    // ef = 1 descent through an upper layer.
    uint32_t greedy(const float* q, uint32_t cur, int layer, bool locked, std::vector<TraceStep>* tr) const {
        float best = dist_to(q, cur);
        std::vector<uint32_t> nbrs;
        for (bool moved = true; moved;) {
            moved = false;
            neighbours(cur, layer, locked, nbrs);
            const uint32_t from = cur;
            for (uint32_t nb : nbrs) {
                const float d = dist_to(q, nb);
                if (tr) tr->push_back({layer, store_.ids[from], store_.ids[nb], d});
                if (d < best) { best = d; cur = nb; moved = true; }
            }
        }
        return cur;
    }

    // Best-first search. Rejected (deleted/filtered) rows are still traversed, only not returned.
    std::vector<Neighbor> search_layer(const float* q, uint32_t ep, size_t ef, int layer, const Accept& accept,
                                       bool locked, std::vector<TraceStep>* tr) const {
        thread_local std::vector<uint32_t> seen;  // epoch stamps avoid clearing per query
        thread_local uint32_t epoch = 0;
        if (seen.size() < level_.size()) seen.resize(level_.size(), 0);
        if (++epoch == 0) { std::fill(seen.begin(), seen.end(), 0); epoch = 1; }

        std::priority_queue<Neighbor, std::vector<Neighbor>, std::greater<Neighbor>> frontier;
        TopK results(ef);
        const float d0 = dist_to(q, ep);
        frontier.push({d0, ep});
        seen[ep] = epoch;
        if (accept(ep)) results.push(d0, ep);
        std::vector<uint32_t> nbrs;
        while (!frontier.empty()) {
            const Neighbor c = frontier.top();
            if (results.full() && c.dist > results.worst()) break;
            frontier.pop();
            neighbours(c.slot, layer, locked, nbrs);
            for (uint32_t nb : nbrs) {
                if (seen[nb] == epoch) continue;
                seen[nb] = epoch;
                const float d = dist_to(q, nb);
                if (tr) tr->push_back({layer, store_.ids[c.slot], store_.ids[nb], d});
                if (!results.full() || d < results.worst()) {
                    frontier.push({d, nb});
                    if (accept(nb)) results.push(d, nb);
                }
            }
        }
        return results.sorted();
    }

    // Algorithm 4: keep a candidate only if it is closer to the base point than to every
    // neighbour already chosen, so edges point in different directions.
    std::vector<uint32_t> select(const std::vector<Neighbor>& sorted, size_t m) const {
        std::vector<uint32_t> out;
        for (const auto& c : sorted) {
            if (out.size() >= m) break;
            bool keep = true;
            if (heuristic_)
                for (uint32_t s : out)
                    if (distance(metric_, store_.vec(c.slot), store_.vec(s), dim()) < c.dist) { keep = false; break; }
            if (keep) out.push_back(c.slot);
        }
        return out;
    }

    void add_link(uint32_t from, uint32_t to, int layer) {
        std::lock_guard<std::mutex> g(lock_of(from));
        uint32_t* list = links(from, layer);
        const size_t cap = layer == 0 ? M0_ : M_;
        for (uint32_t i = 1; i <= list[0]; ++i)
            if (list[i] == to) return;
        if (list[0] < cap) { list[++list[0]] = to; return; }
        std::vector<Neighbor> cands{{dist_to(store_.vec(from), to), to}};
        for (uint32_t i = 1; i <= list[0]; ++i) cands.push_back({dist_to(store_.vec(from), list[i]), list[i]});
        std::sort(cands.begin(), cands.end());
        const auto kept = select(cands, cap);
        list[0] = uint32_t(kept.size());
        std::copy(kept.begin(), kept.end(), list + 1);
    }

    void insert_one(uint32_t slot) {
        const float* q = store_.vec(slot);
        const int level = level_[slot];
        std::unique_lock<std::mutex> top_lock(entry_lock_);
        uint32_t ep = entry_;
        const int top = max_level_;
        if (level <= top) top_lock.unlock();  // only a new top level needs exclusivity
        for (int l = top; l > level; --l) ep = greedy(q, ep, l, true, nullptr);
        const Accept any{store_, nullptr};
        for (int l = std::min(level, top); l >= 0; --l) {
            auto found = search_layer(q, ep, efc_, l, any, true, nullptr);
            found.erase(std::remove_if(found.begin(), found.end(),
                                       [&](const Neighbor& n) { return n.slot == slot; }), found.end());
            for (uint32_t nb : select(found, M_)) { add_link(slot, nb, l); add_link(nb, slot, l); }
            if (!found.empty()) ep = found.front().slot;
        }
        if (level > top) { entry_ = slot; max_level_ = level; }
    }

    size_t M_, M0_, efc_;
    bool heuristic_;
    uint64_t seed_;
    std::mt19937_64 rng_;
    std::vector<uint32_t> links0_;             // rows * (M0+1): count, then neighbours
    std::vector<std::vector<uint32_t>> upper_; // per row: level * (M+1)
    std::vector<uint8_t> level_;
    uint32_t entry_ = 0;
    int max_level_ = -1;
    mutable std::array<std::mutex, 4096> locks_;  // striped; never hold two at once
    std::mutex entry_lock_;
};

}  // namespace vf
