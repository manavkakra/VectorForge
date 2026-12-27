#pragma once
// Random-hyperplane LSH (Charikar, 2002) with multi-probe querying.
#include <cmath>
#include <random>
#include "index.hpp"

namespace vf {

class LSHIndex : public Index {
public:
    LSHIndex(size_t dim, Metric metric, size_t tables = 16, size_t bits = 12, uint64_t seed = 42)
        : Index(dim, metric), tables_(tables), bits_(bits), seed_(seed) {
        if (!tables || tables > 256 || !bits || bits > 30) throw std::invalid_argument("bad tables/bits");
    }
    std::string kind() const override { return "lsh"; }
    Params params() const override { return {{"tables", long(tables_)}, {"bits", long(bits_)}, {"seed", long(seed_)}}; }

protected:
    void insert(uint32_t first, size_t n, const float* x, int) override {
        if (planes_.empty()) {
            std::mt19937_64 rng(seed_);
            std::normal_distribution<float> gauss;
            planes_.resize(tables_ * bits_ * dim());
            for (auto& v : planes_) v = gauss(rng);
            // Centre the hyperplanes on the data so L2 datasets split evenly too.
            mean_.assign(dim(), 0.f);
            for (size_t i = 0; i < n * dim(); ++i) mean_[i % dim()] += x[i] / float(n);
            buckets_.resize(tables_);
        }
        std::vector<float> margin(bits_);
        for (size_t i = 0; i < n; ++i)
            for (size_t t = 0; t < tables_; ++t)
                buckets_[t][hash(x + i * dim(), t, margin)].push_back(uint32_t(first + i));
    }

    std::vector<Neighbor> search_impl(const float* q, size_t k, const SearchParams& p,
                                      const Accept& accept) const override {
        TopK top(k);
        std::vector<uint8_t> seen(store_.ids.size(), 0);
        std::vector<float> margin(bits_);
        for (size_t t = 0; t < tables_; ++t) {
            const uint32_t key = hash(q, t, margin);
            // Probe the home bucket, then flip the least certain bits one at a time.
            std::vector<std::pair<float, uint32_t>> flips;
            for (size_t b = 0; b < bits_; ++b) flips.push_back({std::fabs(margin[b]), key ^ (1u << b)});
            std::sort(flips.begin(), flips.end());
            const size_t probes = std::max<size_t>(1, std::min(p.probes, bits_ + 1));
            for (size_t i = 0; i < probes; ++i) {
                const auto it = buckets_[t].find(i == 0 ? key : flips[i - 1].second);
                if (it == buckets_[t].end()) continue;
                for (uint32_t s : it->second)
                    if (!seen[s]) {
                        seen[s] = 1;
                        if (accept(s)) top.push(distance(metric_, q, store_.vec(s), dim()), s);
                    }
            }
        }
        return top.sorted();
    }

    void reset() override { planes_.clear(); mean_.clear(); buckets_.clear(); }
    size_t index_bytes() const override {
        size_t b = (planes_.size() + mean_.size()) * sizeof(float);
        for (const auto& t : buckets_)
            for (const auto& kv : t) b += sizeof(kv) + kv.second.size() * sizeof(uint32_t);
        return b;
    }
    void write_index(Writer& w) const override {
        w.vec(planes_); w.vec(mean_); w.pod<uint64_t>(buckets_.size());
        for (const auto& t : buckets_) {
            w.pod<uint64_t>(t.size());
            for (const auto& kv : t) { w.pod(kv.first); w.vec(kv.second); }
        }
    }
    void read_index(Reader& r) override {
        planes_ = r.vec<float>(); mean_ = r.vec<float>();
        buckets_.resize(r.count(8));
        for (auto& t : buckets_)
            for (auto n = r.count(12); n > 0; --n) { const auto key = r.pod<uint32_t>(); t[key] = r.vec<uint32_t>(); }
    }

private:
    uint32_t hash(const float* v, size_t t, std::vector<float>& margin) const {
        uint32_t key = 0;
        for (size_t b = 0; b < bits_; ++b) {
            const float* plane = &planes_[(t * bits_ + b) * dim()];
            margin[b] = dot(v, plane, dim()) - dot(mean_.data(), plane, dim());
            if (margin[b] > 0) key |= 1u << b;
        }
        return key;
    }
    size_t tables_, bits_;
    uint64_t seed_;
    std::vector<float> planes_, mean_;
    std::vector<std::unordered_map<uint32_t, std::vector<uint32_t>>> buckets_;
};

}  // namespace vf
