#pragma once
// Inverted file index, optionally with Product Quantization (Jegou et al., 2011).
#include <cmath>
#include "index.hpp"
#include "kmeans.hpp"

namespace vf {

class IVFIndex : public Index {
public:
    // m == 0 gives IVF-Flat; m > 0 stores m one-byte PQ codes per vector (IVF-PQ).
    IVFIndex(size_t dim, Metric metric, size_t nlist = 0, size_t m = 0, bool keep_raw = true, uint64_t seed = 42)
        : Index(dim, metric, m == 0 || keep_raw), nlist_(nlist), m_(m), seed_(seed) {
        if (m_ && dim % m_) throw std::invalid_argument("dim must be divisible by m");
    }
    std::string kind() const override { return m_ ? "ivfpq" : "ivf"; }
    Params params() const override {
        return {{"nlist", long(nlist_)}, {"m", long(m_)}, {"keep_raw", store_.keep_raw}, {"seed", long(seed_)}};
    }

protected:
    void insert(uint32_t first, size_t n, const float* x, int threads) override {
        if (centroids_.empty()) train(x, n, threads);  // the first batch is the training set
        const size_t lists = centroids_.size() / dim();
        std::vector<uint32_t> owner(n);
        std::vector<uint8_t> codes(n * m_);
        parallel_for(n, threads, [&](size_t i) {
            owner[i] = nearest_centroid(x + i * dim(), centroids_, dim());
            if (m_) encode(x + i * dim(), &centroids_[owner[i] * dim()], &codes[i * m_]);
        });
        lists_.resize(lists);
        codes_.resize(lists);
        list_of_.resize(first + n);
        for (size_t i = 0; i < n; ++i) {
            list_of_[first + i] = owner[i];
            lists_[owner[i]].push_back(uint32_t(first + i));
            codes_[owner[i]].insert(codes_[owner[i]].end(), codes.begin() + i * m_, codes.begin() + (i + 1) * m_);
        }
    }

    void erase(uint32_t slot) override {  // swap-remove keeps lists dense
        auto& list = lists_[list_of_[slot]];
        auto& codes = codes_[list_of_[slot]];
        const size_t pos = std::find(list.begin(), list.end(), slot) - list.begin();
        if (pos == list.size()) return;
        list[pos] = list.back();
        list.pop_back();
        if (m_) {
            std::copy(codes.end() - m_, codes.end(), codes.begin() + pos * m_);
            codes.resize(codes.size() - m_);
        }
    }

    std::vector<Neighbor> search_impl(const float* q, size_t k, const SearchParams& p,
                                      const Accept& accept) const override {
        const size_t lists = lists_.size();
        std::vector<Neighbor> order(lists);
        const Metric coarse = metric_ == Metric::Dot ? Metric::Dot : Metric::L2;
        for (size_t j = 0; j < lists; ++j)
            order[j] = {distance(coarse, q, &centroids_[j * dim()], dim()), uint32_t(j)};
        const size_t probe = std::max<size_t>(1, std::min(p.nprobe, lists));
        std::partial_sort(order.begin(), order.begin() + probe, order.end());

        const bool rerank = m_ && p.rerank && store_.keep_raw;
        TopK top(rerank ? std::max(k, p.rerank) : k);
        std::vector<float> table(m_ * ksub_), residual(dim());
        if (m_ && metric_ == Metric::Dot) build_table(q, true, table);
        for (size_t r = 0; r < probe; ++r) {
            const uint32_t j = order[r].slot;
            const float* c = &centroids_[j * dim()];
            float offset = 0;
            if (m_ && metric_ == Metric::Dot) offset = -dot(q, c, dim());
            else if (m_) {  // L2 tables depend on the residual, so one per probed list
                for (size_t d = 0; d < dim(); ++d) residual[d] = q[d] - c[d];
                build_table(residual.data(), false, table);
            }
            for (size_t i = 0; i < lists_[j].size(); ++i) {
                const uint32_t s = lists_[j][i];
                if (!accept(s)) continue;
                float d;
                if (!m_) d = distance(metric_, q, store_.vec(s), dim());
                else {  // asymmetric distance: m table lookups
                    const uint8_t* code = &codes_[j][i * m_];
                    d = offset;
                    for (size_t sub = 0; sub < m_; ++sub) d += table[sub * ksub_ + code[sub]];
                    // unit vectors: cosine distance = squared L2 / 2
                    if (metric_ == Metric::Cosine) d *= 0.5f;
                }
                top.push(d, s);
            }
        }
        auto found = top.sorted();
        if (rerank) {
            for (auto& n : found) n.dist = distance(metric_, q, store_.vec(n.slot), dim());
            std::sort(found.begin(), found.end());
        }
        if (found.size() > k) found.resize(k);
        return found;
    }

    void reset() override {
        centroids_.clear(); codebooks_.clear(); lists_.clear(); codes_.clear(); list_of_.clear();
    }
    size_t index_bytes() const override {
        size_t b = (centroids_.size() + codebooks_.size()) * sizeof(float) + list_of_.size() * sizeof(uint32_t);
        for (size_t j = 0; j < lists_.size(); ++j) b += lists_[j].size() * sizeof(uint32_t) + codes_[j].size();
        return b;
    }
    void write_index(Writer& w) const override {
        w.pod<uint64_t>(ksub_); w.vec(centroids_); w.vec(codebooks_); w.vec(list_of_);
        w.pod<uint64_t>(lists_.size());
        for (size_t j = 0; j < lists_.size(); ++j) { w.vec(lists_[j]); w.vec(codes_[j]); }
    }
    void read_index(Reader& r) override {
        ksub_ = r.pod<uint64_t>();
        centroids_ = r.vec<float>(); codebooks_ = r.vec<float>(); list_of_ = r.vec<uint32_t>();
        const auto lists = r.count(16);
        lists_.resize(lists); codes_.resize(lists);
        for (size_t j = 0; j < lists; ++j) { lists_[j] = r.vec<uint32_t>(); codes_[j] = r.vec<uint8_t>(); }
    }

private:
    void train(const float* x, size_t n, int threads) {
        size_t lists = nlist_ ? nlist_ : std::max<size_t>(1, size_t(std::sqrt(double(n))));
        centroids_ = kmeans(x, n, dim(), lists, 10, seed_, threads, metric_ == Metric::Cosine);
        if (!m_) return;
        // Codebooks are learnt on residuals (vector minus its coarse centroid).
        const size_t sample = std::min<size_t>(n, 20000), dsub = dim() / m_;
        ksub_ = std::min<size_t>(256, sample);
        std::vector<float> res(sample * dim());
        for (size_t i = 0; i < sample; ++i) {
            const float* v = x + (i * (n / sample)) * dim();
            const float* c = &centroids_[nearest_centroid(v, centroids_, dim()) * dim()];
            for (size_t d = 0; d < dim(); ++d) res[i * dim() + d] = v[d] - c[d];
        }
        codebooks_.clear();
        std::vector<float> part(sample * dsub);
        for (size_t sub = 0; sub < m_; ++sub) {
            for (size_t i = 0; i < sample; ++i) std::copy_n(&res[i * dim() + sub * dsub], dsub, &part[i * dsub]);
            const auto cb = kmeans(part.data(), sample, dsub, ksub_, 10, seed_ + sub + 1, threads, false);
            codebooks_.insert(codebooks_.end(), cb.begin(), cb.end());
        }
    }
    void encode(const float* v, const float* c, uint8_t* code) const {
        const size_t dsub = dim() / m_;
        std::vector<float> res(dim());
        for (size_t d = 0; d < dim(); ++d) res[d] = v[d] - c[d];
        for (size_t sub = 0; sub < m_; ++sub) {
            float best = std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < ksub_; ++j) {
                const float d = l2_sq(&res[sub * dsub], &codebooks_[(sub * ksub_ + j) * dsub], dsub);
                if (d < best) { best = d; code[sub] = uint8_t(j); }
            }
        }
    }
    void build_table(const float* q, bool use_dot, std::vector<float>& table) const {
        const size_t dsub = dim() / m_;
        for (size_t sub = 0; sub < m_; ++sub)
            for (size_t j = 0; j < ksub_; ++j) {
                const float* cb = &codebooks_[(sub * ksub_ + j) * dsub];
                table[sub * ksub_ + j] = use_dot ? -dot(q + sub * dsub, cb, dsub) : l2_sq(q + sub * dsub, cb, dsub);
            }
    }

    size_t nlist_, m_, ksub_ = 0;
    uint64_t seed_;
    std::vector<float> centroids_, codebooks_;
    std::vector<std::vector<uint32_t>> lists_;
    std::vector<std::vector<uint8_t>> codes_;  // parallel to lists_
    std::vector<uint32_t> list_of_;
};

}  // namespace vf
