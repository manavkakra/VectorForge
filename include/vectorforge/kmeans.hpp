#pragma once
// k-means++ seeding followed by Lloyd iterations, trained on a sample.
#include <numeric>
#include <random>
#include "common.hpp"
#include "distance.hpp"

namespace vf {

inline uint32_t nearest_centroid(const float* v, const std::vector<float>& c, size_t dim) {
    uint32_t best = 0;
    float best_d = std::numeric_limits<float>::infinity();
    for (size_t j = 0; j * dim < c.size(); ++j) {
        const float d = l2_sq(v, &c[j * dim], dim);
        if (d < best_d) { best_d = d; best = uint32_t(j); }
    }
    return best;
}

// Returns k' * dim centroids with k' = min(k, n). `spherical` keeps them unit length (cosine).
inline std::vector<float> kmeans(const float* x, size_t n, size_t dim, size_t k, int iters,
                                 uint64_t seed, int threads, bool spherical) {
    k = std::min(k, n);
    std::mt19937_64 rng(seed);
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    const size_t m = std::min(n, std::max<size_t>(k * 64, 10000));  // training sample
    auto point = [&](size_t i) { return x + order[i] * dim; };

    std::vector<float> c(point(0), point(0) + dim);
    std::vector<float> d2(m, std::numeric_limits<float>::infinity());
    for (size_t j = 1; j < k; ++j) {  // k-means++: sample proportionally to squared distance
        double sum = 0;
        for (size_t i = 0; i < m; ++i) {
            d2[i] = std::min(d2[i], l2_sq(point(i), &c[(j - 1) * dim], dim));
            sum += d2[i];
        }
        double target = std::uniform_real_distribution<double>(0, sum)(rng);
        size_t pick = 0;
        while (pick + 1 < m && (target -= d2[pick]) > 0) ++pick;
        c.insert(c.end(), point(pick), point(pick) + dim);
    }

    std::vector<uint32_t> assign(m);
    for (int it = 0; it < iters; ++it) {
        parallel_for(m, threads, [&](size_t i) { assign[i] = nearest_centroid(point(i), c, dim); });
        std::vector<double> sum(k * dim, 0.0);
        std::vector<size_t> count(k, 0);
        for (size_t i = 0; i < m; ++i) {
            ++count[assign[i]];
            for (size_t d = 0; d < dim; ++d) sum[assign[i] * dim + d] += point(i)[d];
        }
        for (size_t j = 0; j < k; ++j) {
            if (count[j] == 0) {  // revive an empty cluster with a random point
                std::copy_n(point(rng() % m), dim, &c[j * dim]);
                continue;
            }
            for (size_t d = 0; d < dim; ++d) c[j * dim + d] = float(sum[j * dim + d] / count[j]);
            if (spherical) normalize(&c[j * dim], dim);
        }
    }
    return c;
}

}  // namespace vf
