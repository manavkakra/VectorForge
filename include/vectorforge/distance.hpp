#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define VF_AVX2 1
#include <immintrin.h>
#endif

namespace vf {

// Keep existing values stable for indexes saved with earlier versions.
enum class Metric : uint8_t { L2 = 0, Cosine = 1, Dot = 2, Euclidean = 3 };

// Runtime switch for comparing SIMD and scalar distance kernels.
inline bool& simd_enabled() { static bool on = true; return on; }

inline float l2_scalar(const float* a, const float* b, size_t d) {
    float s = 0;
    for (size_t i = 0; i < d; ++i) { const float x = a[i] - b[i]; s += x * x; }
    return s;
}
inline float dot_scalar(const float* a, const float* b, size_t d) {
    float s = 0;
    for (size_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}

#ifdef VF_AVX2
inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
// Two accumulators hide the FMA latency; the tail is handled by the scalar loop.
inline float l2_avx2(const float* a, const float* b, size_t d) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        const __m256 x = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 y = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s0 = _mm256_fmadd_ps(x, x, s0);
        s1 = _mm256_fmadd_ps(y, y, s1);
    }
    if (i + 8 <= d) {  // PQ sub-vectors are often only 8 wide
        const __m256 x = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(x, x, s0);
        i += 8;
    }
    return hsum(_mm256_add_ps(s0, s1)) + l2_scalar(a + i, b + i, d - i);
}
inline float dot_avx2(const float* a, const float* b, size_t d) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    if (i + 8 <= d) { s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0); i += 8; }
    return hsum(_mm256_add_ps(s0, s1)) + dot_scalar(a + i, b + i, d - i);
}
#endif

inline float l2_sq(const float* a, const float* b, size_t d) {
#ifdef VF_AVX2
    if (simd_enabled()) return l2_avx2(a, b, d);
#endif
    return l2_scalar(a, b, d);
}
// True Euclidean distance. L2 ranking can use l2_sq to avoid the square root.
inline float euclidean_distance(const float* a, const float* b, size_t d) {
    return std::sqrt(l2_sq(a, b, d));
}
inline float dot(const float* a, const float* b, size_t d) {
#ifdef VF_AVX2
    if (simd_enabled()) return dot_avx2(a, b, d);
#endif
    return dot_scalar(a, b, d);
}
inline void normalize(float* v, size_t d) {
    const float n = std::sqrt(dot(v, v, d));
    if (n > 0) for (size_t i = 0; i < d; ++i) v[i] /= n;
}
inline float cosine_similarity(const float* a, const float* b, size_t d) {
    const float n = std::sqrt(dot(a, a, d) * dot(b, b, d));
    return n > 0 ? dot(a, b, d) / n : 0.0f;
}
// Internal ranking distance. Cosine assumes both inputs are already unit length.
inline float distance(Metric m, const float* a, const float* b, size_t d) {
    switch (m) {
        case Metric::L2: return l2_sq(a, b, d);
        case Metric::Cosine: return 1.0f - dot(a, b, d);
        case Metric::Euclidean: return euclidean_distance(a, b, d);
        default: return -dot(a, b, d);
    }
}

}
