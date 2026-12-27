#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace vf {

struct Neighbor {
    float dist;      // smaller is always better
    uint32_t slot;   // internal row number
    bool operator<(const Neighbor& o) const { return dist < o.dist || (dist == o.dist && slot < o.slot); }
    bool operator>(const Neighbor& o) const { return o < *this; }
};

// Keeps the k smallest neighbours seen (max-heap, worst on top): O(log k) per push.
class TopK {
public:
    explicit TopK(size_t k) : k_(k) {}
    bool full() const { return heap_.size() >= k_; }
    float worst() const { return full() ? heap_.top().dist : std::numeric_limits<float>::infinity(); }
    void push(float dist, uint32_t slot) {
        if (!full()) heap_.push({dist, slot});
        else if (Neighbor{dist, slot} < heap_.top()) { heap_.pop(); heap_.push({dist, slot}); }
    }
    std::vector<Neighbor> sorted() {  // ascending; empties the heap
        std::vector<Neighbor> out(heap_.size());
        for (size_t i = out.size(); i-- > 0;) { out[i] = heap_.top(); heap_.pop(); }
        return out;
    }
private:
    size_t k_;
    std::priority_queue<Neighbor> heap_;
};

inline int resolve_threads(int threads) {
    if (threads > 0) return threads;
    return std::max(1u, std::thread::hardware_concurrency());
}

// Runs fn(i) for i in [0, n). The first exception thrown by a worker is rethrown.
template <class F>
void parallel_for(size_t n, int threads, F&& fn) {
    const size_t workers = std::min<size_t>(resolve_threads(threads), n);
    if (workers <= 1) { for (size_t i = 0; i < n; ++i) fn(i); return; }
    std::atomic<size_t> next{0};
    std::exception_ptr error;
    std::mutex error_lock;
    std::vector<std::thread> pool;
    for (size_t t = 0; t < workers; ++t)
        pool.emplace_back([&] {
            try { for (size_t i; (i = next.fetch_add(1)) < n;) fn(i); }
            catch (...) {
                std::lock_guard<std::mutex> g(error_lock);
                if (!error) error = std::current_exception();
                next = n;
            }
        });
    for (auto& th : pool) th.join();
    if (error) std::rethrow_exception(error);
}

// Minimal binary serialisation (native endianness).
class Writer {
public:
    explicit Writer(const std::string& path) : out_(path, std::ios::binary) {
        if (!out_) throw std::runtime_error("cannot open for writing: " + path);
    }
    template <class T> void pod(const T& v) { out_.write(reinterpret_cast<const char*>(&v), sizeof(T)); }
    template <class T> void vec(const std::vector<T>& v) {
        pod<uint64_t>(v.size());
        out_.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
    }
    void str(const std::string& s) { pod<uint64_t>(s.size()); out_.write(s.data(), s.size()); }
    void close() { out_.close(); if (!out_) throw std::runtime_error("write failed (disk full?)"); }
private:
    std::ofstream out_;
};

class Reader {
public:
    explicit Reader(const std::string& path) : in_(path, std::ios::binary | std::ios::ate) {
        if (!in_) throw std::runtime_error("cannot open for reading: " + path);
        size_ = static_cast<uint64_t>(in_.tellg());
        in_.seekg(0);
    }
    template <class T> T pod() { T v; raw(&v, sizeof(T)); return v; }
    template <class T> std::vector<T> vec() {
        std::vector<T> v(count(sizeof(T)));
        raw(v.data(), v.size() * sizeof(T));
        return v;
    }
    std::string str() { std::string s(count(1), '\0'); raw(&s[0], s.size()); return s; }
    // Reads a length and rejects values larger than the file could hold (corrupt input).
    uint64_t count(size_t min_item_bytes) {
        const auto n = pod<uint64_t>();
        if (n > size_ / min_item_bytes) throw std::runtime_error("corrupt index file");
        return n;
    }
private:
    void raw(void* p, size_t bytes) {
        if (bytes && !in_.read(static_cast<char*>(p), bytes)) throw std::runtime_error("truncated index file");
    }
    std::ifstream in_;
    uint64_t size_ = 0;
};

}  // namespace vf
