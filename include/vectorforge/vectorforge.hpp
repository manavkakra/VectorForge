#pragma once
// Public C++ entry point: factory plus save/load.
#include <filesystem>
#include <memory>
#include "hnsw.hpp"
#include "ivf.hpp"
#include "lsh.hpp"

namespace vf {

inline std::unique_ptr<Index> make_index(const std::string& kind, size_t dim, Metric metric, Params p = {}) {
    auto take = [&](const char* name, long fallback) {
        const auto it = p.find(name);
        if (it == p.end()) return fallback;
        const long v = it->second;
        p.erase(it);
        if (v < 0) throw std::invalid_argument(std::string(name) + " must be non-negative");
        return v;
    };
    std::unique_ptr<Index> index;
    if (kind == "flat") index = std::make_unique<FlatIndex>(dim, metric);
    else if (kind == "hnsw") {
        const long M = take("M", 16), efc = take("ef_construction", 200), h = take("heuristic", 1);
        index = std::make_unique<HNSWIndex>(dim, metric, M, efc, h != 0, take("seed", 42));
    } else if (kind == "ivf" || kind == "ivfpq") {
        const long nlist = take("nlist", 0), m = take("m", kind == "ivfpq" ? 16 : 0), raw = take("keep_raw", 1);
        if ((kind == "ivfpq") != (m > 0)) throw std::invalid_argument("use kind='ivfpq' with m > 0");
        index = std::make_unique<IVFIndex>(dim, metric, nlist, m, raw != 0, take("seed", 42));
    } else if (kind == "lsh") {
        const long tables = take("tables", 16), bits = take("bits", 12);
        index = std::make_unique<LSHIndex>(dim, metric, tables, bits, take("seed", 42));
    } else throw std::invalid_argument("unknown index kind: " + kind);
    if (!p.empty()) throw std::invalid_argument("unknown parameter for " + kind + ": " + p.begin()->first);
    return index;
}

constexpr uint32_t kMagic = 0x42444656;  // "VFDB"
constexpr uint32_t kVersion = 1;

// Writes to a temporary file first so a crash cannot destroy an existing index.
inline void save(const Index& index, const std::string& path) {
    const std::string tmp = path + ".tmp";
    Writer w(tmp);
    w.pod(kMagic); w.pod(kVersion); w.str(index.kind()); w.pod<uint64_t>(index.dim()); w.pod(index.metric());
    const Params p = index.params();
    w.pod<uint64_t>(p.size());
    for (const auto& kv : p) { w.str(kv.first); w.pod<int64_t>(kv.second); }
    index.save_state(w);
    w.close();
    std::filesystem::rename(tmp, path);
}

inline std::unique_ptr<Index> load(const std::string& path) {
    Reader r(path);
    if (r.pod<uint32_t>() != kMagic) throw std::runtime_error("not a VectorForge index file");
    if (r.pod<uint32_t>() != kVersion) throw std::runtime_error("unsupported index file version");
    const auto kind = r.str();
    const auto dim = r.pod<uint64_t>();
    const auto metric = r.pod<uint8_t>();
    if (metric > 2) throw std::runtime_error("corrupt index file: metric");
    Params p;
    for (auto n = r.count(16); n > 0; --n) { const auto k = r.str(); p[k] = long(r.pod<int64_t>()); }
    auto index = make_index(kind, dim, Metric(metric), p);
    index->load_state(r);
    return index;
}

}  // namespace vf
