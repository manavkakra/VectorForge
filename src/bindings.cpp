#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "vectorforge/vectorforge.hpp"

namespace py = pybind11;
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IdArray = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

static void check(const FloatArray& a, size_t dim) {
    if (a.ndim() != 2 || size_t(a.shape(1)) != dim)
        throw std::invalid_argument("expected an array of shape (n, " + std::to_string(dim) + ")");
}
static const vf::HNSWIndex& as_hnsw(const vf::Index& index) {
    const auto* h = dynamic_cast<const vf::HNSWIndex*>(&index);
    if (!h) throw std::invalid_argument("only HNSW indexes have a graph to inspect");
    return *h;
}
static py::list steps_to_list(const std::vector<vf::TraceStep>& steps) {
    py::list out;
    for (const auto& s : steps) out.append(py::make_tuple(s.layer, s.from, s.to, s.distance));
    return out;
}

PYBIND11_MODULE(_core, m) {
    py::class_<vf::Index>(m, "Index")
        .def("add", [](vf::Index& self, FloatArray x, IdArray ids, const std::vector<vf::Metadata>& meta, int threads) {
            check(x, self.dim());
            if (ids.ndim() != 1 || ids.shape(0) != x.shape(0)) throw std::invalid_argument("one id per vector");
            py::gil_scoped_release release;
            self.add(x.data(), ids.data(), size_t(x.shape(0)), meta, threads);
        })
        .def("remove", &vf::Index::remove)
        .def("compact", &vf::Index::compact, py::call_guard<py::gil_scoped_release>())
        .def("search", [](const vf::Index& self, FloatArray q, size_t k, size_t ef, size_t nprobe, size_t rerank,
                          size_t probes, double prefilter, const vf::Metadata& filter, int threads) {
            check(q, self.dim());
            const size_t n = size_t(q.shape(0));
            py::array_t<int64_t> ids({n, k});
            py::array_t<float> dists({n, k});
            int64_t* pi = ids.mutable_data();
            float* pd = dists.mutable_data();
            std::fill(pi, pi + n * k, -1);  // padding when fewer than k results exist
            std::fill(pd, pd + n * k, std::numeric_limits<float>::infinity());
            const vf::SearchParams p{ef, nprobe, rerank, probes, prefilter};
            const float* qp = q.data();
            {
                py::gil_scoped_release release;
                vf::parallel_for(n, threads, [&](size_t i) {
                    const auto res = self.search(qp + i * self.dim(), k, p, filter);
                    for (size_t j = 0; j < res.size(); ++j) { pi[i * k + j] = res[j].id; pd[i * k + j] = res[j].distance; }
                });
            }
            return py::make_tuple(ids, dists);
        })
        .def("save", [](const vf::Index& self, const std::string& path) { vf::save(self, path); })
        .def("trace", [](const vf::Index& self, FloatArray q, size_t ef) {
            check(q, self.dim());
            return steps_to_list(as_hnsw(self).trace(q.data(), ef));
        })
        .def("edges", [](const vf::Index& self) { return steps_to_list(as_hnsw(self).edges()); })
        .def("__len__", &vf::Index::size)
        .def_property_readonly("kind", &vf::Index::kind)
        .def_property_readonly("dim", &vf::Index::dim)
        .def_property_readonly("metric", [](const vf::Index& s) {
            return std::string(s.metric() == vf::Metric::L2 ? "l2" : s.metric() == vf::Metric::Cosine ? "cosine" : "dot");
        })
        .def_property_readonly("params", &vf::Index::params)
        .def_property_readonly("next_id", &vf::Index::next_id)
        .def_property_readonly("memory_bytes", &vf::Index::memory_bytes);

    m.def("make_index", [](const std::string& kind, size_t dim, const std::string& metric, const vf::Params& p) {
        vf::Metric mt;
        if (metric == "l2") mt = vf::Metric::L2;
        else if (metric == "cosine") mt = vf::Metric::Cosine;
        else if (metric == "dot") mt = vf::Metric::Dot;
        else throw std::invalid_argument("metric must be 'l2', 'cosine' or 'dot'");
        return vf::make_index(kind, dim, mt, p);
    });
    m.def("load", &vf::load);
    m.def("set_simd", [](bool on) { vf::simd_enabled() = on; });
}
