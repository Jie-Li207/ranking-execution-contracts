#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <mutex>
#include <shared_mutex>
#include <unordered_set>
#include <vector>
#include "versions.hpp"
#include "hnswlib/hnswlib.h"

namespace py = pybind11;
template<class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
using flat::U32;
using flat::U64;
using Native = hnswlib::HierarchicalNSW<float>;

class FlatIndex {
    std::size_t dim_;
    flat::Versions versions_;
    flat::Publication published_;
    std::unique_ptr<hnswlib::SpaceInterface<float>> space_;
    std::unique_ptr<Native> native_;
    mutable std::shared_mutex mutex_;

    void publish_header() {
        published_.header.store(flat::pack_header(native_->enterpoint_node_,
                                                   native_->maxlevel_, versions_.generation()));
    }
public:
    FlatIndex(const std::string& path, std::size_t dim, const std::string& metric,
              std::size_t capacity, std::size_t ef, bool tracking, bool sparse, std::size_t slots,
              std::size_t version_capacity)
        : dim_(dim), versions_(version_capacity ? version_capacity : capacity, sparse, slots) {
        if (!tracking) throw std::invalid_argument("Flat recording requires version tracking");
        if (versions_.capacity() < capacity || (sparse && version_capacity && version_capacity != capacity))
            throw std::invalid_argument("Invalid separate Flat version capacity");
        if (metric == "ip") space_ = std::make_unique<hnswlib::InnerProductSpace>(dim);
        else if (metric == "l2") space_ = std::make_unique<hnswlib::L2Space>(dim);
        else throw std::invalid_argument("Unsupported metric");
        native_ = std::make_unique<Native>(space_.get(), path, false, capacity);
        if (!native_->cur_element_count || native_->num_deleted_ || native_->max_elements_ != capacity)
            throw std::invalid_argument("Unsupported Flat snapshot or capacity");
        native_->setEf(ef);
        native_->flat_versions_ = &versions_;
        publish_header();
    }
    py::tuple query(Array<float> q, std::size_t k, bool observe) {
        if (q.ndim() != 1 || std::size_t(q.size()) != dim_ || !k)
            throw std::invalid_argument("Query shape or budget");
        py::array_t<U64> ids(k);
        py::array_t<float> distances(k);
        const float* input = q.data();
        auto* out_ids = ids.mutable_data();
        auto* out_distances = distances.mutable_data();
        std::vector<U32> reads, words;
        {
            py::gil_scoped_release release;
            std::shared_lock<std::shared_mutex> guard(mutex_);
            if (published_.poisoned.load()) throw std::runtime_error("Flat state invalid after failed append");
            Native::flat_reads_ = observe ? &reads : nullptr;
            try {
                auto result = native_->searchKnn(input, k);
                Native::flat_reads_ = nullptr;
                if (result.size() != k) throw std::runtime_error("Insufficient results");
                for (std::size_t i = k; i > 0; --i) {
                    out_ids[i-1] = result.top().second;
                    out_distances[i-1] = result.top().first;
                    result.pop();
                }
            } catch (...) { Native::flat_reads_ = nullptr; throw; }
            if (observe) {
                std::sort(reads.begin(), reads.end());
                reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
                words.reserve(2 + 2*reads.size());
                U64 h = published_.header.load();
                words.push_back(static_cast<U32>(h));
                words.push_back(static_cast<U32>(h >> 32));
                for (auto node : reads) {
                    words.push_back(node);
                    words.push_back(versions_.get(node));
                }
            }
        }
        return py::make_tuple(ids, distances, py::array_t<U32>(words.size(), words.data()));
    }
    bool valid(Array<U32> certificate) const {
        if (certificate.ndim() != 1 || certificate.size() < 2 || certificate.size() % 2)
            throw std::invalid_argument("Flat certificate shape");
        auto* words = certificate.data();
        auto count = certificate.size();
        py::gil_scoped_release release;
        U64 seq = published_.sequence.load();
        if ((seq & 1) || published_.poisoned.load()) return false;
        U64 h = U64{words[0]} | (U64{words[1]} << 32);
        if (h != published_.header.load()) return false;
        for (py::ssize_t i = 2; i < count; i += 2) {
            U32 node = words[i];
            if (node >= versions_.capacity() || versions_.get(node) != words[i+1]) return false;
        }
        return published_.sequence.load() == seq;
    }
    void append(Array<float> vectors, Array<U64> labels) {
        if (labels.ndim() != 1 || vectors.ndim() != 2 || std::size_t(vectors.shape(1)) != dim_
            || vectors.shape(0) != labels.size()) throw std::invalid_argument("Append shape");
        const auto* points = vectors.data();
        const auto* ids = labels.data();
        const auto n = std::size_t(labels.size());
        py::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> guard(mutex_);
        if (published_.poisoned.load()) throw std::runtime_error("Flat state invalid after failed append");
        if (n > native_->max_elements_ - native_->cur_element_count)
            throw std::invalid_argument("Insufficient index capacity");
        std::unordered_set<U64> seen;
        for (std::size_t i = 0; i < n; ++i)
            if (native_->label_lookup_.count(ids[i]) || !seen.insert(ids[i]).second)
                throw std::invalid_argument("Existing or duplicate labels excluded");
        if (published_.sequence.load() >= std::numeric_limits<U64>::max()-1)
            throw std::overflow_error("Flat publication sequence exhausted");
        published_.sequence.fetch_add(1);
        try {
            for (std::size_t i = 0; i < n; ++i) native_->addPoint(points+i*dim_, ids[i]);
            publish_header();
        } catch (...) {
            published_.poisoned.store(true);
            published_.sequence.fetch_add(1);
            throw;
        }
        published_.sequence.fetch_add(1);
    }
    U32 resets() const { return versions_.generation(); }
    py::tuple entry() const {
        U64 h = published_.header.load();
        return py::make_tuple(static_cast<U32>(h), static_cast<U32>(h >> 32) & 255);
    }
    std::size_t controls() const {
        return sizeof(versions_) + sizeof(published_) + sizeof(native_->flat_versions_);
    }
    std::size_t state_bytes() const {
        return versions_.dense_bytes() + versions_.map_bytes() + controls();
    }
    py::dict state() const {
        py::dict d;
        d["state_versions_bytes"] = versions_.dense_bytes();
        d["state_map_bytes"] = versions_.map_bytes();
        d["state_shadow_bytes"] = 0;
        d["state_log_bytes"] = 0;
        d["state_eligibility_bytes"] = 0;
        d["state_control_bytes"] = controls();
        d["state_total_bytes"] = state_bytes();
        return d;
    }
};

PYBIND11_MODULE(tkde_flat, m) {
    py::class_<FlatIndex>(m, "Index", py::module_local())
        .def(py::init<const std::string&,std::size_t,const std::string&,std::size_t,
                      std::size_t,bool,bool,std::size_t,std::size_t>(),
             py::arg("path"),py::arg("dim"),py::arg("metric"),py::arg("capacity"),
             py::arg("ef"),py::arg("track_versions"),py::arg("sparse"),py::arg("map_slots"),
             py::arg("version_capacity")=0)
        .def("query", &FlatIndex::query)
        .def("record", [](FlatIndex& i, Array<float> q, std::size_t k) { return i.query(q,k,true); })
        .def("valid", &FlatIndex::valid)
        .def("validate", [](const FlatIndex& i, Array<float>, Array<U32> c) { return i.valid(c); })
        .def("append", &FlatIndex::append)
        .def("entry", &FlatIndex::entry)
        .def("version_bytes", &FlatIndex::state_bytes)
        .def("state_breakdown", &FlatIndex::state)
        .def("log_resets", &FlatIndex::resets);
}
