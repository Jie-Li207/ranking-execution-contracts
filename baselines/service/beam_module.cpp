#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#ifdef TKDE_SNAPSHOT
#include "snapshot_index.hpp"
#define TKDE_MODULE tkde_compact_service
#else
#include "beam_index.hpp"
#define TKDE_MODULE tkde_optimistic
#endif

namespace py=pybind11;
template<class T> using Array=py::array_t<T,py::array::c_style|py::array::forcecast>;
class SeqClock {
    std::atomic<std::uint64_t> value{0};
public:
    std::uint64_t load() const {return value.load(std::memory_order_seq_cst);}
    void begin_write() {
        auto s=load();
        if((s & 1) || s>=UINT64_MAX-1 || !value.compare_exchange_strong(s,s+1))
            throw std::logic_error("concurrent writer or sequence exhausted");
    }
    void end_write() {
        auto s=load();
        if(!(s & 1) || !value.compare_exchange_strong(s,s+1))
            throw std::logic_error("unbalanced commit");
    }
};
PYBIND11_MODULE(TKDE_MODULE,m) {
#ifdef COMPACT_B1
    m.attr("variant") = "B1";
#else
    m.attr("variant") = "B2R";
#endif
    py::class_<SeqClock>(m,"SeqClock",py::module_local()).def(py::init<>()).def("load",&SeqClock::load)
        .def("begin_write",&SeqClock::begin_write).def("end_write",&SeqClock::end_write);
    py::class_<BeamCertificate>(m,"Cert",py::module_local()).def_property_readonly("nbytes",&BeamCertificate::bytes);
    py::class_<BeamIndex>(m,"Index",py::module_local())
        .def(py::init<const std::string&,size_t,const std::string&,size_t,size_t>())
        .def("record",[](BeamIndex& idx,Array<float> q,size_t k){
            if(q.ndim()!=1 || size_t(q.size())!=idx.dim() || !k) throw std::invalid_argument("query shape or k");
            py::array_t<std::uint64_t> ids(k);
            py::array_t<float> distances(k);
            BeamCertificate cert;
            auto* out=ids.mutable_data(); auto* ds=distances.mutable_data(); auto* query=q.data();
            {py::gil_scoped_release release; idx.record(query,k,out,ds,cert);}
            return py::make_tuple(ids,distances,std::move(cert));
        })
        .def("validate",[](BeamIndex& idx,Array<float> q,const BeamCertificate& cert){
            if(q.ndim()!=1 || size_t(q.size())!=idx.dim()) throw std::invalid_argument("query shape");
            auto* data=q.data(); py::gil_scoped_release release; return idx.validate(data,cert);
        })
        .def("append",[](BeamIndex& idx,Array<float> x,Array<std::uint64_t> ids){
            if(x.ndim()!=2 || ids.ndim()!=1 || x.shape(0)!=ids.size() || size_t(x.shape(1))!=idx.dim())
                throw std::invalid_argument("append shape");
            auto* data=x.data();auto* labels=ids.data();size_t n=ids.size();
            py::gil_scoped_release release; idx.append(data,labels,n);
        })
        .def("touch_eligibility",&BeamIndex::touch_eligibility,py::call_guard<py::gil_scoped_release>())
        .def("version_bytes",&BeamIndex::version_bytes)
        .def("log_resets",&BeamIndex::log_resets,py::call_guard<py::gil_scoped_release>());
}
