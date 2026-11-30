"""Expose capacity and allocation counters on the fixed B0/B2R adapters."""
import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"baseline source anchor changed: {old}")
    return source.replace(old, new)


def build(headers, dest, variant):
    compact = variant == "compact"
    src = ROOT / ("baselines/service" if compact else "outputs/concurrency")
    generator = ROOT / ("baselines/service/instrument.py" if compact else "outputs/native/instrument.py")
    work = dest / variant
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-I", str(generator), str(headers), str(work / "hnswlib")], check=True)
    certificate = (src / "beam_certificate.hpp").read_text()
    if compact:
        shutil.copyfile(ROOT / "baselines/compact/compact.hpp", work / "compact.hpp")
        certificate = replace(certificate, "../compact/compact.hpp", "compact.hpp")
    (work / "beam_certificate.hpp").write_text(certificate)
    header = (src / "snapshot_index.hpp").read_text()
    header = replace(header,
        "explicit AuditState(size_t n):capacity(n>=1000000?65536:32768),log_capacity(n>=1000000?32768:8192)",
        "AuditState(uint32_t map_slots,uint32_t log_entries):capacity(map_slots),log_capacity(log_entries)")
    header = replace(header, "size_t slots,size_t ef)\n        :audit(slots)",
        "size_t slots,size_t ef,uint32_t map_slots,uint32_t log_entries)\n        :audit(map_slots,log_entries)")
    slot_eligibility = "audit.capacity*sizeof(AuditState::Slot::eligibility)"
    eligibility = slot_eligibility
    if compact:
        eligibility += "+sizeof(eligibility_history)+sizeof(eligibility_count)"
    new = """
    size_t shadow_bytes() const {return row_capacity*sizeof(Row);}
    size_t map_bytes() const {return audit.capacity*(sizeof(AuditState::Slot)-sizeof(AuditState::Slot::eligibility));}
    size_t log_bytes() const {return audit.log_capacity*sizeof(AuditState::Log);}
    size_t eligibility_bytes() const {return ELIGIBILITY;}
    """.replace("ELIGIBILITY", eligibility)
    header = replace(header, "    size_t version_bytes() const", new + "    size_t version_bytes() const")
    (work / "snapshot_index.hpp").write_text(header)
    module = (src / "beam_module.cpp").read_text()
    name = "contract_guard_" + variant
    old_name = "tkde_compact_service" if compact else "tkde_snapshot"
    module = replace(module, "#define TKDE_MODULE " + old_name, "#define TKDE_MODULE " + name)
    module = replace(module, "size_t,size_t>())", "size_t,size_t,uint32_t,uint32_t>())")
    module = replace(module, '        .def("version_bytes",',
        ''.join(f'        .def("{kind}_bytes",&BeamIndex::{kind}_bytes)\n'
                for kind in ("shadow","map","log","eligibility"))+'        .def("version_bytes",')
    (work / "beam_module.cpp").write_text(module)
    binary = dest / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    includes = subprocess.check_output([sys.executable, "-m", "pybind11", "--includes"], text=True).split()
    args = ["g++","-std=c++17","-O3","-march=native","-pthread","-fvisibility=hidden","-fPIC","-shared",
            "-DTKDE_SNAPSHOT", *includes, "-I"+str(work), str(work/"beam_module.cpp"), "-o", str(binary)]
    subprocess.run(args,check=True)
    selected = [headers/"hnswalg.h",work/"hnswlib/hnswalg.h",binary,work/"snapshot_index.hpp",
                work/"beam_module.cpp",work/"beam_certificate.hpp",generator]
    if compact:
        selected.append(work/"compact.hpp")
    return {"variant":"B2R" if compact else "B0", "command":shlex.join(args), "sha256":{
        str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in selected}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("headers",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    built = [build(args.headers.resolve(), args.dest.resolve(), v) for v in ("beam","compact")]
    (args.dest/"guard_build.json").write_text(json.dumps(built,indent=2)+"\n")
