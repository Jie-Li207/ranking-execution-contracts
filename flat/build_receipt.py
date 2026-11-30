"""Record the offline build and inventory the seven input and generated headers."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig

import pybind11


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    binary = args.build / ("tkde_flat" + sysconfig.get_config_var("EXT_SUFFIX"))
    sources = ["build.sh", "instrument.py", "flat_module.cpp", "versions.hpp"]
    headers = sorted((args.build / "hnswlib").glob("*.h"))
    if len(headers) != 7:
        raise ValueError("Expected seven generated headers")
    info = {
        "git_head_at_receipt":subprocess.check_output(["git","-C",here,"rev-parse","HEAD"],text=True).strip(),
        "compiler":subprocess.check_output(["g++-11","--version"],text=True).splitlines()[0],
        "python":sys.version.split()[0],
        "pybind11":pybind11.__version__,
        "platform":platform.system()+" "+platform.release(),
        "flags":"-std=c++17 -O3 -march=native -pthread -fvisibility=hidden -fPIC -shared",
        "command":"bash flat/build.sh \"$UPSTREAM\" \"$PRIVATE_FLAT_BUILD\" \"$PYTHON\"",
        "source_sha256":{p:digest(here/p) for p in sources},
        "upstream_sha256":{p.name:digest(args.upstream/p.name) for p in headers},
        "generated_sha256":{p.name:digest(p) for p in headers},
        "binary_sha256":{binary.name:digest(binary)}
    }
    args.output.write_text(json.dumps(info,indent=2)+"\n")
