"""Write native build provenance, including original and instrumented headers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def hashes(paths):
    return {str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


out=Path(sys.argv[1])
upstream=Path(sys.argv[2])
variant=sys.argv[3]
src=Path(__file__).resolve().parent
so=next(out.glob('tkde_compact_service*.so'))
files=[src/x for x in ('beam_module.cpp','beam_certificate.hpp','snapshot_index.hpp','build_compact.sh','instrument.py')]
files.append(src.parent/'compact/compact.hpp')
information=dict(variant=variant,compiler=subprocess.check_output(['g++','--version'],text=True),
                 python=sys.version,flags='-std=c++17 -O3 -march=native -pthread -fvisibility=hidden -fPIC -shared -DTKDE_SNAPSHOT'
                 +(' -DCOMPACT_B1' if variant=='B1' else ''),inputs=hashes(files),
                 original_headers=hashes(sorted(upstream.glob('*.h'))),
                 instrumented_headers=hashes(sorted((out/'hnswlib').glob('*.h'))),binary=hashes([so]))
(out/'build.json').write_text(json.dumps(information,indent=2)+'\n')
