"""Keep existing E13a executables intact on restart and verify bitwise rebuilds if missing."""
import hashlib
import json
import sys
from pathlib import Path

build,receipt=map(Path,sys.argv[1:3])
suffix=sys.argv[3] if len(sys.argv)>3 else ""
if not receipt.is_file():
    print("unsealed")
else:
    src=json.loads(receipt.read_text())
    missing=False
    for name in ["coverage_oracle","coverage_observer"]:
        binary=build/name
        test=binary.with_name(name+suffix)
        if not test.exists():
            if suffix: raise FileNotFoundError(test)
            missing=True
            continue
        checksum=hashlib.sha256(test.read_bytes()).hexdigest()
        if checksum!=src["inputs_and_binaries"][str(binary)]:
            raise ValueError(f"Executable differs from the sealed E13a run: {test}")
    for file,checksum in src["source_hashes"].items():
        if hashlib.sha256(Path(file).read_bytes()).hexdigest()!=checksum:
            raise ValueError(f"E13a source differs from the original measured code: {file}")
    print("build" if missing else "ready")
