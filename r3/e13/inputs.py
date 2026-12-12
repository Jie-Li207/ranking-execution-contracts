"""Prepare only native E13 attribute/delete fixtures using the R2 formulas."""
import array
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

def prepare(folder, prior):
    folder.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(folder).free < 32*2**20:
        raise OSError("Insufficient space for deterministic 10 MB fixtures")
    attrs=folder/"attr_10016384.raw"
    tmp=attrs.with_suffix(".building")
    h=hashlib.sha256()
    with tmp.open("wb") as stream:
        for offset in range(0,10016384,65536):
            buf=bytes(int.from_bytes(hashlib.sha256(str(i).encode("ascii")).digest(),"big")%10
                      for i in range(offset,min(offset+65536,10016384)))
            h.update(buf)
            stream.write(buf)
    expected=(prior/"attr.raw").read_bytes()
    with tmp.open("rb") as stream:
        assert stream.read(len(expected))==expected
    tmp.replace(attrs)
    deleted=folder/"del10000000.raw"
    ids=random.Random(20261030).sample(range(10000000),100000)
    if array.array("I").itemsize!=4 or sys.byteorder!="little":
        raise ValueError("R2 input format requires little-endian uint32")
    binary=array.array("I",ids).tobytes()
    tmp=deleted.with_suffix(".building"); tmp.write_bytes(binary); tmp.replace(deleted)
    return {str(attrs):h.hexdigest(),str(deleted):hashlib.sha256(binary).hexdigest()}

if __name__=="__main__":
    out,prior=map(Path,sys.argv[1:])
    print(json.dumps(prepare(out,prior),indent=2))
