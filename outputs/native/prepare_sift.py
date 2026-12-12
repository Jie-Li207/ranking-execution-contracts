import hashlib, json, struct, sys
from pathlib import Path
import h5py
import numpy as np
source=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
h=hashlib.sha256()
with source.open('rb') as f:
    while block:=f.read(4<<20): h.update(block)
if h.hexdigest()!='dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984':
    raise ValueError('SIFT input hash mismatch')
with h5py.File(source) as f:
    rows=104096
    with (out/'base.fbin').open('wb') as g:
        g.write(struct.pack('<II',rows,128));g.write(np.asarray(f['train'][:rows],dtype='<f4').tobytes())
    test=f['test'][:]
    order=sorted(range(len(test)),key=lambda i:hashlib.sha256(str(i).encode()).digest())
    take=order[2304:4352]
    (out/'confirm.raw').write_bytes(np.asarray(test[take],dtype='<f4').tobytes())
    (out/'confirm_ids.txt').write_text('\n'.join(map(str,take))+'\n')
