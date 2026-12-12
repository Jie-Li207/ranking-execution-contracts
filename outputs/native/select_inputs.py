import array
import hashlib
import random
import sys
from pathlib import Path
p=Path(sys.argv[1])
def digest(i): return hashlib.sha256(str(i).encode('ascii')).digest()
ids=sorted(range(100000),key=digest)
with (p/'queries.fbin').open('rb') as f:
    for name,rows in [('dev',ids[:256]),('confirm',ids[256:2304])]:
        with (p/(name+'.raw')).open('wb') as d:
            for i in rows:
                f.seek(8+800*i)
                a=f.read(800)
                if len(a)!=800: raise EOFError(i)
                d.write(a)
        (p/(name+'_ids.txt')).write_text('\n'.join(map(str,rows))+'\n')
(p/'attr.raw').write_bytes(bytes(int.from_bytes(digest(i),'big')%10 for i in range(1004096)))
for n in [100000,1000000]:
    # A fixed uniform draw without replacement, with nested 0.1% and 1% prefixes.
    deleted=random.Random(20261030).sample(range(n),n//100)
    a=array.array('I',deleted)
    if a.itemsize!=4 or sys.byteorder!='little': raise RuntimeError('expected little-endian u32')
    (p/f'del{n}.raw').write_bytes(a.tobytes())
