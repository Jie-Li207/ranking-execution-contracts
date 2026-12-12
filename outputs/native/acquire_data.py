"""Fetch only the three source ranges needed by the protocol, with resumable chunks."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
base = 'https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/'
targets = [('query.public.100K.fbin', 'queries.fbin', 100000), ('base.1B.fbin', 'base.fbin', 1004096)]
expected = {
    ('queries.fbin', 100000): '4b9aabc321ca42a674d5854d1f95347deb902c489c7b49b34e38960f60dad784',
    ('base.fbin', 101024): '37363822718086a1e2e0ac0ab7ca73b0747537aba27aa3df4635b3ca3b463f40',
    ('base.fbin', 1001024): '43870fb200e6204628790904526da19c356d62a9856d1c377d416c7a6431d8f8',
}

def fetch(spec):
    remote, name, start, end = spec
    part = root / f'{name}.{start}.part'
    if part.exists() and part.stat().st_size == end - start + 1:
        return part
    req = urllib.request.Request(base + remote, headers={'Range':f'bytes={start}-{end}', 'Accept-Encoding':'identity'})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=70) as r:
                if r.status != 206 or not r.headers['Content-Range'].startswith(f'bytes {start}-{end}/'):
                    raise ValueError(r.headers)
                with part.open('wb') as out:
                    shutil.copyfileobj(r, out)
            if part.stat().st_size != end - start + 1:
                raise IOError('truncated')
            return part
        except Exception:
            if attempt == 3: raise
            time.sleep(2 ** attempt)

def digest(path, size):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while size:
            data = f.read(min(4<<20, size))
            if not data: raise EOFError(path)
            h.update(data)
            size -= len(data)
    return h.hexdigest()

def main():
    receipt = []
    for remote, name, rows in targets:
        size = 8 + 800*rows
        dest = root/name
        if not dest.is_file() or dest.stat().st_size != size:
            chunk = 8<<20
            specs = [(remote, name, s, min(s+chunk,size)-1) for s in range(0,size,chunk)]
            with cf.ThreadPoolExecutor(max_workers=8) as pool, (root/(name+'.tmp')).open('wb') as f:
                for part in pool.map(fetch, specs):
                    with part.open('rb') as p: shutil.copyfileobj(p, f)
            (root/(name+'.tmp')).replace(dest)
            for _,_,s,_ in specs: (root/f'{name}.{s}.part').unlink()
        for (file,count),check in expected.items():
            if file == name and digest(dest, 8+800*count) != check: raise ValueError((name,count))
        receipt.append(dict(url=base+remote,file=name,rows=rows,sha256=digest(dest,size)))
        print(receipt[-1],flush=True)
    (root/'download.json').write_text(json.dumps(receipt,indent=2))
if __name__ == '__main__': main()
