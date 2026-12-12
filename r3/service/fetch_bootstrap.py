"""Stage official CPython 3.10 Linux/amd64 dependencies and PyPI digests on any host."""
import argparse
import hashlib
import json
import os
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen


PACKAGES={
    'pip':('24.3.1','pip-24.3.1-py3-none-any.whl'),
    'numpy':('1.26.4','numpy-1.26.4-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl'),
    'pybind11':('2.13.6','pybind11-2.13.6-py3-none-any.whl'),
    'setuptools':('80.9.0','setuptools-80.9.0-py3-none-any.whl'),
    'wheel':('0.45.1','wheel-0.45.1-py3-none-any.whl'),
    'packaging':('25.0','packaging-25.0-py3-none-any.whl'),
    'hnswlib':('0.8.0','hnswlib-0.8.0.tar.gz')}
PINNED='0fb2c1b1d3aae1ea959b536f96844f3f3ae6a2f32ce063f2c31f93d84a7e5c32'


def fetch(name,dest):
    version,filename=PACKAGES[name]
    metadata_url=f'https://pypi.org/pypi/{name}/{version}/json'
    with urlopen(Request(metadata_url,headers={'User-Agent':'ranking-contracts-dependency-preparation'}),timeout=45) as stream:
        metadata=json.load(stream)
    item=next(m for m in metadata['urls'] if m['filename']==filename)
    path=dest/filename
    expected=item['digests']['sha256']
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        temp=path.with_suffix(path.suffix+'.partial')
        with urlopen(item['url'],timeout=90) as stream,temp.open('wb') as local:
            shutil.copyfileobj(stream,local)
        if hashlib.sha256(temp.read_bytes()).hexdigest()!=expected: raise ValueError('PyPI digest mismatch: '+filename)
        os.replace(temp,path)
    if name=='hnswlib':
        with tarfile.open(path) as archive:
            data=archive.extractfile('hnswlib-0.8.0/hnswlib/hnswalg.h').read()
        if hashlib.sha256(data).hexdigest()!=PINNED: raise ValueError('Unmodified hnswalg.h differs')
    return dict(name=name,version=version,file=filename,source=item['url'],metadata=metadata_url,
                bytes=path.stat().st_size,sha256=expected)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    dest=p.parse_args().dest
    dest.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(lambda n:fetch(n,dest),PACKAGES))
    manifest={'pinned_hnswalg_h':PINNED,'packages':rows}
    (dest/'packages.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (dest/'SHA256SUMS.txt').write_bytes(''.join(r['sha256']+'  '+r['file']+'\n' for r in rows).encode())
    print([(r['name'],r['version'],r['bytes']) for r in rows])
