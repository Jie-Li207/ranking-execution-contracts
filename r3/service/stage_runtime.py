"""Verify and stage the historically identical native binaries for a clean WSL task distro."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''): h.update(block)
    return h.hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('previous','compact','stage'): p.add_argument(k,type=Path)
    a=p.parse_args()
    native=a.stage/'native'
    native.mkdir(parents=True,exist_ok=True)
    plans=a.previous.parent/'outputs/service'
    large=json.loads((plans/'wsl20_e2_1000000/provenance.json').read_text())['inputs']
    small=json.loads((plans/'wsl20_e4_100000/provenance.json').read_text())['inputs']
    by_name={Path(k).name:v for k,v in list(large.items())+list(small.items())}
    names=['hnswlib','hnsw_observer','tkde_snapshot']
    locations=[native,a.previous/'service_env/work/native_observer',a.previous/'semantics/beam']
    provenance={}
    for name,directory in zip(names,locations):
        src=next(directory.glob(name+'.cpython-310-*.so'))
        dst=native/src.name
        if digest(src)!=by_name[src.name]: raise ValueError('Historical binary differs: '+name)
        if src.resolve()!=dst.resolve(): shutil.copyfile(src,dst)
        provenance[src.name]={'sha256':digest(dst),'reference':'R2 wsl20_e2_1000000/provenance.json','source':str(src)}
    src=next(a.compact.glob('tkde_compact_service.cpython-310-*.so'))
    build=json.loads((a.compact/'build.json').read_text())
    if digest(src) not in build['binary'].values() or build['variant']!='B2R': raise ValueError('Unverified B2R build')
    shutil.copyfile(src,native/src.name)
    shutil.copyfile(a.compact/'build.json',native/'build.json')
    provenance[src.name]={'sha256':digest(src),'reference':'compiled B2R build.json','source':str(src)}
    metadata=a.previous/'hnswlib-0.8.0/hnswlib.egg-info'
    if 'Version: 0.8.0' not in (metadata/'PKG-INFO').read_text(): raise ValueError('Wrong original source metadata')
    shutil.copytree(metadata,native/'hnswlib-0.8.0.egg-info',dirs_exist_ok=True)
    needed=('base.fbin','queries.fbin','100000_20261030.index','1000000_20261030.index')
    for name in needed:
        if digest(a.previous/'data'/name)!=by_name[name]: raise ValueError('Historical input differs: '+name)
    (a.stage/'inputs.sha256').write_bytes(''.join(by_name[n]+'  '+n+'\n' for n in needed).encode())
    (native/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    files=[x for x in sorted(native.rglob('*')) if x.is_file() and x.name!='SHA256SUMS.txt']
    (native/'SHA256SUMS.txt').write_bytes(''.join(digest(x)+'  '+x.relative_to(native).as_posix()+'\n' for x in files).encode())
    print('Verified',len(provenance),'native modules and',len(needed),'data/snapshot inputs')
