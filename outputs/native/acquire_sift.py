from pathlib import Path
import hashlib,sys,shutil,urllib.request
p=Path(sys.argv[1]); want='dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984'
mirrors=['https://ann-benchmarks.com/sift-128-euclidean.hdf5','https://storage.googleapis.com/ann-datasets/ann-benchmarks/sift-128-euclidean.hdf5','https://huggingface.co/datasets/hhy3/ann-datasets/resolve/main/sift-128-euclidean.hdf5']
for url in mirrors:
    try:
        h=hashlib.sha256()
        with urllib.request.urlopen(url,timeout=40) as src,p.with_suffix('.part').open('wb') as dest:
            while data:=src.read(4<<20):
                dest.write(data); h.update(data)
        if h.hexdigest()!=want: raise ValueError(h.hexdigest())
        p.with_suffix('.part').replace(p); print(url,want); break
    except Exception as exc: print(url,str(exc),flush=True)
else: raise RuntimeError('no verified SIFT input')
