"""Check completeness of the native fuzz run; write state and oracle receipts."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parent.parent
data = root/'work/data'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


with (out/'epochs.csv').open() as stream:
    rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(stream)]
with (out/'mutations.csv').open() as stream:
    mutations = list(csv.DictReader(stream))
assert len(rows) == 256*3
assert {(r['epoch'],r['attr_lt']) for r in rows} == {(e,t) for e in range(256) for t in (10,5,2)}
assert {int(m['epoch']) for m in mutations} == set(range(256))
assert all(r['queries']==r['admitted']+r['rejected']==256 for r in rows)
assert all(r['false_admissions']==0 and r['changed']==r['changed_and_rejected'] for r in rows)
assert all(r['repeat_checks']==8 and r['recaptured']==(r['epoch']%4==0) for r in rows)
counts = {field:sum(r[field] for r in rows) for field in
          ['queries','admitted','rejected','changed','changed_and_rejected','false_admissions','repeat_checks']}
assert counts['admitted']>=100000 and counts['changed']>0
captures = sum(r['recaptured']*r['queries'] for r in rows)
oracle = root/'work/fuzz/answers.oracle'
oracle_rows = sum([captures,counts['queries'],counts['repeat_checks']])
assert oracle.stat().st_size == oracle_rows*120
receipts = [data/name for name in ('100000_20261030.index','base104096.fbin','attr.raw','dev.raw','dev_ids.txt')]
receipts += [oracle,root/'work/hnswlib-0.8.0/hnswlib/hnswalg.h',root/'work/observed/hnswlib/hnswalg.h',
             root/'outputs/native/guards.hpp',root/'outputs/native/native_common.hpp',
             root/'outputs/native/metric.hpp',out/'fuzz.cpp']
summary = {
    'engine':'hnswlib 0.8.0', 'base_size':100000, 'scale_seed':20261030, 'mutation_seed':397162,
    'k':10,'ef':128,'dev_queries':256,'epochs':256,'recapture_interval':4,
    'predicate_thresholds':[10,5,2], 'mutations':dict(Counter(m['operation'] for m in mutations)),
    'comparisons':counts,'captures':captures, 'native_oracle_rows':oracle_rows,
    'sha256':{p.relative_to(root).as_posix():digest(p) for p in receipts},
}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
