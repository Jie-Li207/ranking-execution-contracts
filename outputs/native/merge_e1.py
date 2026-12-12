"""Join E1/E5 coverage and WSL validation timing by the complete experimental key."""
import csv
from pathlib import Path
def rows(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def key(r):return tuple(r[x] for x in ['dataset','scale','seed','policy','mutation','amount'])
out=Path('outputs/results'); table=out/'e1_latency_wsl/summary.csv'
times={key(r):(r,i) for i,r in enumerate(rows(table),2)}
merged=[]
for name,folder in [('t2i','e1_wsl'),('sift','sift_wsl')]:
    for p in sorted((out/folder).glob('*.csv')):
        for i,r in enumerate(rows(p),2):
            r={'dataset':name,**r};t,ti=times.pop(key(r))
            assert t['schedules']=='20' and t['queries_per_schedule']==r['total']=='2048' and r['admitted']==t['admitted']
            r['val_us_median']=t['val_us_median']
            r.update(measurement_environment='WSL2',coverage_source=f'{folder}/{p.name}#{i}',timing_source=f'e1_latency_wsl/summary.csv#{ti}')
            merged.append(r)
assert len(merged)==112 and not times
with (out/'E1_E5_measured_wsl.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,list(merged[0]));w.writeheader();w.writerows(merged)
