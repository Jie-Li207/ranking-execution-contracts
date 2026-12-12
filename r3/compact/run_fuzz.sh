#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
session="$repo"
build="$session/work/r3_build/compact"
prior="$session/work"
out="$session/outputs/RankingContracts_R3/results/E11/fuzz"
mkdir -p "$out"
cd "$session"
if [[ $* != "--resume-summary" ]]; then
python3 -B "$here/reference.py" validate "$out"
taskset -c 9 "$build/fuzz_oracle" "$prior/data" "$build/fuzz.oracle" "$out" >"$out/native_oracle.log" 2>&1
cmp "$build/fuzz.oracle" "$prior/fuzz/answers.oracle"
taskset -c 9 "$build/fuzz_observer" "$prior/data" "$build/fuzz.oracle" "$out" >"$out/native_observer.log" 2>&1
fi
grep -q 'Beam admissions verified against the upstream oracle' "$out/native_observer.log"
python3 -B "$here/reference.py" scripted "$out"
cmp "$build/fuzz.oracle" "$prior/fuzz/answers.oracle"
cmp "$out/mutations.csv" "$session/outputs/native_fuzz/mutations.csv"
cmp "$out/epochs.csv" "$session/outputs/native_fuzz/epochs.csv"
python3 - "$out" <<'PY'
import csv, gzip, pathlib, shutil, sys
p=pathlib.Path(sys.argv[1])
with (p/'decisions.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==256*3*256
with (p/'summary.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['policy','epochs','query_predicate_checks','admissions','false_admissions','implication_violations'])
    for policy in ['B0','B1','B2R']:
        admitted=[r for r in rows if r[policy]=='1']
        w.writerow([policy,256,len(rows),len(admitted),sum(r['answer_equal']=='0' for r in admitted),sum(r['B1']=='0' for r in admitted)])
for name in ['reference_fuzz','decisions']:
    f=p/(name+'.csv')
    with f.open('rb') as src, gzip.open(str(f)+'.gz','wb') as dest: shutil.copyfileobj(src,dest)
    f.unlink()
PY
sha256sum "$build/fuzz_observer" "$build/fuzz_oracle" "$build/fuzz.oracle" "$prior/data/100000_20261030.index" "$prior/data/dev.raw" "$prior/data/base104096.fbin" "$prior/data/attr.raw" > "$out/hashes.txt"
