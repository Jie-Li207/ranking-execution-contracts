#!/usr/bin/env bash
# Exercise all nine policies on the common 256 development queries and two epochs.
set -euo pipefail
if (( $# != 4 )); then echo 'Usage: bash smoke_clean.sh RUNTIME PREVIOUS_WORK STAGE DEV_OUTPUT' >&2; exit 2; fi
runtime=$(realpath "$1")
previous=$(realpath "$2")
stage=$(realpath "$3")
mkdir -p "$4"
out=$(realpath "$4")
here=$(dirname "$(realpath "$0")")
repo=$(realpath "$here/../..")
py="$runtime/venv/bin/python"
inputs="$runtime/inputs"
bash "$here/launch.sh" "$py" "$previous" "$runtime/native" --artifact "$repo" --experiment E12 --scale 100000 --mode development --dev-cell u256_m4 --cpus 0,1,2 --compact B2R --snapshot "$inputs/100000_20261030.index" --gallery "$inputs/base.fbin" --queries "$inputs/queries.fbin" --scratch "$runtime/scratch" --oracle-dir "$out/oracles" --exact-dir "$stage/dev_exact" --out "$out/trial" 2>&1 | tee -a "$out/smoke.log"
"$py" - "$out" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1])
receipts=sorted((p/'trial/raw').glob('*.verified.json'))
rows=[json.loads(f.read_text()) for f in receipts]
assert {r['policy'] for r in rows}=={'none','global','footprint','beam_optimistic','compact_beam_optimistic','geometric','semantic98','semantic95','delta_merge'}
for r in rows:
    assert r['status']=='verified' and r['requests']==512 and 0 <= r['recall10_exact'] <= 1
    assert r['own_id_join_err_pct']==0
    if r['policy'] in ('none','global','footprint','beam_optimistic','compact_beam_optimistic'):
        assert r['id_drift_pct']==r['distance_drift_pct']==r['join_err_pct']==0
result={'mode':'development only','policies':len(rows),'verified_requests':sum(r['requests'] for r in rows),
        'receipts':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in receipts}}
(p/'smoke_verified.json').write_text(json.dumps(result,indent=2)+'\n')
print('All nine development policies verified')
PY
