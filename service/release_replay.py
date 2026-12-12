"""Check that every literal discrepancy is exactly the audited terminal peek/pop difference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def release(root):
    if (root/"BLOCKING_MISMATCH.json").exists():
        raise ValueError("Unexplained mismatch present")
    srcs=["replay.csv","provenance.json","query_checks.csv"]
    stats=read(root/"replay.csv")
    details=read(root/"query_checks.csv")
    assert {r["condition"] for r in stats}=={"plain","delete_1pct","attr_lt_5"} and len(stats)==3
    assert json.loads((root/"provenance.json").read_text())["pool"]=="confirm"
    witnessfile=root/"literal_stop_witnesses.csv"
    witnesses=read(witnessfile) if witnessfile.exists() else []
    if witnesses: srcs.append(witnessfile.name)
    for r in stats:
        cond=r["condition"]
        checks=[q for q in details if q["condition"]==cond]
        gaps=[q for q in checks if int(q["literal_terminal_pop_gap"])]
        seen=[w for w in witnesses if w["condition"]==cond]
        assert len(checks)==len({q["query_id"] for q in checks})==int(r["queries"])==2048
        assert int(r["operational_mismatches"])==int(r["p4_path_mismatches"])==0
        assert all(int(q["operational_mismatches"])==int(q["p4_path_mismatches"])==0 for q in checks)
        assert int(r["events_compared"])==sum(int(q["events_compared"]) for q in checks)
        assert int(r["mismatches"])==int(r["literal_terminal_pop_gaps"])==len(seen)==len(gaps)
        assert {q["query_id"] for q in gaps}=={w["query_id"] for w in seen}
        for w in seen:
            assert w["expected_op"]=="CAND_POP" and int(w["observed_op"]) in (8,9)
            assert float(w["closest_pending"])>float(w["beam_bound"]) and w["pending_extremum_ids"]
    report=dict(check="All recorded terminal discrepancies individually explained; no other divergence",
        paper="main.tex IV-A: pop then test",native="hnswlib 0.8.0 searchBaseLayerST: test before pop",
        result="The terminal list is never scanned. Exact ordered outputs are verified against the independent native oracle.",
        evidence={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in srcs})
    dest=root/"review_release.json"
    temp=root/".review_release.tmp"
    temp.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    temp.replace(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    release(p.parse_args().results)
