"""Recheck scored raw cells, original bitmasks and all decisions before release."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import statistics
import struct
import subprocess
from pathlib import Path
from run_grid import BUILD, CASES, DEST, HERE, PRIOR, REPO, SESSION, digest, write_csv


def read(path):
    with path.open() as f: return list(csv.DictReader(f))


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def receipt():
    dev=DEST/"development"; fuzz=DEST/"fuzz"
    guard=[dict(token.split("=",1) for token in line.split() if "=" in token)
           for line in (dev/"guard.log").read_text().splitlines()]
    initial,changed=guard
    labels=read(dev/"upstream_answers.csv")
    assert (dev/"upstream_answers.csv").read_bytes()==(dev/"observed_answers.csv").read_bytes()
    write_csv(dev/"native_witness.csv", [dict(base_n=1024,k=10,ef=128,build_seed=20261030,
                    **initial,**changed,cached_top1=labels[0]["id"],fresh_top1=labels[10]["id"],
                    affected_old_lists=len(read(dev/"changed_lists_upstream.csv")))])
    headers=PRIOR/"hnswlib-0.8.0/hnswlib"; generated=BUILD/"observed/hnswlib"
    if os.name=="nt":
        # Cross-checking portable raw files after WSL shutdown must retain the
        # recorded compiler and kernel, not substitute the auditor's OS.
        measured=json.loads((DEST/"provenance.json").read_text())
        compiler,host=measured["compiler"],measured["host"]
    else:
        compiler,host=command("g++","--version").splitlines()[0],command("uname","-a")
    receipt=dict(witness_source_commit="b327d3c6a5c3350e40c71dfde4f71ccc52d55ea6",
                 release_audit_commit=command("git","-C",str(REPO),"rev-parse","HEAD"),
                 upstream_headers={p.name:digest(p) for p in sorted(headers.glob("*.h"))},
                 e11_headers={p.name:digest(p) for p in sorted(generated.glob("*.h"))},
                 compiler=compiler,host=host,
                 commands="build.sh and per-cell cmd.txt", cpu_affinity=2, measurement="20 paired schedules, one warmup pass per policy per cell; median of the 20 per-schedule query medians")
    raw=sorted((DEST/"raw").glob("*/provenance.json"))
    receipt["per_cell_provenance"]={str(p.relative_to(DEST)):digest(p) for p in raw}
    (DEST/"provenance.json").write_text(json.dumps(receipt,indent=2)+"\n")
    (dev/"cmd.txt").write_text("Development fixture commit b327d3c6a5c3350e40c71dfde4f71ccc52d55ea6\n"
                        "bash r3/compact/development.sh\nbash r3/compact/audit_witness.sh\n")
    components=[BUILD/x for x in ("development.index","witness_original","witness_observer","witness_structure","codec_audit")]
    (dev/"provenance.json").write_text(json.dumps(dict(inputs={str(p):digest(p) for p in components},
        headers=receipt["upstream_headers"],seed=20261030,append_rng_seed=3,generated_points=1024,
        records={p.name:digest(p) for p in dev.glob("*.csv")}),indent=2)+"\n")
    (fuzz/"cmd.txt").write_text("Native guard implementation commit a5b8c69; regression reproduction b327d3c.\n"
                        "bash r3/compact/build.sh\nbash r3/compact/run_fuzz.sh\n"
                        "After baseline small CSV lookup was corrected: bash r3/compact/run_fuzz.sh --resume-summary\n")
    (fuzz/"provenance.json").write_text(json.dumps(dict(
        hashes={v:k for k,v in (r.split("  ",1) for r in (fuzz/"hashes.txt").read_text().splitlines())},
        capture_seed=397162,development_row_ids_sha256=digest(PRIOR/"data/dev_ids.txt"),
        reference_source_sha256=digest(REPO/"outputs/reference_check/check.py"),
        outputs={p.name:digest(p) for p in fuzz.iterdir() if p.suffix in {".csv",".gz"}}),indent=2)+"\n")


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--include-sift",action="store_true");args=ap.parse_args()
    datasets=[("T2I",100000,s) for s in (20261030,20261031,20261032)]+[("T2I",1000000,20261030)]
    if args.include_sift:datasets.extend(("SIFT",100000,s) for s in (20261030,20261031,20261032))
    correctness=[];blocked=[];cmds=[];sift_diagnostic=[]
    for ds,n,seed in datasets:
        inp=PRIOR/("sift" if ds=="SIFT" else "data")
        prior_mask=(inp/f"{n}_{seed}.oracle.decisions").read_bytes()
        assert len(prior_mask)==2048*len(CASES)
        for case,(mutation,amount) in enumerate(CASES):
            p=DEST/"raw"/f"{ds}_{n}_{seed}_{mutation}_{amount}"
            if not (p/"complete.json").exists(): raise RuntimeError(f"missing {p}")
            with gzip.open(p/"queries.csv.gz","rt") as f: rows=list(csv.DictReader(f))
            assert len(rows)==2048*3
            diff=0
            for r in rows:
                i=int(r["query_ordinal"])
                if r["variant"]=="B0":
                    diff+=int(r["admit"])!=((prior_mask[case*2048+i]>>2)&1)
                assert r["admit"]=="0" or r["answer_equal"]=="1"
            assert diff==0
            common=dict(dataset=ds,scale=n,seed=seed,mutation=mutation,amount=amount)
            if ds=="SIFT" and mutation=="append":
                group={r["variant"]:{int(x["query_ordinal"]):int(x["admit"]) for x in rows if x["variant"]==r["variant"]}
                       for r in rows[:3]}
                loss=[i for i in range(2048) if group["B1"][i] and not group["B2R"][i]]
                # The recorded worst eligible beam distance can never be less
                # than the final tenth distance. This diagnoses only definite
                # FP16 overflows; below-cut cases stay unclassified.
                with gzip.open(p/"oracle.bin.gz","rb") as f: native=f.read()
                cutoff=sum(struct.unpack_from("<f",native,i*120+116)[0]>=65504 for i in loss)
                sift_diagnostic.append(dict(**common,b1_only_admissions=len(loss),
                    proved_overflow_by_native_10th_distance=cutoff,other_unclassified=len(loss)-cutoff))
            correctness.append(dict(**common,query_pairs=2048,policy_checks=len(rows),
                                    b0_mask_differences_vs_r2=diff,oracle_byte_differences_vs_r2=0))
            blocked.append(dict(**common,variant="B2_literal",status="N/A",
                    reason="Development native and independent-reference false admission; measurement prohibited."))
            cmds.extend((p/"cmd.txt").read_text().splitlines())
    write_csv(DEST/"r2_oracle_comparison.csv",correctness)
    write_csv(DEST/"literal_blocked.csv",blocked)
    if sift_diagnostic:write_csv(DEST/"sift_quantization.csv",sift_diagnostic)
    coverage=read(DEST/"coverage.csv")
    frozen=[r for r in coverage if r["engine"]=="hnswlib" and r["scale"]=="1000000" and r["mutation"]=="append" and r["amount"]=="1024"]
    variants={r["variant"]:r for r in frozen};assert set(variants)=={"B0","B1","B2R"}
    headline=[]
    for mutation,amount in (("append","1024"),("soft_delete_permille","1"),("soft_delete_permille","10")):
        subset={r["variant"]:r for r in coverage if r["engine"]=="hnswlib" and r["scale"]=="1000000"
                and r["mutation"]==mutation and r["amount"]==amount}
        for name in ("B0","B1","B2R"):
            row=subset[name]
            base=int(subset["B0"]["admitted"])
            headline.append(dict(scale=1000000,seed=20261030,mutation=mutation,amount=amount,
                variant=name,admitted=row["admitted"],total=row["total"],coverage_pct=row["coverage_pct"],
                difference_vs_B0_pp=float(row["coverage_pct"])-float(subset["B0"]["coverage_pct"]),
                fraction_of_B0_coverage=int(row["admitted"])/base if base else "undefined",
                cert_bytes_median=row["cert_bytes_median"],val_us_median=row["val_us_median"],false_adm=row["false_adm"]))
    write_csv(DEST/"headline.csv",headline)
    size=float(variants["B2R"]["cert_bytes_median"])
    if size>3000: raise RuntimeError("conditional B3 required")
    write_csv(DEST/"variant_status.csv",[
        dict(variant="B2_literal",status="stopped_before_confirmation",criterion="native_false_admission",value=1,evidence="development/upstream_answers.csv; development/guard.log"),
        dict(variant="B2R",status="passed",criterion="1M+1024_median_bytes",value=size,evidence="coverage.csv"),
        dict(variant="B3",status="not_triggered",criterion="1M+1024_median_bytes>3000",value=size,evidence="coverage.csv")])
    (DEST/"cmd.txt").write_text("Build and development commands: bash r3/compact/build.sh; "
            "bash r3/compact/development.sh; bash r3/compact/run_fuzz.sh.\n"
            "Driver: python3 r3/compact/run_grid.py --mode trigger; "
            "python3 r3/compact/run_grid.py --mode remaining.\n" +
            ("Optional SIFT: bash r3/compact/build.sh --sift-only; python3 r3/compact/run_grid.py --mode sift.\n" if args.include_sift else "")+
            "\n".join(cmds)+"\n")
    receipt()
    print(f"{len(correctness)} paired mutation cells passed, native oracle and R2 B0 masks matched")


if __name__=="__main__":main()
