"""Development-only normal-entry smoke covering every 10M mode on the 100k snapshot."""
import json
import subprocess
from coverage import BUILD,PRIOR,SEED,tables,dump

base=PRIOR/"base.fbin"
index=PRIOR/"100000_20261030.index"
out=BUILD/"development_e13"
for mutation,amount in [("append",16),("soft_delete_permille",10),("filter_append1024_pct",50)]:
    cell=out/f"{mutation}_{amount}"
    cell.mkdir(exist_ok=True,parents=True)
    for binary in ["coverage_oracle","coverage_observer"]:
        subprocess.run(list(map(str,["nice","-n","10","taskset","-c","5",BUILD/binary,index,base,PRIOR/"dev.raw",
                                     PRIOR/"attr.raw",PRIOR/"del100000.raw",100000,SEED,mutation,amount,32,1,cell,"B2R"])),check=True)
    evidence=tables(cell,mutation,amount,"B2R",nq=32,schedule_count=1,scale=100000)
    dump(cell/"development_checks.json",evidence)
    print(mutation,amount,"verified",flush=True)
