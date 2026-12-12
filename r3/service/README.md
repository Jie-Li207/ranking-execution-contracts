# Matched R3 ranking service

This service starts from the R2 single-reader matched adapter, WAL SQLite
template, two native slots, writer protocol, warmup and 4,096-query
partition. E10, E12 and E14 use 20 paired policy orders. E13b takes 5–20.
Use a separate run directory for each experiment, scale and measurement class.
Only launch timed service after confirming the applicable E15 and E11 gates.

The literal FP16 floor in B2 admits an invalid answer in the independent
counterexample. The corrected B2R variant checks the next representable
upper bin endpoint. The native service binary exports its actual variant.
B1 stores exact float32 bounds. B2R uses the shared compact codec, publishes
immutable eligibility ranges for all 15 service writers, and charges its
complete allocated storage. The offline experiments use a growable vector for eligibility changes. The service uses a fixed array for 15 write transactions. Generation counters reset only the logs and map. Reader validation uses the native publication
sequence and the outer index/SQLite transaction sequence from R2.

## Run

Use the previous Python 3.10 environment with hnswlib 0.8.0 and the original
seven headers. Compile into a new directory. Example with WSL, starting at
the R3 project workspace:

```sh
bash r3/service/build_compact.sh python3 work/hnswlib-0.8.0/hnswlib work/runtime/native B2R
bash r3/service/launch.sh python3 work work/runtime/native --artifact . --experiment E10 --mode wsl20 --cpus 0,1,2 --compact B2R --scale 1000000 --snapshot work/data/1000000_20261030.index --gallery work/data/base.fbin --queries work/data/queries.fbin --scratch work/runtime/scratch --oracle-dir work/r3_service_oracles --out outputs/RankingContracts_R3/results/E10/runs/1000000
```

For E12 add `--exact-dir work/r3_exact`. Each
`service_{scale}_u{update}.npz` contains official `query_ids` and exact
`top10[epoch, query, rank]` for all 16 epochs. For E13b pass the new
10M snapshot, source prefix and `--experiment E13b --schedules 20`.
The service prepares and checks the SQLite table before timing. The 100k
E12 run should use the longer identical gallery prefix from base.fbin so it
includes all 3,840 possible appends. Set `--compact unavailable` only when
the variant is independently unavailable and supply the documented reason.

Before timing, the loaded service ABI replays 2,048 confirmation queries at
the base snapshot and after 16 appends plus 256 attribute changes. The
unchanged native binding produces the ordered ID and distance-bit references.
Every newly admitted prior response is checked as well. The raw directory
retains the oracle arrays, actual query rows and per-policy admission masks.

Repeating an identical invocation resumes with integrity-checked raw
evidence. The independent oracle uses the original hnswlib binding in its
actual returned order and separately replays the SQL revisions. Each
completed trial must pass the request checks before the next trial starts.
The immutable oracle cache is keyed by input, snapshot, native library,
verifier hash, request count and update strength. A mismatch writes a
failure witness and stops the directory. After fixing the cause, preserve
the witness and re-run the entire affected experiment in a fresh directory.

Full R2-sized native reservations of +2,000 remain for u=16,64. For
u=256, 15 transactions need +3,840 slots. Version-state reporting uses the
actual instantiated reservation. The matched payload metric charges shared
state, key/snapshot, returned IDs/distances and policy payload. A semantic
policy holds one contiguous float32 matrix and an int32 slot-to-query
array, both charged at their allocated sizes from startup. A cache-bearing
request performs exactly one SGEMV on the active prefix. A tied score selects
the smallest official query row ID. Delta merge reserves and charges the
entire float32 writer destination, scans its published prefix and merges by
(inner product distance, ID). The original graph stays frozen throughout.

## Aggregate

Run `summarize.py --experiment E12 --runs PATH_100k PATH_1M --dest E12_DIR`
or use `E10`, `E14`, or `E13b` with the single corresponding run path.
Run `figures.py budget E10_DIR/paired.csv figures/fig_budget_sweep.pdf` and
`figures.py tradeoff E12_DIR/tradeoff.csv figures/fig_tradeoff.pdf` in a
Python environment with Matplotlib. All schedule intervals use the median of
paired ratios, bootstrapped over schedules with seed 20261030 and 2,000
resamples. Latencies are per-schedule request quantiles, then summarized
across paired schedules. Repeat percentage is the share of requests whose
query has appeared previously in that schedule.

`recording_seconds` measures the full native search-and-record call on misses,
including search, as both return one inseparable native result. It excludes
the SQLite join. `validation_seconds` measures native certificate checks,
including failed checks/retries, and excludes the join. Recorded differences
against Flat are paired per schedule. `join_err_pct` compares revision
vectors with the fresh-native top ten, matching R2. `joined_row_err_pct`
checks IDs and revisions together. `own_id_join_err_pct` checks revisions
against the actual returned IDs. All three are retained.
