# Table VIII replication

The [T2I results](summary_100k_1m_bitset_and_bf16.csv) cover nine conditions with 2,048 confirmation queries each. The [three-build results](../bf16_check/summary_100k_3seed_sift_t2i_fp16_vs_bf16.csv) cover two datasets, four append counts and three seeds. The two grids contain 67,584 cached/fresh pairs altogether. Count each pair once across the policies. Table VIII displays the 1,024-append rows from the three-build grid.

| Table VIII column | T2I conditions | Three-build append grid |
|---|---|---|
| Narrow | `B1` | `B1_mean_coverage_pct` |
| FP16 | `B2R` | `FP16_mean_coverage_pct` |
| BF16 | `B2R_BF16` | `BF16_mean_coverage_pct` |
| Log and bitmap | `B2R` and `B2R_BIT` | No deletion timings |

Use `coverage_pct` for T2I admission rates and `validation_median_qmed_us` for deletion latency. The latter takes the median across 20 schedules for each query and then the median across queries. The pooled median in `validation_median_all_us` is a separate diagnostic. Append and fixed-filter controls use five timing schedules. Suffixes `del_1` and `del_10` mean 0.1% and 1% deletions. Both filters use 1,024 appends.

The deletion-only guard scans delta-coded candidate IDs against one bit per reserved slot. At 1M, 1,004,096 bits occupy 125,512 bytes. `shared_state_bytes` covers the full policy state. The harness retains both encoded bound arrays to compare policies on identical queries and charges one array per policy in `median_cert_bytes`. In the [100k encoder](../bf16_check/compact.hpp), the compact slot named `B2R` stores bfloat16. The [three-build driver](../run_bf16_check.py) joins its counts to FP16 and Narrow from [E11](../results/E11/coverage.csv) by dataset, seed and append count.

## Native FP16 regression

Run these commands at the repository root on x86-64 Linux with Python 3.10 and GCC 11 or compatible tools. The build downloads the pinned hnswlib 0.8.0 source if absent. The [regression test](../scripts/table_viii.py) requires no benchmark data.

```bash
bash outputs/native/compile.sh
python3 scripts/table_viii.py --hnswlib work/hnswlib-0.8.0
```

The [fixture](../r3/compact/witness.cpp) builds a 1,024-node index, then replays seed 3 in separate upstream and instrumented binaries. For vertex 67 the new distance 0.875150024891 exceeds the FP16 floor 0.875 but falls below the true bound 0.875320076942. Rank one changes from 26 to 1024. The test requires identical native outputs from both binaries, a false admission under the literal floor and a rejection under the upper-bin check. See the [recorded witness](../results/E11/development/native_witness.csv).

## Rebuild the grids

[Native input preparation](../outputs/native/reproduce.sh) acquires the T2I prefix and SIFT data and builds the snapshots. It also runs the earlier native baseline. The preparation needs NumPy and h5py. Compare local snapshots with the [R3 SHA-256 manifest](../results/R3/input_audit.csv), using `work` in place of the archived `prior/work` prefix. When the E11 inputs already exist, pass their common parent as `--inputs`. It must contain `data/` for T2I and `sift/` for SIFT, each with the seeded indexes, `base.fbin`, `confirm.raw`, `attr.raw` and the relevant deletion lists.

```bash
bash outputs/native/reproduce.sh
python3 run_bf16_check.py --hnswlib work/hnswlib-0.8.0 --inputs work --out work/bf16-runs > work/bf16.csv
python3 run_1m_bitset_and_bf16.py --hnswlib work/hnswlib-0.8.0 --inputs work --out work/bitmap-runs > work/bitmap.csv
```

Choose a fresh output directory for each run. Each case regenerates the oracle with upstream headers, checks both searches against it and keeps raw CSVs locally. Timing results depend on the machine and load. To recompute just the summaries from these raw CSVs, run

```bash
python3 run_bf16_check.py --summarize work/bf16-runs
python3 run_1m_bitset_and_bf16.py --summarize work/bitmap-runs
```
