# Ranking and Execution Contracts · TKDE artifact map

Paths below are relative to the repository root. The experiment identifiers E10–E20 remain stable across manuscript revisions. The numbered tables below follow the submission. The [R3 and R4 guide](R4.md) describes the native builds, input sources, checksums and historical run directories.

## What to check first

| Comparison | Records and estimator | 1M vectors, 64 MiB, 256 appends per transaction |
|---|---|---|
| **Table IX · main grid** and **Table S11** | E16, **920 runs**. [Policy summaries](results/E16/paired.csv) and [schedules](results/E16/schedules.csv). Report each policy’s marginal median hit rate. | Sized `compactNT` 44.32% and `flatSo` 30.99%. Subtracting the medians gives **+13.33 pp**. Paired speedup **1.053 [1.015, 1.075]**. |
| **Table X · ablation** and **Table S10** | E18, **240 runs** in a separate experiment. [Contrasts](results/E18/ablation.csv) and [schedules](results/E18/schedules.csv). Compute the target minus reference hit rate within each of 20 matched schedules, then take the median. | `both changes vs sparse Flat` gives **+13.43 pp** (13.427734375). Paired speedup **1.053 [1.008, 1.076]**. |

[aggregate.py](reporting/aggregate.py) forms the comparisons. Each service schedule has 4,096 requests and 15 writer transactions. Pair by seed within a cell, bootstrap 20 schedules with 2,000 draws and use the median of paired speed ratios. Run `python -B scripts/check_records.py` to check the archived summaries against the published schedules. This uses the aggregation code without loading the omitted request arrays.

## Main tables and figures

### Tables I–IV · retrieval stages

| Item | Record, fields and selection |
|---|---|
| Table I | Five contracts, admissibility conditions and fallbacks. See [directed objective](work/directed_objective_core.py), [strict guard](work/audit_strict_guard.py), [ordered comparison and cache scope](work/contract_checks.py), [budget cache](work/budget_cache.py) and [snapshot validation](r3/service/snapshot_index.hpp). This is an analytical table. [setprefix_check.py](scripts/setprefix_check.py) enumerates the non-nested witness from Section S1. |
| Table II | [transfer.json](evidence/operator/transfer.json) gives `superglobal` (`n`, `lost`, `gained`, `delta_pp`), `beta_checks`, `clean[].full_minus_initial_pp` and `SG0_delta_pp`. For diffusion use `diffusion` at depth 1,000, fields `full_map_pct`, `split_map_pct`, `top1_changes` and `set10_changes`. [The gallery-only control](work/audit_cohort_partitions.py) uses a fixed gallery. For the prefix bound, read `latency[].median_ms` by dataset, backend and plan. Pool three repetitions of 64 queries at B=5 for WikiDiverse and three repetitions of the 128 primary queries in the native repeat. |
| Table III | [cohorts.json](evidence/operator/cohorts.json) joins `rev7/cohort_controls_summary.json` with `rev7/consumer_summary.json` by `threshold` (λ). Use the unpermuted, unseeded float64 runs. `full_R5_pct` and `split_R5_pct` compare 1,024 versus 16 × 64. The three count columns are `top1_changes`, `top10_set_changes` and `joined_type_changes`. |
| Table IV | [objectives.json](evidence/operator/objectives.json), also Table S1. In `objectives` select `dataset`, `B` and `method`, then read `recall_pct` and `exclusion_pct`. The author3 threshold is 0.6. The controls use K=10, PageRank α=0.85 and the evaluation partition. In `slices` use `n` and 100 × `delta.mean`, `delta.lo`, `delta.hi` for the byte-deduplicated and unseen-entity controls. `fast128_B5_delta_pp` holds the three adapted FAST-MEL runs (seeds 101–103, 256 queries at B=5). |
| Fig. 1 | [Wisconsin witness](evidence/operator/figure1_certificate.json), query 1908. Read `gold_root_score`, `optimal_set[].incoming_weight`, `optimal_value` and `forced_first_value`. |
| Fig. 2 | Conceptual data flow for the guards in Table I. The 1.55 kB example uses the 1M compact entry below. |

[operator_tables.py](scripts/operator_tables.py) reconstructs these summaries from the [operator archive](https://github.com/Jie-Li207/ranking-execution-contracts/releases/download/research-artifact/retrieval-contracts-operator-results.zip). Its SHA-256 is `c003c03940626a03e8d8f9e8b6dfb3d6ba25fd67354ef3934f2be1ca88ea50e3`. The archive's older display numbers belong to an earlier revision. Keep the archive outside the checkout and pass its path as the script's positional argument. The script verifies the hash before reading any member.

### Tables V–VIII · conformance, coverage and compression

| Item | Record, fields and selection |
|---|---|
| Table V | [E15 conformance](results/E15/conformance.csv) on hnswlib 0.8.0. Sum `events` and `violations` by `scale` and `check` across conditions. `P1_R0_order` and `P1_candidate_pop` count the same positions. Sum candidate and result pushes for the heap row, and distance and neighbor events for the scan row. P3 uses `P3_a_prefix`, `P3_b_prune_rewrite` and `P3_delete_neighbor_bytes`. In [E20 replay](results/E20/replay.csv) sum `events_compared` for **45,875,660**. `operational_mismatches` and `p4_path_mismatches` are zero. `literal_terminal_pop_gaps` records the original specification failure, 2,048 per condition. |
| Table VI · append coverage | [E11](results/E11/coverage.csv) for T2I 100k and 1M (`engine=hnswlib`) and [E13](results/E13/coverage.csv) for 10M. Use `mutation=append` and select `scale`, `amount` and `variant`. Read `coverage_pct` = 100 × `admitted` / `total` and `false_adm`. `B0` = Beam, `B1` = Narrow, `B2R` = Compact. The 1M Flat and Tiered rows come from the [earlier run](evidence/earlier_round/E1_E5_measured_wsl.csv), `dataset=t2i`, `policy=Flat` or `Tiered`. |
| Table VII · certificate cost | Use the Table VI sources at +1,024. Entry kB = `cert_bytes_median` / 1,000 and validation µs = `val_us_median`. For coverage select `soft_delete_permille` at 1 / 10 and `filter_append1024_pct` at 50. The Flat and Tiered rows only cover adjacency changes. [E11 byte components](results/E11/size_breakdown.csv) separate `header_bytes_median`, `r0_bytes_median`, `tau_bytes_median` and `eligibility_bytes_median`. |
| **Table VIII · FP16 vs bfloat16** | [100k SIFT and T2I](bf16_check/summary_100k_3seed_sift_t2i_fp16_vs_bf16.csv) at `append_amount=1024`, three builds. Read `B1_mean_coverage_pct`, `FP16_mean_coverage_pct` and `BF16_mean_coverage_pct`. For [1M appends and filters](exp_1m_bitset/summary_100k_1m_bitset_and_bf16.csv) use `coverage_pct` by `condition` and `variant` (`B1`, `B2R`, `B2R_BF16`). [E11 saturation diagnostic](results/E11/sift_quantization.csv) records `proved_overflow_by_native_10th_distance`. |
| **Table VIII · 1-bit deletion bitmap** | In the [deletion records](exp_1m_bitset/summary_100k_1m_bitset_and_bf16.csv) compare `B2R` and `B2R_BIT` for `del_1` / `del_10`. Use `validation_median_qmed_us`, the median across queries of the 20-schedule per-query medians. At 1M the times change from 59.30 to 21.25 µs and from 94.64 to 22.00 µs. The bitmap occupies 125,512 bytes. Both Table VIII studies together cover 67,584 query pairs with zero false admissions. See the [drivers and regression instructions](exp_1m_bitset/README.md). |
| Fig. 3 | [service_figures.py](scripts/service_figures.py) reads the Table VI files. The 100k curves use the median across the three individual builds. Supplement Table S3 reports means. |

The [FP16 regression](r3/compact/witness.cpp) and [native record](results/E11/development/native_witness.csv) retain the failed rounded-threshold variant. For seed 3, `floor` < `append_distance` < `tau`, `answer_equal=0`, `B2=1` and `B2R=0`. See also the [reference witness](results/E11/development/reference_witness.csv), [blocked cells](results/E11/literal_blocked.csv) and [amendment](results/R3/B2_AMENDMENT.md).

### Tables IX–XIV · service and registered outcomes

For every service table select the displayed `scale`, `append_per_txn` and `budget_mib`. Use `status=verified` for measured values. Full invalidation is `global`. The ratio and interval against it are `speedup_vs_full`, `ci_full_lo`, `ci_full_hi`. The no-cache denominator is separate. A policy with insufficient space is marked `N/A`.

| Item | Record, fields and selection |
|---|---|
| Table IX · main grid | [E16](results/E16/paired.csv) 920 runs, [E17](results/E17/paired.csv) 240 high-write runs and [E19](results/E19/paired.csv) 400 verified 10M runs. Select `flatSo`, `compact` and `compactNT` with `guard_capacity=sized`. The last two represent Compact and Cmp*. Compare Cmp* against sparse Flat via `speedup_vs_flatSo`, `ci_flatSo_lo` and `ci_flatSo_hi`. Read `hit_pct` separately for each policy. |
| Table X · memory and ablation | Offline `shared_bytes` at +1,024 from the Table VI sources. For service use `state_total_bytes` in [E16](results/E16/state_breakdown.csv) at 256 appends and [E19](results/E19/state_breakdown.csv) at 16 appends, both 64 MiB. Divide by 1,048,576 for MiB. The 10M 8-byte Flat requirement is 80,016,000 bytes, so the 20 N/A schedules are excluded from measured runs. For [E18](results/E18/ablation.csv) use `contrast`, `hit_delta_pp`, `speedup`, `ci_lo`, `ci_hi`. See the separate estimators above. |
| Table XI · Zipf | [E14](results/E14/paired.csv) by `alpha` and append count. Read `realized_repeat_pct`, full-invalidation ratios for `footprint` and `compact_beam_optimistic`, and `speedup_vs_footprint` with `ci_fp_lo` and `ci_fp_hi` for the Compact / dense Flat comparison. |
| Table XII · heavy writes and 10M | [E17](results/E17/paired.csv) and [E19](results/E19/paired.csv) at the displayed cell. Read `hit_pct`, `p95_ms`, `writer_wall_pct` and `state_total_bytes` / 1,048,576 for `flatSo` and sized `compactNT`. |
| Table XIII · transparent and non-transparent policies | [E12](results/E12/tradeoff.csv), 256 appends, 100k/16 MiB or 1M/64 MiB. Use `footprint`, `compact_beam_optimistic`, `beam_optimistic`, `geometric`, `semantic98` and `delta_merge`. Read the full-invalidation ratio, `id_drift_pct`, `join_err_pct` and `recall10_exact`. The 1M native and transparent service **Recall@10 = 0.93234** (0.93233642578125). |
| Table XIV · H7–H14 | [Preregistration](results/PREREGISTRATION.md) and [outcomes](results/hypotheses.csv) keyed by `hypothesis` with `verdict`, `scope`, `evidence` and `csv_rows`. H7, H8, H10, H11 and H12 held. H9, H13 and the original literal H14 were refuted. The corrected stop test passes E20. |
| Figs. 4 and 5 | [service_figures.py](scripts/service_figures.py) uses E16/E17 paired ratios, intervals and hits for the 1M crossover, and E12 speedup and ordered ID drift for the 1M trade-off. |

**Section IV-A, 10M before updates.** [E13 recall](results/E13/recall.csv) reports `total_overlap` / `total_labels` = 17,661 / 20,480 = **0.86235**. Sum `overlap_at_10` in [recall_per_query.csv](results/E13/recall_per_query.csv). See the [E13 build logs](results/E13/build/), including [build identity](results/E13/build/build_identity.json), [compile log](results/E13/build/compile.log) and [ground truth](results/E13/build/ground_truth.json). This run is separate from the E13 service grid and from the 1M recall in Table XIII.

## Supplement tables

| Table | Source and reading rule |
|---|---|
| Table S1 | [Objective controls](evidence/operator/objectives.json), Table IV including `joint_calibrated`. |
| Table S2 | [E15](results/E15/conformance.csv), each P1 and P3 check separately by scale. |
| Table S3 | [T2I 100k and 1M](results/E11/coverage.csv), [earlier Flat and Tiered](evidence/earlier_round/E1_E5_measured_wsl.csv), [10M](results/E13/coverage.csv). Mean `coverage_pct` over three seeds at 100k. |
| Table S4 | [SIFT 100k](results/E11/coverage.csv), `engine=hnswlib-SIFT`. Same three-seed aggregation. |
| Table S5 | Table X offline and service state. [E16](results/E16/state_breakdown.csv) and [E19](results/E19/state_breakdown.csv) distinguish version, shadow, map, log, eligibility and control bytes. |
| Table S6 | [E10 1M budget scan](results/E10/paired.csv), `speedup_vs_full`, `speedup_vs_footprint`, their intervals and `hit_pct`. |
| Table S7 | [E12](results/E12/tradeoff.csv), Table XIII including the remaining budget cells. |
| Table S8 | [E14](results/E14/paired.csv), Table XI by Zipf exponent. |
| Table S9 | [E13 10M service](results/E13/paired.csv), same columns as S6 plus `status`. Coverage and native recall use the separate files above. |
| Table S10 | [E18 ablation](results/E18/ablation.csv), all contrasts and paired median hit-rate differences. |
| Table S11 | [E16 main grid](results/E16/paired.csv), Table IX plus `entry_bytes_median`, `state_total_bytes` and `guard_resets`. |
| Table S12 | [E17 heavy writes](results/E17/paired.csv) and [E19 10M](results/E19/paired.csv), ratios as in IX and latency, state and writer share as in XII. |
| Table S13 | [H7–H14](results/hypotheses.csv), Table XIV. The 10M dense array is `state_versions_bytes` = 40,065,536 before control bytes. |

## Section S8 · provenance and omitted files

[Input hashes](results/G0/inputs/input_hashes.csv) give the measured and expected SHA-256 values, paths and sizes. The [header audit](results/G0/header_audit/header_sha256.csv) and [deployed guards](results/G0/header_audit/deployed_guards/header_sha256.csv) distinguish the official, instrumented and regenerated headers. [R3 inputs](results/R3/input_audit.csv), the [archive manifest](results/archive_manifest.csv) and [omitted payloads](results/omitted_payloads.csv) link public records to original archive members. See [acquisition and rebuild instructions](R4.md) for data and index construction. The raw vectors, indexes, per-request arrays, build products and manuscripts are excluded from this tree.
