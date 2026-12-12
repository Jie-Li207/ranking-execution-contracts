# E13 execution

From the Windows repository root, use the same command for first launch and recovery:

    python -B r3/e13/pipeline.py --wait

This driver requires the full upstream run receipts in the separate output tree under `outputs/RankingContracts_R3/results/`. The published CSV summaries alone cannot satisfy those gates. The process waits for E10, E12 and E14’s completed run receipts and aggregate tables. It rechecks the paired schedule grids and E15 evidence before launching any 10M jobs. Current state, exact first/resume commands, and stage logs are in `work/r3_build/e13_pipeline`. The process takes a per-task lock. No system scheduler or background service is installed.

The driver calls the native Ubuntu-22.04 builder with M=16, efConstruction=200, seed=20261030 and one thread. At four million vectors it verifies its graph checkpoint, every stored external label and RNG state before continuing. It hashes the frozen public prefix and all seven upstream headers. The final snapshot is checked for its serialized layout, levels and all ten million labels. Windows CUDA then computes the exact top-10 for the original 2,048 confirmation rows. The build, exact reference, E13a and E13b all verify the same content digests. The production entry uses 20 paired schedules and the recovered original guest’s ext4 SQLite scratch at `work/runtime/scratch`.

The production entry points verify the complete E14 paired grid and E15 gates before invoking the 10M engine. E13a runs pristine hnswlib and the selected instrumented adapter sequentially on the same frozen snapshot. Each cell records all 2,048 cached and fresh answers in the original upstream binary layout, all admission decisions and per-query warm validation timings for 20 paired schedules. The final summary includes Flat and Tiered only on their published append-only, unfiltered domain. Out-of-scope cells are identified in `contract_scope.csv`. Native recall uses the base answers from the unfiltered +16 condition before the update and exhaustive exact top-10 in the same hashed query order.

From the repository root, in WSL2:

    bash r3/e13/build.sh
    python3 r3/e13/inputs.py work/large/input work/data
    python3 r3/e13/coverage.py --selected B2R
    python3 r3/e13/service.py --selected B2R

Use the corrected B2R only after the E11 correctness and size gates are signed off. A production run applies the digests for the full fbin and snapshot from `results/E13/build/snapshot.json` and uses 10,000,000 base vectors, 2,048 confirmation queries and one shared snapshot. The data prep writes 10,016,384 deterministic attribute bytes and a seeded nested 100,000-label uint32 deletion draw. No snapshot, raw vector or database is written inside the result bundle.

E13b reuses the paired R3 service runner and its independently built pristine search/SQLite oracle. The default is 20 schedules, with 64/128 MiB budgets at 16/64 inserts per transaction. The runner builds the actual 10M-row database. If an actual time limitation requires 5–19 schedules, its reason must be supplied and is retained with the number completed. Each run is resumable using its original evidence and hashes. The service report records the backing filesystem used for SQLite.
