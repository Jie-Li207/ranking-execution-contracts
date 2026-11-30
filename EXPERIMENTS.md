# Service and traversal experiment source

These experiments compare the Flat and compact reuse policies under updates and test the traversal specification against native hnswlib events. Baseline implementations are in `baselines/`; shared native adapters are in `outputs/native/` and `outputs/concurrency/`.

| Stage | Entry points | Purpose |
| --- | --- | --- |
| Input and baseline checks | `checks/inputs/`, `tools/reproduce_header_validation.py`, `service/baseline_anchor.py`, `service/gate.py` | Check inputs and native headers, reproduce the baseline anchor and compare ordered IDs and distance bits against fresh searches. |
| Traversal replay | `replay/run.py`, `replay/spec_replay.py` | Capture native events and replay them using independently parsed adjacency lists. [Replay method](replay/README.md) |
| Service experiments | `service/suite.py`, `service/matched_runner.py`, `service/policies.py` | Run the registered service comparisons, touch and capacity ablations, heavy-update workloads and the 10M grid. [Flat certificate layout](flat/README.md) |
| Analysis | `reporting/aggregate.py`, `reporting/hypotheses.py`, `reporting/figures.py` | Aggregate paired schedules, evaluate the registered hypotheses and render figures. |
| Release verification | `checks/verify_release.py` | Check a full results ZIP against its compact companion. |

### Build and inspect the interfaces

The native build uses Linux, Python 3.10, NumPy 1.26.4, pybind11, g++ 11 and unmodified hnswlib 0.8.0. Run these commands from the repository root. Set `HNSWLIB_HEADERS` to the directory containing the pristine seven headers, including `hnswalg.h`. Set `EXPERIMENT_BUILD` to a writable directory outside the checkout and `PYTHON` to the interpreter for the native extensions.

```bash
bash flat/build.sh "$HNSWLIB_HEADERS" "$EXPERIMENT_BUILD/flat" "$PYTHON"
"$PYTHON" -B service/build_guards.py "$HNSWLIB_HEADERS" "$EXPERIMENT_BUILD/guards"
"$PYTHON" -B replay/run.py --help
"$PYTHON" -B checks/verify_release.py --help
```

The `outputs/native/` and `outputs/concurrency/` directories contain C++ and generator source used by the adapters. `checks/inputs/` contains the input and environment verification scripts.

### Running against the sealed inputs

Formal runs require the original vector prefixes, query partitions, saved indices, SQLite templates, original native adapters and historical provenance. Restore the sealed registration to `results/PREREGISTRATION.md` from the experiment results packet. The input and service entry points check the corresponding hashes and verification receipts. The `run_local_*` and service orchestration shell scripts encode the original WSL directory layout. For a different layout, use the underlying Python entry points with explicit paths. Original run commands and machine-specific build identities accompany the results packet.

The header verification script pins its eight generating sources to the dependency tree in this branch's first commit. Use a full Git clone and supply the archived headers, build trees and receipts through the script's command-line arguments. Historical result identifiers and archive member names remain stable when reading existing evidence; source files and entry points use descriptive names.
