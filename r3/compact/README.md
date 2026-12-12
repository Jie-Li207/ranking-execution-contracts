# E11 compact certificates

The R2 seven-header hash-pinned instrumenter is in outputs/native/instrument.py.
instrument.py runs it on a private copy of hnswlib 0.8.0, adds a read-only push
observation at hnswalg.h's native candidate queue insertion and records the entry
vertex. Candidate eligibility is retained even if a pushed vertex was itself
ineligible or was subsequently evicted.

## Guard representations

The baseline B0 uses the existing R2 beam validator. B1 uses the same native bounds,
entry, append logs and prune counters. Its eligibility records include the entry
and all candidate queue pushes, deduplicated by internal vertex ID.

For compact B2R, rows are sorted by ID. Each row has unsigned LEB128 encodings
of the ID delta, recorded layer version and prune version. A parallel uint16
array stores each bound rounded toward negative infinity to IEEE binary16.
For a changed row validation uses the upper end of this quantization cell,
including when the recorded finite bound was exactly representable. An infinite
comparison bound rejects a grown row. This is conservative for original
positive infinity and finite overflow. The monotonicity implication follows
because accepted finite comparisons have d at least the upper endpoint and hence
at least the original bound. The original B2 literal comparison fails this
implication, as shown in the development fixtures.

The eligibility recording is a writer epoch and a sorted unsigned-LEB128 set of
all pushed vertices plus the entry. Each changed eligibility ID since the writer
epoch is checked by binary search. The decoded array is scratch space for a
single validation invocation. The shared change vector is charged by its real
capacity, and its vector header is included. B0/B1 retain the dense R2 counter
array. As in R2, mixed fuzz conservatively increments eligibility versions on
every attribute update, including an update that happens to preserve a predicate.

## Measurement

From the repository root in WSL2, with the native datasets, baseline oracle files and build dependencies prepared:

    bash r3/compact/build.sh
    bash r3/compact/development.sh
    bash r3/compact/audit_witness.sh
    bash r3/compact/run_fuzz.sh
    python3 r3/compact/run_grid.py --mode trigger
    python3 r3/compact/run_grid.py --mode remaining
    python3 r3/compact/release.py

E11 scores both base and fresh searches with separate executables. One uses
original pinned headers. The other checks every original answer's 10 ordered
label values and all 10 distance bit patterns, then compares every admitted
cached/fresh pair. Rows in queries.csv.gz map to the original confirmation
row order in confirm_ids.txt. After mutation every B0 bit is cross-checked
with the previous release's matching query bit. Growth/deletion/filter
scenarios are independent reloads of the snapshot. Deletion scenarios use
the same original allow-all callback on the pristine and changed state.
Filters are the original attr<5 and attr<2, under the same predicate before
and after 1,024 appends.

The validation timing core is WSL logical CPU 2. A full recorded-decision
warmup precedes 20 paired schedules. Each schedule shuffles variant order and
query order using mt19937(20261030 + schedule). Each check is timed separately.
The main validation statistic is the median of the 20 schedule medians; every
individual time and policy position is present in timings.csv.gz. The underlying
record and validation use native float32 metric dispatch with original compiler
flags. Answers and per-query guard details persist outside the timing loop.
This is a WSL2 pinned-core measurement on a shared Windows host. The native
development-fuzz job occupied logical CPU 9 concurrently with part of the
early T2I work. No formal service timing was run during T2I validation.

Sizes follow R2's logical packed certificate accounting for offline coverage:
the cached answer, query key and allocator slack are excluded. The compact header
is 24 bytes (4-byte entry ID, 8-byte writer epoch, three 4-byte encoded lengths).
R0 includes the two dependency counters per row. B0's last component holds
all evaluated eligibility records, B1's records hold only entry/candidate
eligibility, and B2R's holds that set's encoded IDs. Size percentiles use linear
interpolation; each component has its own distribution and its median need not
sum to the median total. The service accounts separately for its actual data
structures/capacities, including cached keys and the query.

## Native rounding witness

The development fixture uses deterministic, near-unit float32 vectors in 200
dimensions, the inner product metric, M=16, efConstruction=200, search ef=128
and k=10. hnswlib builds the graph and performs the insertion. Neither binary
edits adjacency by hand. The witness search terminates at the first false
admission and the pristine executable replays that fixed append. All 16 old
adjacency changes are ordinary bottom-layer tail appends of ID 1024; the
unmodified original read-back lists are in changed_lists_upstream.csv. One
changed list, vertex 67, was read on the original search. Its prune counter
remains unchanged and both entry replays give vertex 281. The candidate's
distance falls strictly between the stored lower endpoint and the true bound,
so the full-precision check rejects and the literal B2 comparison accepts.
IDs and floating-point bit patterns are in upstream_answers.csv. The original
and observed executables agree on both full ordered outputs. This establishes
a false admission for the literal codec under normal upstream insertion, before
using any benchmark confirmation or service queries.

The unchanged upstream search has the admission comparison in hnswalg.h:395
and the candidate insertion at line 399. The independent reference has a
deterministic heap recorder and an independent sorted-list fresh traversal; the
regression fixture changes a single old list by appending the new ID, has a
fixed upper layer and uses the strict bound. reference_witness.csv reports
its result. The complete E15 trace and mutation coverage has its own directory.
