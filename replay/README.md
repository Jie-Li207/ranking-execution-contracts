# Independent traversal replay

`run.py` checks the baseline SHA-256 seals on the snapshot, query partition, query IDs,
attributes and deletion sample. It regenerates the validated traversal header and
builds two standalone programs using g++ 11 and the original metric wrapper.
Both execute the same saved-index requests. One links the upstream headers and
writes the ordered external IDs and float32 distances. The other verifies every
native answer against this stream, executes each request twice, and requires the
two complete event streams to be identical. Its `--emit-all` switch writes one
little-endian event count and that many 16-byte events per query. Without the
switch only query zero is written, as in E15.

`spec_replay.py` decodes the saved x86-64 index, including bottom rows, upper
rows and internal-to-external labels. Neighbor lists come from the index.
At each independently predicted distance evaluation, the corresponding native
event supplies the SIMD result bits. Every raw event, including each neighbor
and each heap operation, is checked in sequence. For a tied extremum the
allowed set is computed from the modeled heap. A recorded member of this
set determines the subsequent legal tie branch. Each such pop counts once.
All upper reads and final entry vertices are also compared across the three
conditions. `query_checks.csv` identifies the actual sealed query IDs.

There are two pre-specified interpretations of the stop step. The literal IV-A
description pops the closest candidate before testing the beam bound. A
physical priority-queue trace contains only mutations: hnswlib examines the top
candidate and breaks before removal when the bound is exceeded. `mismatches`
includes this strict literal discrepancy, one per exercised termination. Its
full witness list records the absent event, bound, nearest pending distance,
set of tied extrema and the next actual event. `operational_mismatches`
reports the version that tests the top before a physical pop. Neither convention
changes which neighbor list would be read or which answers would be returned.
Any additional event, path or ordered-output discrepancy stops replay and
retains a blocking witness.

Run from a trusted checkout on Linux. Supply `--pool dev` with a private raw
and output directory for development. For confirmation use `--pool confirm`
with the final evidence directory after G0 clearance. File names and command
line arguments are listed by `python3.10 -B replay/run.py --help`. Input snapshots
and native binaries stay outside the release package. Per-condition receipts
record the exact raw file hashes and the code, binary and input binding.
