# Flat certificates

The service imports `tkde_flat.Index(path, dim, metric, capacity, ef, True, sparse, map_slots, version_capacity=0)`. All writes append new labels, as in the original Flat8 service. A positive final argument allocates a separate dense version array of that length. The native HNSW index retains its own capacity. The 10M H7 dense array has 10,016,384 elements.

`query(q, k, True)` and `record(q, k)` both return the native ordered IDs, native float32 distances and one contiguous uint32 certificate. `valid(cert)` and `validate(q, cert)` check the certificate for its recorded query within the same index instance. The original transaction protocol chooses when to validate. The service caches the certificate alongside the query key. `append(vectors, labels)` changes the snapshot. `entry()` returns the current global entry ID and maximum level.

Every certificate stores two uint32 header words followed by one pair of uint32 words per distinct read vertex. Word 0 is the complete entry ID. The low eight bits of word 1 contain the complete maximum level, and the upper 24 bits hold the sparse table generation. The code checks level and generation bounds before publication. An append that cannot publish marks the index unusable, so an old certificate cannot become valid through wraparound. Every missing sparse key reads as version zero. On insertion of a missing key into a full table, the writer increments the generation, clears the table and starts a fresh version namespace. The dense array never resets. A node version overflow also invalidates the instance.

Both representations instrument the same two upstream adjacency accessors and the same before/after ordered-list test as Flat8. Only modified, previously existing neighbor lists receive a version increment. Full searches and appends take the native read/write lock. Optimistic validation reads an atomic published entry/level/generation and atomic version words between sequence observations. It never reads mutable HNSW state or acquires the read lock. The service's outer transaction clock is responsible for consistency across the SQL join.

`state_breakdown()` itemizes allocated dense words or sparse key/value slots plus the fixed version registry, atomic publication fields and index hook pointer. `version_bytes()` returns their sum. The outer service clock adds eight bytes for optimistic policies. `log_resets()` returns the generation. Request scratch and index storage use the baseline accounting boundary. Charge a serialized certificate as `cert.nbytes` in addition to the normal cache key/answer payload.

Build under Ubuntu 22.04 using the baseline Python environment and compiler.

```bash
bash flat/build.sh "$UPSTREAM" "$PRIVATE_FLAT_BUILD" "$PYTHON"
"$PYTHON" -I flat/build_receipt.py "$UPSTREAM" "$PRIVATE_FLAT_BUILD" results/G0/header_audit/flat_build.json
"$PYTHON" -I flat/dev_parity.py --data "$BASELINE_DATA" --flat8 "$FLAT8_SO" --flat "$FLAT_SO" --output results/G0/flat_development
```

The development checker independently compares all 256 query certificates with Flat8, verifies ordered IDs and float32 bits against unmodified hnswlib, exercises the service API under both policy names for each representation, and forces sparse resets with a two-slot map.
