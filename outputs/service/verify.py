"""Independent native request and SQLite join verification outside the timed interval."""
import json
import sqlite3
from collections import Counter

import numpy as np


def fresh_joins(scale, update, id_arrays):
    """Look up fresh native IDs on new SQLite snapshots; batches are divided by epoch."""
    keys = [np.unique(arr) for arr in id_arrays]
    with sqlite3.connect(":memory:") as db:
        db.execute("create table record(id integer primary key,revision integer not null)")
        # Only queried keys are materialized. PK-only lookups cannot observe other rows.
        all_keys = set(int(i) for arr in keys for i in arr)
        db.executemany("insert into record values(?,0)", ((v,) for v in all_keys if v < scale))
        maps = []
        for epoch, ids in enumerate(keys):
            if epoch:
                start = scale + (epoch - 1) * update
                db.executemany("insert into record values(?,?)",
                               ((v, epoch) for v in range(start, start + update) if v in all_keys))
                low = epoch * 7919 % max(1, scale - 256)
                db.execute("update record set revision=? where id>=? and id<?", (epoch, low, low+256))
            mapping = {}
            for i in range(0, len(ids), 500):
                batch = ids[i:i + 500].tolist()
                marks = ",".join("?" for _ in batch)
                mapping.update(db.execute("select id,revision from record where id in ("+marks+")", batch))
            if len(mapping) != len(ids):
                raise ValueError("Missing fresh SQLite key")
            maps.append(mapping)
    return maps


def verify_all(args, rows, queries, extra, native, canonical):
    results = []
    for update in sorted({r["config"]["update"] for r in rows}):
        related = [r for r in rows if r["config"]["update"] == update]
        steps = (args.requests - 1) // 256
        idx = native(args.snapshot,"ip",200,args.scale,128)
        needed = [set() for _ in range(steps + 1)]
        for row in related:
            with np.load(args.out / (row["label"] + ".npz")) as z:
                epochs, trace = z["epochs"], z["trace"]
                if len(trace) != args.requests or np.any(epochs < 0) or np.any(epochs > steps):
                    raise ValueError("Invalid epoch or request count")
                for e in range(steps + 1):
                    needed[e].update(trace[epochs == e].tolist())
        query_ids = [np.array(sorted(keys),dtype=np.int32) for keys in needed]
        id_epochs, dist_epochs = [], []
        for epoch in range(steps + 1):
            if epoch and update:
                start = (epoch - 1) * update
                idx.add_items(extra[start:start+update], np.arange(args.scale+start,args.scale+start+update), num_threads=1)
            if len(query_ids[epoch]):
                ids, dist = canonical(*idx.knn_query(queries[query_ids[epoch]], k=10, num_threads=1))
            else:
                ids, dist = np.empty((0,10),np.uint64),np.empty((0,10),np.float32)
            id_epochs.append(ids)
            dist_epochs.append(dist)
        ids, dist = np.concatenate(id_epochs), np.concatenate(dist_epochs)
        maps = fresh_joins(args.scale, update, id_epochs)
        revisions = np.array([[maps[e][int(v)] for v in answer] for e, epoch in enumerate(id_epochs)
                              for answer in epoch], dtype=np.int32)
        offsets = np.r_[0, np.cumsum([len(a) for a in query_ids])]
        lookup = np.full((steps+1,len(queries)),-1,np.int32)
        for e, keys in enumerate(query_ids):
            lookup[e, keys] = offsets[e] + np.arange(len(keys))
        np.savez_compressed(args.out / f"oracle_update{update}.npz", ids=ids, distances=dist, values=revisions,
                            epoch_offsets=offsets, query_slots=np.concatenate(query_ids))
        for row in related:
            with np.load(args.out / (row["label"] + ".npz")) as z:
                epoch, query = z["epochs"], z["trace"]
                if len(query) != args.requests or np.any(epoch < 0) or np.any(epoch > steps):
                    raise ValueError("Invalid epoch or request count")
                slot = lookup[epoch,query]
                if np.min(slot) < 0:
                    raise ValueError("Missing per-snapshot native replay")
                expected_ids = ids[slot]
                wrong_ids = np.any(z["ids"] != expected_ids, axis=1)
                expected_bits = np.ascontiguousarray(dist[slot], dtype=np.float32).view(np.uint32)
                actual_bits = np.ascontiguousarray(z["distances"], dtype=np.float32).view(np.uint32)
                wrong_dist = np.any(actual_bits != expected_bits, axis=1)
                wrong_values = np.any(z["values"] != revisions[slot], axis=1)
                times = z["latency_seconds"]
                if not np.all(np.isfinite(times) & (times > 0)):
                    raise ValueError("Invalid request timings")
                if not np.allclose(np.quantile(times,[.5,.95,.99])*1000,
                                   [row[k] for k in ("p50_ms","p95_ms","p99_ms")]):
                    raise ValueError("Latency mismatch")
                info = dict(label=row["label"], requests=args.requests,
                            wrong_ids=int(wrong_ids.sum()), wrong_distance_bits=int(wrong_dist.sum()),
                            wrong_join_values=int(wrong_values.sum()),
                            wrong_join_rows=int((wrong_ids | wrong_values).sum()),
                            snapshot_counts=dict(Counter(map(int, epoch))))
                results.append(info)
                if len(row["updates"]) != steps or row["peak_auxiliary_payload_bytes"] > row["config"]["bytes"]:
                    raise ValueError("Incomplete writes or exceeded budget")
                if row["policy"] in ("none","global","footprint","beam_optimistic","beam_pinned") and (
                    info["wrong_ids"] or info["wrong_distance_bits"] or info["wrong_join_values"]):
                    (args.out / "verification_failed.json").write_text(json.dumps(info, indent=2))
                    raise ValueError(f'Exact replay differs for {row["label"]}')
    (args.out / "verification.json").write_text(json.dumps(results, indent=2))
    return results
