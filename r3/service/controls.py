"""Policy-specific payloads and Linux worker placement for matched native runs."""
from concurrent.futures import ThreadPoolExecutor
import os
import sqlite3
import threading

import numpy as np


class SemanticMatrix:
    """Maintain dense slots and account exactly for the backing matrix and slot IDs."""
    def __init__(self, count, dim, official_ids):
        self.vectors = np.empty((count, dim), np.float32)
        self.keys = np.empty(count, np.int32)
        self.size = 0
        self.slots = {}
        self.official_ids = official_ids

    @property
    def nbytes(self):
        return self.vectors.nbytes + self.keys.nbytes

    def best(self, unit, threshold):
        if not self.size:
            return None
        scores = self.vectors[:self.size] @ unit
        best = scores.max()
        if best < threshold:
            return None
        tied = self.keys[:self.size][scores == best]
        return int(tied[np.argmin(self.official_ids[tied])])

    def put(self, key, unit):
        slot = self.slots.get(key)
        if slot is None:
            slot = self.size
            self.slots[key] = slot
            self.size += 1
        self.vectors[slot] = unit
        self.keys[slot] = key

    def drop(self, key):
        slot = self.slots.pop(key)
        self.size -= 1
        if slot != self.size:
            self.vectors[slot] = self.vectors[self.size]
            other = int(self.keys[self.size])
            self.keys[slot] = other
            self.slots[other] = slot


class Controls:
    def __init__(self, queries, gallery, extra, policy, update, cap, official_ids):
        self.queries = queries
        self.gallery = gallery
        self.extra = extra
        self.policy = policy
        self.update = update
        self.semantic = policy in ("semantic98", "semantic95")
        self.approximate = self.semantic or policy == "geometric"
        self.threshold = 0.98 if policy == "semantic98" else 0.95
        # Fixed allocation and full charging avoid hidden spare capacity.
        # 144 B is entry_bytes for key/snapshot, ten uint64 IDs and ten float32 distances.
        dim = queries.shape[1]
        self.matrix = SemanticMatrix(min(len(queries), cap // (144 + 4*dim + 4)), dim, official_ids) if self.semantic else None
        self.unit = None

    def unit_vector(self, qi):
        q = self.queries[qi]
        norm = np.linalg.norm(q)
        return q / norm if norm else q

    def lookup_key(self, cache, qi):
        if not self.semantic:
            return qi
        self.unit = self.unit_vector(qi)
        return self.matrix.best(self.unit, self.threshold)

    def record(self, result, qi, epoch):
        if self.policy == "geometric":
            returned = self.gallery[result[0]].astype(np.float64)
            distances = 1.0 - returned @ self.queries[qi].astype(np.float64)
            return (*result, float(np.max(distances)), epoch * self.update)
        return result

    def admitted(self, payload, qi, epoch):
        if self.semantic:
            return True
        radius, start = payload[2:]
        added = self.extra[start:epoch * self.update]
        if len(added) == 0:
            return True
        distances = 1.0 - added.astype(np.float64) @ self.queries[qi].astype(np.float64)
        return bool(np.min(distances) > radius + 1e-5)


class ExecutionPlacement:
    def __init__(self, cpus, config):
        self.cpus = cpus
        self.readers = config["clients"]
        self.join_count = config["join_slots"]
        self.log = []
        self.connections = []
        self.lock = threading.Lock()
        self.local = threading.local()
        self.counts = {"reader": 0, "writer": 0, "sqlite": 0}

    def pin(self, role, offset):
        with self.lock:
            position = self.counts[role]
            self.counts[role] += 1
            if self.cpus:
                os.sched_setaffinity(0, {self.cpus[offset + position]})
            self.log.append(dict(role=role, tid=threading.get_native_id(),
                                 cpus=sorted(os.sched_getaffinity(0))))

    def pin_reader(self):
        self.pin("reader", 0)

    def pin_writer(self):
        self.pin("writer", self.readers)

    def sql_pool(self, path):
        def initialize():
            self.pin("sqlite", self.readers + 1)
            connection = sqlite3.connect(path, check_same_thread=False)
            connection.execute("pragma query_only=ON")
            self.local.connection = connection
            with self.lock:
                self.connections.append(connection)
        return ThreadPoolExecutor(max_workers=self.join_count, initializer=initialize)

    def join(self, sql, ids):
        return dict(self.local.connection.execute(sql, ids).fetchall())

    def close(self):
        for connection in self.connections:
            connection.close()
