"""Policy-specific payloads and Linux worker placement for matched native runs."""
from concurrent.futures import ThreadPoolExecutor
import os
import sqlite3
import threading

import numpy as np


class Controls:
    def __init__(self, queries, gallery, extra, policy, update):
        self.queries = queries
        self.gallery = gallery
        self.extra = extra
        self.policy = policy
        self.update = update
        self.semantic = policy in ("semantic98", "semantic95")
        self.approximate = self.semantic or policy == "geometric"
        self.threshold = 0.98 if policy == "semantic98" else 0.95

    def unit_vector(self, qi):
        q = self.queries[qi].astype(np.float64)
        norm = np.linalg.norm(q)
        return q / norm if norm else q

    def lookup_key(self, cache, qi):
        if not self.semantic or qi in cache:
            return qi
        q = self.unit_vector(qi)
        best, key = self.threshold, None
        for other, (payload, _) in cache.items():
            similarity = float(np.dot(q, payload[2]))
            if similarity > best or (similarity == best and (key is None or other < key)):
                best, key = similarity, other
        return key

    def record(self, result, qi, epoch):
        if self.semantic:
            return (*result, self.unit_vector(qi))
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
