"""Frozen experiment policy names, capacity assignments and state charging."""
import importlib

FLAT32 = {"flat32g", "flat32o", "flatSg", "flatSo"}
GUARDS = {"beam", "compact", "compactNT"}
OPTIMISTIC = {"beam", "compact", "compactNT", "flatSo", "flat32o"}
STATE_FIELDS = ("versions", "shadow", "map", "log", "eligibility", "control")


def capacity(n, u, name):
    if name == "default":
        return (65536, 32768) if n >= 1000000 else (32768, 8192)
    def ceiling_power(x):
        return 1 << (x - 1).bit_length()
    return ceiling_power(2 * min(n, 15*u*16)), ceiling_power(15*u*16)


def versions_capacity(n, native_capacity):
    return 10_016_384 if n == 10_000_000 else native_capacity


def make_engine(path, dim, metric, native_capacity, n, u, policy, allocation):
    import hnsw_observer
    clock = None
    mapping, log = capacity(n, u, allocation)
    if policy in GUARDS:
        module = importlib.import_module("contract_guard_beam" if policy == "beam" else "contract_guard_compact")
        idx = module.Index(str(path), dim, metric, native_capacity, 128, mapping, log)
        clock = module.SeqClock()
    elif policy in FLAT32:
        import tkde_flat
        sparse = policy in {"flatSo","flatSg"}
        idx = tkde_flat.Index(str(path), dim, metric, native_capacity, 128,
                              True, sparse, mapping,
                              0 if sparse else versions_capacity(n,native_capacity))
        if policy in OPTIMISTIC:
            from contract_guard_compact import SeqClock
            clock = SeqClock()
    else:
        idx = hnsw_observer.Index(str(path), dim, metric, native_capacity, 128, policy == "flat8")
    return idx, clock


def state_sizes(idx, policy):
    fields = {"state_"+name+"_bytes": 0 for name in STATE_FIELDS}
    if policy == "flat8":
        fields["state_versions_bytes"] = idx.version_bytes()
    elif policy in FLAT32:
        sizes = idx.state_breakdown()
        for name in fields:
            fields[name] = int(sizes.get(name,0))
        assert sum(fields.values()) == idx.version_bytes()
    elif policy in GUARDS:
        for name in ("shadow","map","log","eligibility"):
            fields["state_"+name+"_bytes"] = getattr(idx, name+"_bytes")()
        fields["state_control_bytes"] = idx.version_bytes() - sum(fields.values())
    if policy in OPTIMISTIC:
        fields["state_control_bytes"] += 8
    fields["state_total_bytes"] = sum(fields.values())
    return fields
