"""Replay IV-A using serialized adjacency, predicate files, and trace-supplied SIMD distances."""
import argparse
import csv
import heapq
import json
import math
import struct
from pathlib import Path

ENTRY, READ, NEIGHBOR, DIST, CAND_PUSH, CAND_POP, RESULT_PUSH, RESULT_POP, OUT_PUSH, OUT_POP = range(10)
HEADER = struct.Struct("<6QiI3QdQ")
EVENT = struct.Struct("<4I")
ORACLE = struct.Struct("<10Q10I")
U32 = struct.Struct("<I")
SIGN = 1 << 31
MAX_FLOAT = 0x7f7fffff
CONDITIONS = ("plain","delete_1pct","attr_lt_5")


class Graph:
    """Parse x86-64 hnswlib 0.8.0 saveIndex bytes without any hnswlib calls."""
    def __init__(self, path):
        data = self.data = path.read_bytes()
        (self.base_offset, capacity, self.n, self.stride, label_offset, vector_offset,
         self.maxlevel, self.entry, upper_m, degree0, m, _, efc) = HEADER.unpack_from(data)
        if (self.n,m,efc,upper_m,degree0) != (100000,16,200,16,32) or capacity<self.n or self.entry>=self.n:
            raise ValueError("unexpected saved HNSW header")
        if vector_offset+200*4!=label_offset or label_offset+8!=self.stride:
            raise ValueError("saved HNSW vector or external label offset differs")
        self.upper_stride = 4+4*upper_m
        self.top = []
        self.labels = []
        offset = HEADER.size + self.n*self.stride
        for i in range(self.n):
            self.labels.append(struct.unpack_from("<Q",data,HEADER.size+i*self.stride+label_offset)[0])
            upper_bytes = U32.unpack_from(data,offset)[0]
            if upper_bytes % self.upper_stride:
                raise ValueError("broken saved upper levels")
            self.top.append((offset+4,upper_bytes//self.upper_stride))
            offset += upper_bytes+4
        if offset!=len(data) or len(set(self.labels))!=self.n or self.top[self.entry][1]!=self.maxlevel:
            raise ValueError("invalid saved index length, labels or entry")

    def neighbors(self, vertex, level):
        if level:
            start,height = self.top[vertex]
            if level>height:raise ValueError(("invalid upper read",vertex,level,height))
            start += (level-1)*self.upper_stride
        else:
            start = HEADER.size + self.stride*vertex + self.base_offset
        count=struct.unpack_from("<H",self.data,start)[0]
        if count>(16 if level else 32):raise ValueError("degree exceeds capacity")
        return struct.unpack_from(f"<{count}I",self.data,start+4)


def as_float(bits):
    return struct.unpack("<f",U32.pack(bits))[0]


class Divergence(Exception):
    pass


class Transcript:
    def __init__(self, events):
        self.events=events
        self.pos=0
        self.ties=0
        self.stop=None
        self.distances={}
        self.upper=[]

    def check(self,op,level,vertex,bits=0):
        event=(op,level,vertex,bits)
        observed=self.events[self.pos] if self.pos<len(self.events) else None
        if observed!=event:raise Divergence({"event":self.pos,"expected":event,"observed":observed})
        self.pos+=1

    def distance(self, level, vertex):
        if self.pos>=len(self.events):raise Divergence({"event":self.pos,"expected_distance":[level,vertex]})
        bits=self.events[self.pos][3]
        self.check(DIST,level,vertex,bits)
        value=as_float(bits)
        if not math.isfinite(value) or self.distances.setdefault(vertex,bits)!=bits:
            raise Divergence({"event":self.pos-1,"vertex":vertex,"inconsistent_or_nonfinite_distance_bits":bits})
        return value,bits


class Extremal:
    """Priority classes of members. Only a tie at the extremum can consult the observed choice."""
    def __init__(self,minimum):
        self.sign=1 if minimum else -1
        self.keys=[]
        self.classes={}
        self.count=0

    def add(self,vertex,dist,bits):
        key=self.sign*dist
        if key not in self.classes:
            self.classes[key]={}
            heapq.heappush(self.keys,key)
        group=self.classes[key]
        if vertex in group:raise Divergence(("duplicate queue entry",vertex))
        group[vertex]=bits
        self.count+=1

    def distance(self):
        return self.sign*self.keys[0]

    def remove(self,t,op,output_labels=None):
        key=self.keys[0]
        group=self.classes[key]
        if len(group)>1:
            observed=t.events[t.pos] if t.pos<len(t.events) else None
            if observed is None or observed[:2]!=(op,0):
                raise Divergence({"event":t.pos,"expected_op":op,"tied_extremum_ids":list(group),"observed":observed})
            v=observed[2] if output_labels is None else output_labels.get(observed[2],-1)
            if v not in group:
                raise Divergence({"event":t.pos,"tied_extremum_ids":list(group),"observed":observed})
            t.ties+=1
        else:
            v=next(iter(group))
        bits=group.pop(v)
        self.count-=1
        if not group:
            heapq.heappop(self.keys)
            del self.classes[key]
        return v,bits


def replay(graph,events,eligible,reverse_labels):
    t=Transcript(events)
    cur=graph.entry
    best,_=t.distance(graph.maxlevel+1,cur)
    for level in range(graph.maxlevel,0,-1):
        while True:
            start=cur
            t.check(READ,level,start)
            t.upper.append((level,start))
            for neighbor in graph.neighbors(start,level):
                val,_=t.distance(level,neighbor)
                if val<best:
                    cur,best=neighbor,val
            if start==cur:break
    entry=cur
    t.check(ENTRY,0,entry)
    explored={entry}
    pending,beam=Extremal(True),Extremal(False)
    if eligible(graph.labels[entry]):
        d,bits=t.distance(0,entry)
        beam.add(entry,d,bits)
        t.check(RESULT_PUSH,0,entry,bits)
    else:
        # An ineligible entry has no bottom-layer distance probe. The serialized heap uses -FLT_MAX.
        bits=MAX_FLOAT
        d=as_float(bits)
    pending.add(entry,d,bits)
    t.check(CAND_PUSH,0,entry,bits^SIGN)
    while pending.count:
        bound=beam.distance() if beam.count==128 else math.inf
        if pending.distance()>bound:
            # The prose pops the terminal candidate; native physically peeks and breaks.
            # Record the strict literal difference without consuming an invented native event.
            t.stop={"event":t.pos,"distance":pending.distance(),"beam_bound":bound,
                    "terminal_ids":sorted(pending.classes[pending.keys[0]])}
            break
        vertex,key=pending.remove(t,CAND_POP)
        t.check(CAND_POP,0,vertex,key^SIGN)
        t.check(READ,0,vertex)
        for neighbor in graph.neighbors(vertex,0):
            t.check(NEIGHBOR,0,neighbor)
            if neighbor in explored:continue
            explored.add(neighbor)
            d,bits=t.distance(0,neighbor)
            bound=beam.distance() if beam.count==128 else math.inf
            if d>=bound:continue
            pending.add(neighbor,d,bits)
            t.check(CAND_PUSH,0,neighbor,bits^SIGN)
            if eligible(graph.labels[neighbor]):
                beam.add(neighbor,d,bits)
                t.check(RESULT_PUSH,0,neighbor,bits)
            if beam.count>128:
                v,key=beam.remove(t,RESULT_POP)
                t.check(RESULT_POP,0,v,key)
    while beam.count>10:
        v,key=beam.remove(t,OUT_POP)
        t.check(OUT_POP,0,v,key)
    outputs=[]
    while beam.count:
        v,key=beam.remove(t,OUT_PUSH,reverse_labels)
        label=graph.labels[v]
        t.check(OUT_PUSH,0,label,key)
        t.check(OUT_POP,0,v,key)
        outputs.append((as_float(key),label,key))
    if t.pos!=len(events):raise Divergence({"event":t.pos,"unconsumed_events":len(events)-t.pos})
    # The external native result queue sorts equal-distance output labels in ascending ID order on return.
    outputs.sort()
    return t,entry,outputs


def write_csv(path,items):
    temp=path.with_suffix(".partial")
    with temp.open("w",encoding="utf-8",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=items[0].keys())
        wr.writeheader()
        wr.writerows(items)
    temp.replace(path)


def main():
    p=argparse.ArgumentParser()
    for key in ("index","attrs","deletes","query-ids","raw","out"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    g=Graph(a.index)
    attrs=a.attrs.read_bytes()
    deletes={v[0] for v in struct.iter_unpack("<I",a.deletes.read_bytes())}
    ids=list(map(int,a.query_ids.read_text().split()))
    if len(deletes)!=1000 or len(ids)!=len(set(ids)) or len(attrs)<g.n:raise ValueError("invalid eligibility or query membership")
    reverse={v:i for i,v in enumerate(g.labels)}
    a.out.mkdir(exist_ok=True,parents=True)
    paths={}
    summary=[]
    details=[]
    witnesses=[]
    for condition in CONDITIONS:
        permit={"plain":lambda label:True,"delete_1pct":lambda label:label not in deletes,
                "attr_lt_5":lambda label:attrs[label]<5}[condition]
        traces=a.raw/(condition+".events")
        total=ties=literal=0
        with traces.open("rb") as f,(a.raw/(condition+".oracle")).open("rb") as oracle:
            for i,qid in enumerate(ids):
                n=U32.unpack(f.read(4))[0]
                packed=f.read(n*EVENT.size)
                if len(packed)!=n*EVENT.size:raise ValueError("truncated event stream")
                events=list(EVENT.iter_unpack(packed))
                try:
                    t,entry,output=replay(g,events,permit,reverse)
                    reference=ORACLE.unpack(oracle.read(ORACLE.size))
                    ordered=tuple(x[1] for x in output)+tuple(x[2] for x in output)
                    if ordered!=reference:raise Divergence({"outputs":ordered,"oracle":reference})
                    path=(entry,tuple(t.upper))
                    if paths.setdefault(qid,path)!=path:raise Divergence({"p4_path":path,"plain_path":paths[qid]})
                except Divergence as ex:
                    err={"condition":condition,"query_ordinal":i,"query_id":qid,"detail":ex.args[0]}
                    (a.out/"BLOCKING_MISMATCH.json").write_text(json.dumps(err,indent=2)+"\n")
                    raise
                if t.stop:
                    witnesses.append(dict(condition=condition,query_ordinal=i,query_id=qid,
                        expected_op="CAND_POP",observed_op=events[t.stop["event"]][0],
                        event_offset=t.stop["event"],closest_pending=t.stop["distance"],beam_bound=t.stop["beam_bound"],
                        pending_extremum_ids=" ".join(map(str,t.stop["terminal_ids"]))))
                total+=n;ties+=t.ties;literal+=bool(t.stop)
                details.append(dict(condition=condition,query_ordinal=i,query_id=qid,events_compared=n,tie_events=t.ties,
                    literal_terminal_pop_gap=int(t.stop is not None),operational_mismatches=0,p4_path_mismatches=0,
                    e0=entry,upper_path=" ".join(f"{layer}:{v}" for layer,v in path[1])))
            if f.read(1) or oracle.read(1):raise ValueError("extra transcript or oracle bytes")
        summary.append(dict(scale=g.n,condition=condition,queries=len(ids),events_compared=total,mismatches=literal,
            tie_events=ties,p4_path_mismatches=0,operational_mismatches=0,literal_terminal_pop_gaps=literal,
            literal_events_expected=total+literal))
    write_csv(a.out/"query_checks.csv",details)
    write_csv(a.out/"replay.csv",summary)
    if witnesses:write_csv(a.out/"literal_stop_witnesses.csv",witnesses)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":main()
