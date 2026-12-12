"""CSV evidence indexing. Line 1 is always the header; records may span lines."""
import csv
import itertools
from collections import defaultdict
from pathlib import Path


class Row(dict):
    def __init__(self, values, path, line):
        super().__init__(values)
        self.path, self.line = str(path).replace("\\","/"), line


def rows(root, path):
    target=root/path
    if not target.is_file(): return []
    result=[]
    with target.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        _=reader.fieldnames
        while True:
            line=reader.line_num+1
            try: values=next(reader)
            except StopIteration: break
            result.append(Row(values,path,line))
    return result


def select(data, **criteria):
    return [r for r in data if all(str(r.get(k,""))==str(v) for k,v in criteria.items())]


def one(data, **criteria):
    matches=select(data,**criteria)
    if len(matches)!=1: raise ValueError((criteria,len(matches)))
    return matches[0]


def refs(*groups):
    locations=defaultdict(set)
    for g in groups:
        for row in ([g] if isinstance(g,Row) else g):
            locations[row.path].add(row.line)
    formatted=[]
    for path,indices in sorted(locations.items()):
        runs=[]
        for _,items in itertools.groupby(enumerate(sorted(indices)),key=lambda x:x[1]-x[0]):
            r=[i for _,i in items]
            runs.append(str(r[0]) if len(r)==1 else f"{r[0]}–{r[-1]}")
        formatted.append(f"\u0060{path}\u0060 L"+", ".join(runs))
    return "；".join(formatted)


def write_csv(path, data):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader();writer.writerows(data)


def table(headers, data):
    if not data:return ""
    def line(cells):return "| "+" | ".join(str(c).replace("|",r"\|") for c in cells)+" |"
    return "\n".join([line(headers),line(["---"]*len(headers))]+[line(r) for r in data])


def fixed(value, n=2):
    return f"{float(value):.{n}f}"


def ci(row, denominator):
    cols={"none":("speedup_vs_none","ci_lo","ci_hi"),"global":("speedup_vs_full","ci_full_lo","ci_full_hi"),
          "flat":("speedup_vs_footprint","ci_fp_lo","ci_fp_hi")}[denominator]
    if any(row.get(k,"") in {"","N/A"} for k in cols): return "N/A"
    v,lo,hi=(fixed(row[k],3) for k in cols)
    return f"{v} [{lo}, {hi}]"


def tex_table(label, caption, headers, contents, double=False):
    env="table*" if double else "table"
    lines=[r"\begin{"+env+"}[t]",r"\centering",r"\caption{"+caption+"}",
           r"\label{tab:r3"+label+"}",r"\scriptsize",r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{@{}"+"l"*len(headers)+r"@{}}\toprule",
           " & ".join(headers)+r"\\\midrule"]
    for fields, sourced in contents:
        lines+=["% "+refs(sourced).replace("\u0060","").replace("；","; ").replace("–","-"),
                " & ".join(map(str,fields))+r"\\"]
    lines.extend([r"\bottomrule",r"\end{tabular}",r"\end{"+env+"}",""])
    return "\n".join(lines)
