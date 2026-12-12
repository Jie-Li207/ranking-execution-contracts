"""Apply narrow, fail-closed edits to the frozen R2 100k fuzz runner."""
import sys
from pathlib import Path

src, dst = map(Path,sys.argv[1:])
text = src.read_text()


def edit(old,new,count=1):
    global text
    if text.count(old) != count:
        raise ValueError((old,text.count(old)))
    text = text.replace(old,new)


edit('#include "../native/native_common.hpp"', '#include "validation.hpp"')
edit("    Cert cert;", "    e11::Record record;")
edit("    unsigned total=0;", """    unsigned total=0;
    e11::EligibilityLog log;
    std::ofstream decisions(output/"decisions.csv");
    decisions<<"epoch,attr_lt,query_ordinal,answer_equal,B0,B1,B2R\\n";""")
edit("r.cert=Cert{};", "r.record=e11::Record{};")
edit("r.cert.", "r.record.original.",3)
edit("state.trace=&r.cert;", "state.trace=&r.record.original;")
edit("state.finish(r.cert);", "r.record.finish(state,log);")
edit("++state.eligibility[id];", "log.notify(state,id);",2)
edit("const bool valid=validate(index,state,r.cert,queries[i],false)[2];",
"""const bool valid=e11::validate(0,index,state,log,r.record,queries[i]);
                const bool b1=e11::validate(1,index,state,log,r.record,queries[i]);
                const bool b2r=e11::validate(2,index,state,log,r.record,queries[i]);
                const bool equal=(fresh==r.cached);
                decisions<<epoch<<','<<thresholds[k]<<','<<i<<','<<equal<<','<<valid<<','<<b1<<','<<b2r<<'\\n';
                if (((valid||b2r)&&!b1) || ((valid||b1||b2r)&&!equal)) {
                    decisions.flush();
                    throw std::runtime_error("fuzz false admission or implication counterexample");
                }""")
dst.write_text(text)
