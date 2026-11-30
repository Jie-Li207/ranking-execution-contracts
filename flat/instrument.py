"""Generate the experiment Flat hooks in a fresh copy of the pinned upstream headers."""
import argparse
import ast
import hashlib
import shutil
from pathlib import Path


def instrument(original, output):
    # Read the pinned constants as data; running the baseline guard generator here
    # would add dependencies that are outside the Flat certificate.
    service = Path(__file__).resolve().parents[1] / "baselines/service/instrument.py"
    statements = ast.parse(service.read_text()).body
    manifest = next(ast.literal_eval(s.value) for s in statements if isinstance(s, ast.Assign)
                    and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "manifest")
    for name, expected in manifest.items():
        if hashlib.sha256((original / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Upstream seal mismatch: {name}")
    output.mkdir(parents=True, exist_ok=True)
    for name in manifest:
        shutil.copyfile(original / name, output / name)
    header = output / "hnswalg.h"
    data = header.read_text()

    def after(s, anchor, addition):
        if s.count(anchor) != 1:
            raise ValueError(f"Non-unique source anchor: {anchor}")
        return s.replace(anchor, anchor + "\n" + addition)

    data = after(data, "    size_t max_elements_{0};",
                 "    flat::Versions* flat_versions_ = nullptr;\n"
                 "    static inline thread_local std::vector<tableint>* flat_reads_ = nullptr;")
    for signature in ("get_linklist0(tableint internal_id) const {",
                      "get_linklist(tableint internal_id, int level) const {"):
        data = after(data, signature,
                     "        if (flat_reads_) flat_reads_->push_back(internal_id);")
    data = after(data, "            if (!is_cur_c_present) {",
                 "                std::vector<tableint> previous;\n"
                 "                if (flat_versions_) previous.assign(data, data + sz_link_list_other);")
    anchor = "                }\n            }\n        }\n\n        return next_closest_entry_point;"
    if data.count(anchor) != 1:
        raise ValueError("Non-unique post-write anchor")
    data = data.replace(anchor, anchor.replace("            }\n        }",
        "                if (flat_versions_ && (previous.size() != getListCount(ll_other) ||\n"
        "                    !std::equal(previous.begin(), previous.end(), data)))\n"
        "                    flat_versions_->bump(selectedNeighbors[idx]);\n"
        "            }\n        }"))
    header.write_text(data, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    instrument(args.upstream, args.output)
