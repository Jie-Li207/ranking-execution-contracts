"""Export the preflight evidence into experiment's results, excluding all sealed inputs."""
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    root=Path.cwd()
    source=Path(__file__).resolve().parent
    evidence=source/"evidence"
    target=root/"results/G0/inputs"
    code=target/"code"
    code.mkdir(parents=True,exist_ok=True)
    for name in ("verify_inputs.py","environment.py","guest_identity.py","publish.py"):
        shutil.copyfile(source/name,code/name)
    for name in ("input_hashes.csv","input_status.json","runtime_request.json","runtime.json","environment_commands.txt",
                 "partitions_and_auxiliary_hashes.json"):
        shutil.copyfile(evidence/name,target/name)
    shutil.copyfile(evidence/"provenance_r4.txt",root/"results/environment.txt")
    metadata=json.loads((target/"runtime.json").read_text(encoding="utf8"))
    rows=list(csv.DictReader((target/"input_hashes.csv").open(encoding="utf8",newline="")))
    if len(rows)!=36 or any(r["status"]!="matched" for r in rows): raise ValueError("Input hash gate not clean")
    additional=json.loads((target/"partitions_and_auxiliary_hashes.json").read_text(encoding="utf8"))
    if any(r["expected_sha256"]!=r["measured_sha256"] for r in additional["supplementary_files"]):
        raise ValueError("Auxiliary hash gate not clean")
    source_pack=root/"work/r4_pack_input/RankingContracts_ExperimentPack_R4"
    refs=["r3_code/commits.txt","r3_code/r3/service/instrument.py","r3_results_ref/input_audit.csv",
          "r3_results_ref/E15/input_sha256.json","r3_results_ref/E10/provenance.json","r3_results_ref/E12/provenance.json",
          "r3_results_ref/E13/provenance.json","r3_results_ref/E13/build_identity.json","r3_results_ref/E13/service_input_staging.json",
          "r3_results_ref/E13/coverage_provenance.json","r3_results_ref/E13/input_preparation.json"]
    commands=[
        "Working directory: "+str(root),"Original baseline commit "+metadata["r3_start_commit"],
        "experiment preregistration commit "+metadata["preregistration_commit"],"experiment HEAD observed during environment audit "+metadata["commit_at_audit"],
        "python -I -B work/r4_input_audit/verify_inputs.py --pack work/r4_pack_input/RankingContracts_ExperimentPack_R4 --prior-work ../new-chat/work --output work/r4_input_audit/evidence --distro Ubuntu-22.04",
        "git -c credential.interactive=never ls-remote --tags https://github.com/pybind/pybind11.git refs/tags/v2.13.6 refs/tags/v2.13.6^{}",
        "python -I -B work/r4_input_audit/environment.py --pack work/r4_pack_input/RankingContracts_ExperimentPack_R4 --prior-work ../new-chat/work --r3-bundle outputs/RankingContracts_R3 --r4 r4 --output work/r4_input_audit/evidence --oracles work/r3_service_oracles --bootstrap work/r3_service_bootstrap --distro Ubuntu-22.04",
        "python -I -B work/r4_input_audit/publish.py","",
        "The scripts in code/ are byte-identical copies of these working scripts. The exact subordinate runtime commands are listed in environment_commands.txt."]
    (target/"cmd.txt").write_text("\n".join(commands)+"\n",encoding="utf8")
    report="""# experiment 输入与原环境核验

36 个输入、二进制和头文件的重新计算 SHA-256 与 baseline 封存值逐一相同。input_hashes.csv 记录每个实际使用的路径、字节数、预期哈希、实测哈希以及历史归档中的字段。10M 原文件和 WSL ext4 服务副本分别读取全文件。各规模复用相同的官方查询源与确认集。

三个 SQLite 初始模板的封存值分别在 baseline E12、E10 和 E13 的服务 provenance.json 内。runtime.json 记录以只读 immutable 模式核对的行数、ID 上下界与 revision 上下界。原 hnswlib、hnsw_observer、tkde_snapshot 和 tkde_compact_service 模块实际从封存路径导入，compact 导出的变体为 B2R。

另外从官方查询文件重建 development 和 confirmation 的行号与原始向量，按原服务算法独立重建去重后的 4,096 个 service 行号，并与 baseline 五份 query_ids.npy 对齐。partitions_and_auxiliary_hashes.json 保留这五份文件、原生参考索引表、八份 baseline 服务参考 NPZ 与三个依赖发行包的封存和实测 SHA-256。E17 重更新为新配置，baseline 原有参考记录只覆盖其实际做过的更新量。

工具链、依赖版本、CPU、内存、内核、编译器和 WSL 配置见 results/provenance_r4.txt。capacity 和 touch 属于后续实验参数，本输入审计不涉及策略执行。库版本字段中同时给出可证明的上游源码标识及实际安装件身份。
"""
    (target/"README.md").write_text(report,encoding="utf8")
    meta=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),scope="read-only input and toolchain preflight",
              repository_commit_at_runtime_audit=metadata["commit_at_audit"],preregistration_commit=metadata["preregistration_commit"],
              source_packet_member_sha256={p:digest(source_pack/p) for p in refs},
              archived_R3_release_sha_manifest_sha256=digest(root/"outputs/RankingContracts_R3/SHA256SUMS.txt"),
              primary_sealed_file_comparisons=len(rows),additional_sealed_file_comparisons=len(additional["supplementary_files"]),
              incorrect_hashes=0,headers_and_native_modules="input_hashes.csv",native_import_paths="runtime.json",
              experiment_capacity=None,touch_eligibility=None,
              hashes={str(p.relative_to(target)).replace(chr(92),"/"):digest(p) for p in sorted(target.rglob("*")) if p.is_file() and p.name!="provenance.json"})
    (target/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:meta[k] for k in ("primary_sealed_file_comparisons","additional_sealed_file_comparisons","incorrect_hashes")}))

if __name__=="__main__": main()
