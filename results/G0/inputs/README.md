# R4 输入与原环境核验

36 个输入、二进制和头文件的重新计算 SHA-256 与 R3 封存值逐一相同。input_hashes.csv 记录每个实际使用的路径、字节数、预期哈希、实测哈希以及历史归档中的字段。10M 原文件和 WSL ext4 服务副本分别读取全文件。各规模复用相同的官方查询源与确认集。

三个 SQLite 初始模板的封存值分别在 R3 E12、E10 和 E13 的服务 provenance.json 内。runtime.json 记录以只读 immutable 模式核对的行数、ID 上下界与 revision 上下界。原 hnswlib、hnsw_observer、tkde_snapshot 和 tkde_compact_service 模块实际从封存路径导入，compact 导出的变体为 B2R。

另外从官方查询文件重建 development 和 confirmation 的行号与原始向量，按原服务算法独立重建去重后的 4,096 个 service 行号，并与 R3 五份 query_ids.npy 对齐。partitions_and_auxiliary_hashes.json 保留这五份文件、原生参考索引表、八份 R3 服务参考 NPZ 与三个依赖发行包的封存和实测 SHA-256。E17 重更新为新配置，R3 原有参考记录只覆盖其实际做过的更新量。

工具链、依赖版本、CPU、内存、内核、编译器和 WSL 配置见 results/provenance_r4.txt。capacity 和 touch 属于后续实验参数，本输入审计不涉及策略执行。库版本字段中同时给出可证明的上游源码标识及实际安装件身份。
