# R4 preregistration

Sealed at 2026-11-30T11:31:27+08:00 (UTC+08:00).

Base commit 7b0c1f6348c6277c304cab671d3280970b734e39. Source PROMPT.md SHA-256 4a6166d8a5b707b13ce9cee2423463667ecc368c624d0a6b8a28e9dfe8bfd21a. No R4 confirmation queries or service measurements were run before this registration. The registering commit is identified by Git history for this document.

## 5. 预注册（原样写入 `results/PREREGISTRATION.md`，运行任何计时测量前）

下面每条都写成"成立 / 不成立 / 无法判定"三选一，并附数据。**"先验"是我的猜测，只供你理解，不是要求。**

- **H7（稀疏 Flat 的状态）**：10M、u=16 和 u=64 的服务里，`flatSo` 的 `state_total_bytes` ≤ 4 MiB；`flat32o` 的 `state_versions_bytes` = 10,016,384 × 4 = 40,065,536 字节；`compact` 的 `state_total_bytes` ≥ 5 × `flatSo` 的。先验：成立，稀疏 Flat 比 guard 小一个数量级以上。
- **H8（Flat 变体等价）**：在同一个 u 下，`flat8`、`flat32g`、`flatSg` 三者（同为 RW 锁协议，每个请求的写事务相位确定）逐请求的 `cache_hit` 掩码和 `admitted_after_update` 在全部 20 个调度里完全相同。**不一致即阻断性 bug**（它们实现的是同一个证书）。**只在三者的 `evictions` 都为 0 的格子里判定**：它们的每条证书字节数不同（版本 8 字节对 4 字节），预算紧时淘汰顺序不同，命中掩码自然不同，这不是 bug。R3 里 1M 的 `footprint` 在 16–128 MiB 全部预算下 `evictions` 都是 0，所以 1M 的所有格子都应满足这个前提；出现淘汰的格子在报告里单列，只比较证书判定本身（用 G0.3 的平价门禁覆盖）。序列锁策略的相位不确定，只比较命中数，不比较掩码。
- **H9（并发协议效应）**：1M、预算 64 MiB、u∈{16,64,256} 三格中，`flat32o` 相对 `flat32g` 的配对中位加速的点估计都 ≥ 1.00，且至少一格的 95% 区间下界 > 1。先验：成立，幅度不大。
- **H10（touch 消融）**：E16 每个 1M 格里，`compactNT` 的 `hit_pct` 都严格高于 `compact`；u=256 那格里 `compactNT` 的 `hit_pct` ≥ `flatSo` 的。
- **H11（主问题）**：E16 与 E17 的所有 1M 格里，**至少有一格**，`compactNT` 相对 `flatSo` 的配对中位加速的 95% 区间下界 > 1.0。先验：成立的概率约 40%，最可能出现在 u=256 或 u=1024。
- **H12（重更新量）**：E17 的 u=1024 与 u=4096 两格里，`compactNT` 的 `hit_pct` 均高于 `flatSo`。写者耗时占墙钟比例（`sum(updates[*].transaction_seconds)/wall_seconds`）超过 50% 的格子标为 writer-limited，这类格子的结论按 `hit_pct` 和读者 p95 延迟给出，不按墙钟加速给。先验：hit_pct 成立；墙钟加速会向 1 收缩。
- **H13（重置）**：默认容量下，1M、u=256 的 `compact` 与 `beam` 的 `guard_resets` ≥ 1（因为插入序列固定，20 个调度应一致）；u=16、64 为 0。放大容量后所有 `guard_resets` = 0，且 `hit_pct` 不低于默认容量。先验：成立。
- **H14（P1/P2/P4 规格重放）**：E20 在 100k 的三种条件、2,048 个查询上，规格重放与记录轨迹的不匹配数 = 0（距离相等的平局按集合比较，单独计数，不算不匹配）。先验：成立。

判定"赢"的唯一口径：预注册的主终点（H11 的区间下界 > 1）。其余单元格是描述性结果，不做多重比较校正，报告里要说明这一点。


## Frozen capacities (entries and slots, before any measurements)

| experiment | n | u | budget MiB | sized log_entries | sized map_slots (also sparse Flat) |
|---|---:|---:|---:|---:|---:|
| E16 | 1000000 | 16 | 16 | 4096 | 8192 |
| E16 | 1000000 | 16 | 64 | 4096 | 8192 |
| E16/E18 | 1000000 | 64 | 64 | 16384 | 32768 |
| E16/E18 | 1000000 | 256 | 64 | 65536 | 131072 |
| E17 | 1000000 | 1024 | 128 | 262144 | 524288 |
| E17 | 1000000 | 4096 | 128 | 1048576 | 2097152 |
| E19 | 10000000 | 16 | 64 | 4096 | 8192 |
| E19 | 10000000 | 16 | 128 | 4096 | 8192 |
| E19 | 10000000 | 64 | 128 | 16384 | 32768 |

Default guard: 65,536 map slots and 32,768 log entries. Bootstrap and randomization as in the frozen prompt. E19 targets 20 paired schedules; any protocol-permitted reduction will be identified. H13 includes a default beam condition at u=256 which the E16 policy grid does not schedule. The default beam component there is unmeasured under the specified grid unless separately authorized.
