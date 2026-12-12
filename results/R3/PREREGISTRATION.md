# R3 预注册

冻结时间 2026-11-29T16:00:12.673781+08:00

实验起点 git 924873ce1741872a0aa37e20df66033272d2d603

PROMPT.md SHA-256 817b37c62dac6527b6250523e83359ff06957c0c49637a9e7e2db265ae779e0d

- **H1**：在 1M、u=64、预算 64 MiB、1 个 reader 的配置下，beam_optimistic 或 compact_beam 的配对中位墙钟时间优于 footprint，加速比的 95% 区间不含 1。
- **H2**：E11 中最好的紧凑 Beam 证书，在 1M、+1,024 时中位大小 ≤ 3 KB，覆盖率不低于完整 Beam 证书的 90%。
- **H3**：收窄的条件 (iv) 在 1M、1% 软删除时的覆盖率 > 0，并且在 0.1% 软删除时明显高于完整的 (iv)（差值 ≥ 10 个百分点）。
- **H4**：在 u=256 时，geometric 与 delta_merge 在 100k 或 1M 上出现非零的 ID 漂移；semantic 在每个配置下都出现非零的 ID 漂移。
- **H5**：10M、+1,024 时，Beam 守卫的覆盖率 ≥ 80%，Flat ≥ 50%。
- **H6**：Zipf α=1.0、u=16、16 MiB 时，footprint 相对 global 的加速比 ≥ 1.10。
