# DeepSeek-V4.1-Flash-1214 · CUDA 优化指南入口

> **现行执行契约已精简迁移至 [SPEC.md](SPEC.md)（v1.0）**。原 40.7 KB 完整讨论稿（v0.9.2，含五例编码 ID、历史测试口径与 v0.5–v0.9.2 验收记录）完整归档在 [docs/archive/CUDA-PLAN-v0.9.2.md](docs/archive/CUDA-PLAN-v0.9.2.md)。

<a id="optimization-policy"></a>

## 项目优化规则

- 唯一现行规则与三级漏斗流程以 [SPEC.md](SPEC.md) 为准。
- 先完成轻量 P0 锚点（5 分钟通信微基准 + 限时 ≤2 轮 DP8 定案），再按 **L6（双 NUMA 通信与 SM120 真热点算子）→ L5（调度、DSpark 与 262K）→ L4–L1（OASP 协同与交付）** 自底向上推进。
- 通过 Tier 2 正式配对验收（3 对全正、中位数 `≥+3%` 且超自比噪声、TTFT/E2E P95 `≤105%`、5+12 正确性全过）的改动直接纳入默认推理路径；低收益、负收益或未验收项默认关闭。
- 日常试错按 **L0 轻量记录**（仅存 `result.json` 与更新 6 列看板），不再每轮执行重型全仓 SHA 校验与离线 HTML 渲染。

### Mac 本地 Git 与同步记录

仅在三类 **L2 里程碑节点**执行 `G1 → C0 → Mac` 同步与本地提交（不自动推送）：
1. **阶段基线确立**（如 P0 锚点完成）；
2. **优化项通过 Tier 2 正式合入默认推理路径**；
3. **暂停实验并交还测试环境**。

同步提交规则：
1. 三仓独立提交：`OminiX-ds4f-Cuda`、`OminiX-Cuda`、`OminiX-ds4f-SGLang-base` 仅在各自有源码变动时提交，未变更仓沿用原 SHA；禁止将 `.git`、凭据、权重、缓存或未脱敏日志带入提交。
2. 根仓 `DS4F-1214` 最后提交：在 [SYNC-LOG.md](../SYNC-LOG.md) 追加上海时间、实验编号、三仓 SHA、核心指标结论、默认状态与回退方式。
3. 完整历史细节与五例编码 ID 参考见 [CUDA-PLAN-v0.9.2.md](docs/archive/CUDA-PLAN-v0.9.2.md)。
