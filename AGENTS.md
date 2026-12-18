# DS4F CUDA 模型与服务

**当前选手容器**　按[arena-agent 与 arena-gpu1 接手步骤](ops/phase1/ARENA.md)操作。C0 的 `/workspace/submission/larry_cx` 保存主副本，G1 的 `/scratch/submission/larry_cx` 为可清理副本。先用 `arena.sh status` 查询。下文涉及旧工作根、旧设备或 systemd 的操作仅适用于历史部署。

本仓负责模型、SGLang 集成、Rust 网关、OASP、调度与端到端评测。通用算子放同级 OminiX-Cuda。查 [验收目标](CUDA-PLAN.md)、[测试数据](tests/phase1/README.md)、[指标](docs/metrics.md) 与 [运维](ops/phase1/README.md)。现场状态看 G1 上的 .phase1/records/plan.json。

## 项目优化规则

先复核纯上游基线，再按指南逐层完成 L6 → L5 → L4 → L3 → L2 → L1。上层可作固定的测试与接入入口，当前层验收前不展开上层优化。

- 唯一目标为 [DeepSeek-V4.1-Flash-1214](configs/models/1214.json)。B0、B1、B2 均锁定同一权重修订和编码。只依据 1214 的剖析和实测选择任务、报告收益与启用优化。归档的脚本、提示词和榜单不参与当前工作。
- 先读[现行规则](CUDA-PLAN.md#optimization-policy)。持续排查推理、KV Cache 和系统韧性瓶颈，包括 SGLang 自身缺陷。用可复现用例和剖析证据选择修复、模块替换或独立后端。Rust + CUDA 是候选实现。
- 优化确认有效后，直接接入适用场景的默认推理路径。用不带实验参数的标准启动验证实际命中、边界回退及上一版恢复。低收益或性能回退的正确实现留作可选，默认关闭。正确性、隔离或恢复失败立即回退，保留反例。
- 每项记录模型修订、适用条件、对照、主指标、验证证据、默认状态和回退方法。保护冻结基线。更换硬件或引擎后在 1214 上重新确认适用性。

每次同步到 Mac 后，按[本地 Git 与同步记录](CUDA-PLAN.md#mac-本地-git-与同步记录)在受影响的代码仓提交，随后更新根仓台账，复核提交号与实验原始记录。禁止自动推送。

## 1214 八卡执行

- 仅使用一台 C0 与一台 G1。G1 必须独占 GPU 0–7，TP8、EP8，启用 DSpark、预填充及解码 CUDA 图、Radix 前缀缓存。检查实际计数和前缀命中。卡不全时等管理员释放，禁止以降卡或关闭优化替代。
- 运维、续跑或核验使用 [ds4f-cuda-run](.agents/skills/ds4f-cuda-run/SKILL.md)。保留原始失败、独立编号与结果。不要对外复制密钥、私有认证目录或未筛选的引擎日志。
- B0 取兄弟仓当前批次锁指定的干净检出，B1 从同一提交建立迁移副本。旧 sglang-opt 仅作冻结回放。B2 每轮单项变更。先 quick 筛查，再按指南 formal 配对。不得把微基准、历史四卡或模拟用例写成八卡收益。
- 在本仓执行 `python3 -B -m unittest discover -s tests -p 'test*py'`。启动器测试需要同级基线目录。网关修改在 G1 用锁定环境执行 `cargo test --locked --offline` 和 `tests/sglang_gateway.py`，检查 SDK 用例是否跳过。当前真机只在前台独占八卡验证。
