# 原型存档 · OminiX-mini

当时的设备与测量结论仅适用于原型。新代码入口见 [README](README.md)。

# ominix-ds4f-cuda

Rust/CUDA OASP 初版，软件版本 **0.1.0**，报告修订 **r1.1 / L0 研发评审稿**，2026-12-13（Asia/Shanghai）。实际模型为 **Qwen3-0.6B**；项目名表示后续 DS4F 适配方向。本地报告入口：[适配实测与补测清单](index.html)。原始证据和通过/失败状态以 [验收记录](reports/acceptance.json) 为准。

原生推理链路为 Rust → Candle 0.9.2 → CUDA/cuBLAS（FP32，BF16数值对照未达标，暂不纳入接受路径），权重、KV 和推理不经过 Python 服务。Python 仅用于下载和独立测试。小模型结果不能证明 DS4F、Ascend 或多卡性能。

- [设计与源码映射](docs/DESIGN.md)
- [部署和复测命令](docs/RUNBOOK.md)
- [后续设备/模型测试矩阵](docs/ADAPTATION_TEST_MATRIX.md)
- [固定参考来源](docs/sources.json) · [代码、依赖和模型文件基线](reports/build-baseline.json)
- [实测行为](reports/integration.json) · [边界用例](reports/edge-cases.json) · [官方 SDK](reports/sdk-interop.json) · [数值对照](reports/numeric-check.json)

原型默认只监听 `127.0.0.1:18193`；UDS 权限 0600。测试用 Bearer 密钥只保留在服务器被忽略的 `configs/auth-dev.json`，不包含在报告中。

已实现文本推理、上下文树、原生 KV 快照复用、幂等、序列重放、主体 ACL，以及实验性的分块优先级、取消、截止、all/race/quorum。握手只接受 `oasp.core.v1`；这是初始实现和已测子集，**没有官方完整合规认证**。未宣告 sched/group profile：组事件推送、完整公平调度和生产缓存淘汰仍待补齐。

没有实现 L1.5/L2 迁移、SSD/offload、全槽位 checkpoint、连续批处理、结构化工具调用、图像、分布式执行或 DS4F 模型算子。`pin` 是现有常驻 L1 的配额/租约标记，尚无自动淘汰策略，因此本轮不能证明 pin 在内存压力下优于未 pin。续轮模板重编码可能不再满足 token 精确前缀，从而冷重算。

人工通读、负责人和签核均待定；AI 静态审查和网页检查不等同人工签名。
