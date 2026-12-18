# 文档索引

当前项目只优化 [DeepSeek-V4.1-Flash-1214](../CUDA-PLAN.md#optimization-policy)。参阅[讨论页](cuda-plan.html)、[指标](metrics.md)和[八卡执行报告](../reports/phase1/index.html)。

## 归档资料

以下内容不参与任务选择、性能比较或验收。

| 资料 | 用途 |
|---|---|
| [EdgePod 16 卡现场实施手册](deepseek-v41-agent-deployment/edgepod-execution.html) | 双节点部署、缓存探针、并发回放和 SM120 热点验收 |
| [16 卡多推理引擎优化对照](deepseek-v41-agent-deployment/inference-engine-comparison.html) | 归档环境的 SM120 支持证据、可移植技术及公平压测协议 |
| [SGLang 二次开发调研记录（HTML）](deepseek-v41-agent-deployment/sglang-engine-optimization.html) | SM120 热点、语言选择、外部性能证据和优先实验 |
| [16 卡 DeepSeek V4.1 Flash Agent 部署指南](deepseek-v41-agent-deployment/index.html) | 8 卡基线、16 卡布局选择、Agent 接入、CUDA 与 KV 调优及端到端验收 |
| [SGLang 长前缀 KV 错位教学](sglang-pd-prefix-cache-alignment/index.html) | 跟随 Agent 的两轮请求，逐块对比 P/D 传输修复前后的逻辑页序 |
| [kv_cache_3090/](kv_cache_3090/README.md) | 单卡 RTX 3090 KV Cache 实验流程、真实 GPU 数据与分析报告 |
