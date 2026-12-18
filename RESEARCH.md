# 迁入的部署与缓存研究归档

当前项目只优化 [DeepSeek-V4.1-Flash-1214](CUDA-PLAN.md#optimization-policy)。以下资料仅归档，不参与任务选择、性能比较或验收。

## 16 卡 Agent 部署开发指南

[EdgePod 16 卡现场实施手册（HTML）](docs/deepseek-v41-agent-deployment/edgepod-execution.html) 包含节点分工、可执行命令、负载矩阵、SM120 补丁验收与回退。

[DeepSeek V4.1 Flash × 16 卡部署与调优（HTML）](docs/deepseek-v41-agent-deployment/index.html) 按 EdgePod 双机各八卡、双 400G 及独立 Agent 机重新安排部署、KV 分层、P/D 对照及源码优化。见[首个 48–72 小时的执行路线](docs/deepseek-v41-agent-deployment/index.html#edgepod-roadmap)。

[16 卡多推理引擎优化对照（HTML）](docs/deepseek-v41-agent-deployment/inference-engine-comparison.html) 比较 vLLM、DeepInfer、SGLang、TensorRT-LLM、llama.cpp 等引擎的模型支持、源码热点和验收路径。

[SGLang 二次开发调研记录（HTML）](docs/deepseek-v41-agent-deployment/sglang-engine-optimization.html) 汇总归档实验在 SM120 上的源码优化方向、C++/Rust 改写的适用条件，以及 AI 推理框架的公开对照实验。

## 单卡 KV Cache 优化验证

[打开单卡 KV Cache 测试总览](docs/kv_cache_3090/overview.html)。2026-12-04 至 12-08 在 RTX 3090 上完成十一轮实验。HTML 按研究问题组织，先列主要结果，再展开各实验的方法、对照数据和验证边界。

- **复用与质量**　[精确前缀](docs/kv_cache_3090/overview.html#prefix) · [非前缀与重算](docs/kv_cache_3090/overview.html#repair)
- **执行与容量**　[缓存布局和编译](docs/kv_cache_3090/overview.html#layout) · [低比特 KV](docs/kv_cache_3090/overview.html#quant) · [显存与 NVMe 读写算](docs/kv_cache_3090/overview.html#nvme)
- **历史保留**　[重要性筛选和窗口](docs/kv_cache_3090/overview.html#retention) · [多轮 Agent 状态](docs/kv_cache_3090/overview.html#state)

[SSD 实验阶段总结](docs/kv_cache_3090/overview.html#nvme-conclusions) · [前缀缓存与请求完成时间的逐题分析](docs/kv_cache_3090/overview.html#prefix-request-latency)

第九至十一轮共用的[本地测试与 MFlashKV 官方配置对照](docs/kv_cache_3090/overview.html#mflashkv-comparison)列出开源 CUDA 的运行条件、论文评测设置，以及各项差异对预取窗口和耗时的影响。

第十一轮固定 GPU 前序计算量，逐层扫描 0–35 层提前窗口，比较连续与分散读取，并将单次缺页量扩至 32 MiB。[KV 量与最短提前窗口曲线](docs/kv_cache_3090/overview.html#nvme-window-curve)

第十轮实测了同一解码步里的提前读取，比较显存驻留、按需取数与前序层计算期间发起取数。[跨层预取时序与耗时](docs/kv_cache_3090/overview.html#nvme-prefetch)

[跨方法的共同对照](docs/kv_cache_3090/overview.html#matrix) · [按原轮次查找](docs/kv_cache_3090/overview.html#rounds) · [详细报告与数据入口](docs/kv_cache_3090/README.md)

HTML 为无外部依赖的单文件，克隆仓库后直接用浏览器打开 `docs/kv_cache_3090/overview.html`，支持移动端和打印为 PDF；GitHub 文件页通常展示源码，需下载或本地打开查看。实验结束执行资源清理，保留可复现代码、数据与报告。
