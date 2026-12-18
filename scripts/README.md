# 脚本索引

当前项目只优化 [DeepSeek-V4.1-Flash-1214](../CUDA-PLAN.md#optimization-policy)。使用[统一启动器](start_ds4f.py)、[八卡运维手册](../ops/phase1/README.md)与[当前测试套件](../tests/phase1/README.md)。

## 归档工具

下表及 `sglang_opt/` 内的历史控制器、提示词和微基准不参与当前评测。统一启动器仍使用 `sglang_opt/common.py` 的配置。

| 目录 | 用途 | 入口 | 资料 |
|---|---|---|---|
| `edgepod/` | 单 worker 冷热前缀命中与单 token 端到端耗时 | `prefix_probe.py` | [16 卡现场实施手册](../docs/deepseek-v41-agent-deployment/edgepod-execution.html) |
| `kv_cache_3090/` | RTX 3090 上的 KV 机制、边界重放、量化误差与服务前缀缓存实验 | `run_probe.py`、`storage_probe.py`、`compile_probe.py`、`multiturn_probe.py`、`analyze_storage.py` | [流程与报告](../docs/kv_cache_3090/README.md) |
