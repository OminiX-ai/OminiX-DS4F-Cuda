# 迁移与本地验收

2026-12-16 · v0.2.0 · L0 · 仅本地开发验证

**评审目标**　检查两个新目录能否独立维护，判断是否进入 DS4F 真机联调。源码维护者核对 Git 树和工作区，OASP 开发者核对协议行为，引擎与评测人员核对真机结果。具名负责人、独立评阅、人工通读与签核待定。

## 来源和去重

- [源码核对清单](migration.json)包含原提交和树哈希。两个新目录各用一个无父提交的快照保存代码，未继承远端、旧分支、标签、子模块、嵌套 Git 目录和工作树配置。源仓保留不动。基线原始 12,473 项、优化版 12,475 项逐项核对 Git 路径、文件模式和对象 ID，全部相符。优化版子树通过 `git rev-parse HEAD:sglang-opt` 可复核。
- OminiX 原型 `7c82ffb` 迁到根目录，加入 Rust 远程后端，保留 [Qwen3 原测](../acceptance.json)、[数值记录](../numeric/)、[BF16 最后一次失败对照](../iterations/bf16-patched/numeric-check.json) 和 [SDK 记录](../sdk-interop.json)。原型报告里的构建摘要和审核只对应原版本。旧网页修订、重复的计划稿、旧仓发布配置和中途试验留在原目录。
- 外层项目 `34d31e5` 的启动脚本、复算工具和评测摘要按用途拆入两仓。原有工作区改动继续未提交。基线保留启动地址、端口和透传参数。合并版保留 [索引增量](../../RESEARCH.md)、[文档增量](../../docs/README.md)、[脚本增量](../../scripts/README.md) 以及 EdgePod、KV 和 P/D 相关的 67 个文件。单卡 KV 测试记录共核对 84 个文件。
- [基线本地记录](../../../OminiX-ds4f-SGLang-base/results/records.json) 21 份，[优化本地记录](../../results/records.json) 227 份。保留各试验最终结果与复测，失败、中断和污染状态仍可辨认。36 份记录的启动密钥已脱敏，清单分别列明原件和副本 SHA-256。大体积 profile、敏感请求、服务器状态及重复副本留在原归档。原始记录默认在 Git 之外，复制本地工作区时应包含 `results/` 与未提交文件。
- [38 份历史数值证据](../../docs/release/numeric-evidence.json) 用 `python3 -B scripts/sglang_opt/recompute_evidence.py` 复算，见 [新聚合](../sglang-scores.json)。A05、B01f 以独立重复的中位数为准，旧榜单不能作为成绩。最新 [R004 总结](../../results/sglang_opt_rtx6000_20261124/rounds/R004/summary.md) 保留负结果，该实验尚未完成服务验收。新试验默认输出到 `results/sglang-live`。
- 原 SGLang 测试控制器需要 Supervisor 和专用测试环境。旧配置中的服务器路径、原试验提交号和外部数据源只用于追溯。新试验需传入当前合并仓的提交号，冻结工具仅导出其中 `sglang-opt/`，不创建嵌套 Git。请优先使用[统一启动入口](../../scripts/start_ds4f.py)。

## 本次测试

在合并仓根目录执行。环境为 macOS arm64、Rust 1.94.1、Python 3.13.3、websockets 16.1.1、msgspec 0.22.0。SDK 使用本地已核对的 `19a4a88`，与测试包 Cargo.lock 一致。测试构建目录和 Python 测试依赖在临时目录。

```bash
cargo fmt --check
cargo build --locked
cargo test --locked
cargo build --locked --manifest-path tests/sdk-interop/Cargo.toml --bin sglang-check
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
python3 -B -m unittest discover -s scripts/sglang_opt -p 'test_*.py' -v
python3 -B tests/sglang_gateway.py
```

| 验证 | 结果 | 范围 |
|---|---:|---|
| [Rust 单元](rust.log) | 5/5 | 权限、输入、配额、优先级 |
| [Python 检查](unittest.log) | 13/13 | 原有盘点、启动参数、基线与优化版导入根目录、A05 |
| [SGLang 试验工具](sglang-opt.log) | 9/9 | 独立重复计分、启动元数据、冻结代码导出 |
| [协议集成](gateway.log) | 11/11 | 真实 Rust 进程和 SDK，WS 与 UDS、取消、分支、任务组、断线重放、越权、重复提交、错误流、模型核对及套接字保护。上游为按实际请求类型校验的 HTTP 模拟服务。 |

**通过边界**　以上功能检查须全部通过且无跳过。未在本机运行 SGLang CUDA、模型权重、实际 NCCL 或 GPU 资源回收测试。真机下一步为同一台八卡服务器直连和经网关成对运行，核对输入 token、输出、取消、缓存统计和分支隔离。业务质量、延迟及吞吐门槛待定，尚无整合后性能结论。
