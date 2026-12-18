# OminiX DeepSeek-V4.1-Flash-1214 CUDA · OASP 与 SGLang

**第一阶段 · DS4F-1214-C0-G1**　[项目优化规则与执行指南 v0.7.1](CUDA-PLAN.md#optimization-policy) · [离线讨论页](docs/cuda-plan.html) · [通用算子仓](../OminiX-Cuda/README.md)

[执行报告](reports/phase1/index.html) · [运维与恢复](ops/phase1/README.md) · [指标](docs/metrics.md) · [测试数据与工具](tests/phase1/README.md)

v0.7.1 · 2026-12-17 · L0 工作区。项目只优化和验收 [DeepSeek-V4.1-Flash-1214](configs/models/1214.json)。当前基于 SGLang 优化推理性能、KV Cache 管理和系统韧性。已确认有效的实现默认启用，低收益与性能退化的实现仅供显式选择。C0 跑业务 Agent、配置提议和计分。G1 托管调度、构建、引擎和网关。下文是独立调试入口，常驻任务运行时避免重复启动。

Rust 网关现在可以把 OASP 文本与工具任务交给本地 SGLang 服务。SGLang 处理 DS4F 编码、推理、连续批处理、多卡通信和物理 KV。Rust 管理调用方权限、上下文树、幂等、组任务、断线重放与取消。验证范围以执行报告为准。

| 入口 | 作用 |
|---|---|
| [src/main.rs](src/main.rs) · [src/runtime.rs](src/runtime.rs) | 启动和任务生命周期。按参数选择一个执行后端。 |
| [src/sglang.rs](src/sglang.rs) · [src/runtime/remote.rs](src/runtime/remote.rs) | 校验服务模型、分词、消费生成流、取消以及结果回写。每个任务维护独立的异步流。 |
| [sglang-opt/](sglang-opt/) | 1214 项目基线和候选使用的 SGLang 源码。默认关闭有损通信和实验传输。 |
| [独立基线](../OminiX-ds4f-SGLang-base/GAAC.md) · [统一启动脚本](scripts/start_ds4f.py) | 同一台机器切换基线与优化版，核对实际加载路径及参数。 |
| [1214 模型清单](configs/models/1214.json) | B0、B1、B2 共用的权重修订与文件摘要。 |
| [八卡执行报告](reports/phase1/index.html) | 当前对照、质量检查、失败与复验记录。 |

## 连接 DS4F

前提是 Linux 八卡 RTX PRO 6000 Blackwell、1214 权重和兼容的 SGLang Python 环境。原环境包见 [历史清单](docs/environment/python_envs/sglang.txt)，其中可编辑安装的路径须换成本机路径。仓库不含权重、凭据和虚拟环境。当前为 TP8、EP8、G1 主存 Engram、DSpark block 5、双阶段 CUDA 图、前缀复用、上下文上限 32768。

第一终端在本目录执行。先将 `DEEPSEEK_MODEL_PATH` 指向权重目录，将 `SGLANG_PYTHON` 指向引擎环境中的 Python 绝对路径。基线默认导入相邻基线仓的 `upstream/main/python`。

```bash
python3 -B scripts/start_ds4f.py --engine opt --dry-run
python3 -B scripts/start_ds4f.py --engine opt
```

优化版监听 127.0.0.1 端口 31010。切换基线时先停止占用同组 GPU 的引擎，再改用 `--engine base`，默认端口 31000。两路均打开缓存报告。显式加 `--a05` 才打开 PCIe IPC All-Reduce 和 NCCL P2P Read。可设 `SGLANG_BASE_ROOT` 替换相邻基线路径。

第二终端在本目录执行。以下命令生成仅本机使用的开发凭据，已有文件不会被覆盖。Rust 工具链固定为 1.94.1，SGLang 模式无需编译 Candle CUDA。

```bash
mkdir -p configs
python3 - <<'PY'
import json, os, secrets
path = "configs/auth-dev.json"
if not os.path.exists(path):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump([dict(token=secrets.token_urlsafe(32), principal="dev", max_priority=140)], f)
PY
cargo run --locked -- --sglang-url http://127.0.0.1:31010 \
  --auth-config configs/auth-dev.json --uds .cache/oasp.sock
```

WS 入口为 `ws://127.0.0.1:18193/v1/oasp/ws`，以配置中的 Bearer 凭据鉴权。UDS 使用对端 UID。上游 SGLang 如要求鉴权，可为网关另设 `SGLANG_API_KEY`。建议只连接本机或受控隧道。网关 `--model-id`、`/v1/models` 和 OASP 握手均须返回 `deepseek-ai/DeepSeek-V4.1-Flash-1214`。

用已编译的 Rust SDK 测试程序检查上下文、文本生成和级联释放。服务需正在运行。

```bash
OASP_LIVE_URL="unix://$PWD/.cache/oasp.sock" cargo run --locked \
  --manifest-path tests/sdk-interop/Cargo.toml --bin sglang-check
```

## 当前适配范围

- OASP 使用 `oasp/1.0-draft` 已测子集。远程模式的 `ctx.fork` 默认 `none`，也接受 `lazy`。保存逻辑消息，调用 SGLang 分词，同一父上下文可并发派生。每次生成传递完整历史，缓存命中以引擎返回为准。句柄不代表物理驻留，删除句柄不保证立即释放 GPU 页。
- 客户端重连可用 `task.attach` 续收事件。网关按主体、模型、进程代次隔离缓存，使用服务端生成的请求 ID 调用 `/abort_request`。后端断流会报告失败，不能保证后端重启后恢复在途任务。
- 远程路径支持贪心文本、工具声明、流式调用及按 ID 回填。显式预热、KV 租约、禁止缓存读写、在途调优、独立调度策略均未打通。HTTP `/v1/responses` 为子集。网关同时在途上限 32，事件环有界，仍需验证慢客户端背压及长时间运行。
- 当前八卡推理使用 SGLang Python 服务。测试及验收只使用上文的 1214 链路。
