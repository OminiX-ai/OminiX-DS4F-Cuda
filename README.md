# OminiX DS4F CUDA · OASP 与 SGLang

v0.2.0 · 2026-12-16 · L0 本地开发稿

Rust 网关现在可以把 OASP 文本任务交给本地 SGLang 服务。SGLang 处理 DS4F 编码、推理、连续批处理、多卡通信和物理 KV。Rust 管理调用方权限、上下文树、幂等、组任务、断线重放与取消。原型的本地 Candle 后端继续支持 Qwen3。当前已通过本地模拟联调，GPU 联调待验证。

| 入口 | 作用 |
|---|---|
| [src/main.rs](src/main.rs) · [src/runtime.rs](src/runtime.rs) | 启动和任务生命周期。按参数选择一个执行后端。 |
| [src/sglang.rs](src/sglang.rs) · [src/runtime/remote.rs](src/runtime/remote.rs) | 校验服务模型、分词、消费生成流、取消以及结果回写。每个任务维护独立的异步流。 |
| [sglang-opt/](sglang-opt/) | 原优化版 `0958d8a` 的完整源码，保留 R004 实验代码，默认关闭有损通信和实验传输。 |
| [独立基线](../OminiX-ds4f-SGLang-base/GAAC.md) · [统一启动脚本](scripts/start_ds4f.py) | 同一台机器切换基线与优化版，核对实际加载路径及参数。 |
| [原型说明](README-mini.md) · [原型报告](index.html) | 只适用于迁入前的 Qwen3-0.6B、单张 RTX 3090、Candle FP32。 |
| [迁移及验收记录](reports/merge/README.md) | 源码与历史试验来源、当前测试结果、未决事项。 |

## 连接 DS4F

前提是 Linux 八卡 RTX PRO 6000 Blackwell、1017 权重和兼容的 SGLang Python 环境。原环境包见 [历史清单](docs/environment/python_envs/sglang.txt)，其中可编辑安装的路径须换成本机路径。仓库不含权重、凭据和虚拟环境。原始配置为 TP8、EP8、CPU Engram、DSpark block 5、上下文上限 262144。

第一终端在本目录执行。先将 `DEEPSEEK_MODEL_PATH` 指向权重目录，将 `SGLANG_PYTHON` 指向引擎环境中的 Python 绝对路径。默认使用相邻基线的 `.venv/bin/python`。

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

WS 入口为 `ws://127.0.0.1:18193/v1/oasp/ws`，以配置中的 Bearer 凭据鉴权。UDS 使用对端 UID。上游 SGLang 如要求鉴权，可为网关另设 `SGLANG_API_KEY`。建议只连接本机或受控隧道。若使用其他服务别名，网关的 `--model-id` 必须与 `/v1/models` 一致。1017 以外的模型需独立验证。

用已编译的 Rust SDK 测试程序检查上下文、文本生成和级联释放。服务需正在运行。

```bash
OASP_LIVE_URL="unix://$PWD/.cache/oasp.sock" cargo run --locked \
  --manifest-path tests/sdk-interop/Cargo.toml --bin sglang-check
```

## 当前适配范围

- OASP 使用 `oasp/1.0-draft` 已测子集。远程模式的 `ctx.fork` 默认 `none`，也接受 `lazy`。保存逻辑消息，调用 SGLang 分词，同一父上下文可并发派生。每次生成传递完整历史，缓存命中以引擎返回为准。句柄不代表物理驻留，删除句柄不保证立即释放 GPU 页。
- 客户端重连可用 `task.attach` 续收事件。网关按主体、模型、进程代次隔离缓存，使用服务端生成的请求 ID 调用 `/abort_request`。后端断流会报告失败，不能保证后端重启后恢复在途任务。
- 当前远程路径只接受贪心文本。显式预热、KV 租约、禁止缓存读写、在途调优、独立调度策略、结构化工具生成均未打通。HTTP `/v1/responses` 为子集。网关同时在途上限 32，事件环有界，仍需验证慢客户端背压及长时间运行。
- 本地 Candle 路径仍用 `--model-dir` 和 `--features cuda`。既有 Qwen3 原型和历史脚本保留原测试口径。使用远程模式意味着运行链路依赖 SGLang Python 服务。
