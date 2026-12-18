# 选手环境 · DeepSeek-V4.1-Flash-1214 八卡快测

2026-12-18 · L0 工作记录 · 批次 `arena-gpu1-20261218`

## 位置和身份

仅使用以下两台机器。通过此前已信任的主机密钥核实指纹，分别检查 hostname 和工作根。禁止连接其他节点。

```bash
ssh -i ~/.ssh/edgepod-tester1.key -p 22220 root@ssh-agent.gaac.cloud
ssh -i ~/.ssh/edgepod-tester1.key -p 22220 root@ssh-gpu1.gaac.cloud
```

只使用本次指定的选手入口与选手密钥。容器内的 root 是选手入口提供的用户。禁止借用宿主运维账号、运维跳板或其他租户的任务。只有收到新的明确指令才可使用运维身份。

| 节点 | 工作根 | 用途 |
| --- | --- | --- |
| arena-agent，C0 | `/workspace/submission/larry_cx` | 持久开发主副本、CPU Agent、测试请求与回执、GPU 记录镜像 |
| arena-gpu1，G1 | `/scratch/submission/larry_cx` | 八卡推理与本地模型镜像。重置时清空 |
| Mac | `/Users/chenxiang/GAAC/DS4F-1214` | 分阶段接收 C0 源码和快照，保留旧批次 |

在 C0 修改并测试源码，传到 G1 同级路径并核对摘要。只向 Mac 同步明确变更的文件，核实本地是否已有新改动。不得覆盖用户本地工作或把旧机的 plan、队列、TLS 目录灌入新环境。

## 提交目录与运行凭据

平台冻结时会将 C0 的 `/workspace/submission/` 同步至 G1 的 `/scratch/submission/`。两端均保留平台文件 `start.sh`、`README.txt` 和 `test.md` 在提交根目录。项目代码、结论和归档统一放在下一级 `larry_cx/`。以下相对路径从该工作根开始。C0 的 `.phase1/campaigns/arena-gpu1-20261218/` 保存本批记录，`.delivery/` 保存源码恢复包。原始日志、已校验历史归档中的路径反映采集当时的环境。首次接手以当前目录和 `arena.sh status` 为准。状态中的历史遥测不表示当前占用。

本次选手环境的运行证书与密钥在提交目录外的 `/workspace/.submission-private/tls/` 和 `/scratch/.submission-private/tls/`。不随提交包同步，重置后需另行配置。平台预置的 `../start.sh` 保持原样。其当前内容只打印模型目录，尚未提供提交用的冷启动服务。路径迁移完成不代表通过最终交付验收。

## 当前执行方式

本批只用 [main-99420f1a](../../../OminiX-ds4f-SGLang-base/main-99420f1a.json)。首选 C0 持久副本的 `.phase1/upstream/99420f1a`，恢复到 G1 同名路径后核对 commit、tree、洁净状态和客户端。G1 缺少前台工具时将 C0 当前批次 `foreground_v2.py` 放到 G1 的 `.phase1/jobs/`，由入口核对摘要。两端先查 `bash OminiX-ds4f-Cuda/ops/phase1/arena.sh status`，独立诊断另看 `.phase1/records/p1-main-99420f1a-*/result.json` 与现场占用。旧计划 PAUSED 不代表新诊断已结束。

在 G1 工作根的 Bash 子 shell 运行。清空闲卡检查只读，发现占用即停止启动。

```bash
set -eu
umask 077
export OMX_ARENA=1 OMX_MAIN_BATCH=99420f1a NO_PROXY=127.0.0.1,localhost
source OminiX-ds4f-Cuda/ops/phase1/env.sh base
python -B "$M/ops/phase1/main_trial.py" check
# 仅在另有新假设或另一配置时，设置未用过的 RUN_ID 再执行一轮
# python -Bu "$M/ops/phase1/main_trial.py" "$RUN_ID"
```

编号为 `p1-main-99420f1a-{tp8,dp8}-NN`。两臂使用同一引擎与客户端，TP8 先跑，DP8 指 Attention DP8 加 DP LM Head，保持单副本。真实终端每 90 秒内发送一行 `continue`，否则终止自有进程。前台只测直连 quick，TP8 在计时结束后单独剖析，禁止自动晋级。回传 result、GPU 采样和请求证据到 C0 批次下 `main-99420f1a/`，禁止同步含认证信息的原始服务日志。

平台契约见两端提交根 `README.txt`。项目内 `python -B "$M/ops/phase1/rehearse.py"` 只读检查 MODELS_DIR 的指定模型、元数据、分片大小、干净源码与 SERVE_PORT（默认 8000）。独立前台服务演练需显式传入 `--serve` 并独占八卡。全量权重摘要、依赖、/health 和 /v1/models、超时与自有进程回收均须复核。基础镜像 edgepod-arena-base，依赖清单以本批次环境快照、上游 python/pyproject.toml 与实测为准。未通过干净容器冷启动前不得提交。平台入口和凭据不随项目包变更。

### 历史记录与前台工具

第 11–18 轮归档在 C0 的 `.delivery/pre-L6-epoch18/` 和 Mac 对应批次下的 `pre-L6-epoch18/`。当前先复核纯上游性能，诊断单独编号，不更新旧计划。按[实施指南](../../CUDA-PLAN.md#optimization-policy)串行验收 L6 至 L1。

用户于 2026-12-18 指定只在当前会话前台运行。旧的后台任务已停止，未收到明确指示前不执行 resume 或启用守护进程。下文的 tmux 和周期镜像说明用于解释既有部署。关闭旧任务后，手动通过两端选手 SSH 传递白名单记录，核对 SHA-256 后更新快照。

从第 17 轮起，前台工具在 C0 工作根的 `.phase1/campaigns/arena-gpu1-20261218/foreground_v2.py`，G1 对应 `.phase1/jobs/foreground_v2.py`。工具将等待整组回执的时间延长到 420 秒，单请求时限不变。旧的 foreground.py 仅保留为 15、16 轮证据。在连接的终端中一次只测一个候选。先核实 PAUSED、旧任务退出和八卡空闲。G1 需要真实前台终端及本次的运行环境，使用 `gpu prefill` 等明确参数。工具不复用运行编号。允许对第 16 轮已确认的握手失败单独完整复测一次。发送 `continue` 换行保持当前轮次。若 90 秒没有输入，或收到终端挂断信号，程序进入清理，记录中断。看到 CALL_C0 时在 C0 前台以 `cpu` 和对应的准确任务 ID 同步执行一次。不要重复提交工具操作。完成后核查计划 PAUSED、GPU 实时占用和回执。未做强制断电验证。

## 接手及控制

以下命令都在对应工作根执行。先检查主机名、账户、目录、队列、当前服务及本批次编号。原后台部署以独立 tmux 会话托管，无需 systemd。SSH 或 Codex 断开不结束会话。环境重置会结束 GPU 任务。

```bash
bash OminiX-ds4f-Cuda/ops/phase1/arena.sh status
tmux -L submission ls
```

- G1 的 `.phase1/records/plan.json` 是现场计划。每轮都有独立的 result.json、gpu.jsonl 和日志。检查生成序列、实发数、峰值并发和运行计数。加载期间不得把 GPU 显存占用当成已通过。
- C0 每 30 秒用相互验证的 TLS 拉取新增可归档证据，存入 `.phase1/campaigns/arena-gpu1-20261218/g1/records/`。核对其同级 `receipt.json` 的时间及各文件 SHA-256。CPU 流量、Agent 轨迹和工具账本在 C0 的 `.phase1/records/`。回传间隔和中断期间的最后增量可能丢失。
- 两机各自的 `OminiX-ds4f-Cuda/reports/phase1/index.html` 是该机的渲染结果，按快照时间解读。Mac 分批存放，查看工作区首页。
- 需要暂停时在 G1 将上述 status 改为 pause，等待 PAUSED 和 C0 的回执后再操作。需要停止全部项目服务时，在 G1、C0 依次执行 stop。仅在用户明确指定后台续跑且已确认队列可恢复时，先 C0 后 G1 执行 resume。终态和耗尽重试次数的任务需要先查证据。中断时不得重复执行结果未知的工具操作。
- 重置 G1 前核实 C0 镜像和代码已落盘。重置后从 C0 当前三仓和同级规则重新部署，重新校验模型、编译网关、配置独立工作环境和双向 TLS，并检查新地址及主机身份。归档脚本仅作参考，不能直接重放。未测试重置后的完整恢复。

## 实测边界

历史批次从编号 11 开始，旧机 1–10 号记录保留在 Mac。新设备重做 T1 功能测试、B0 上游、B1 优化仓原始版本。B0 使用锁定的 9b0ad089，B1 取模型仓本次同步的 sglang-opt。共享镜像中的 PyTorch 2.15.0+cu134、FlashInfer 0.7.6.post1、Triton 3.9.0，B1 在私有环境补 orjson。单机 TP8/EP8，种子 1214，启用 DSpark、预填充和解码图、Radix。B2 参数只在独立候选轮次使用。

T1 的网关为调试版，仅做功能验证。B0、B1 和后续候选统一使用锁定的 Release 网关。G1 的 `.phase1/jobs/release1.sh` 和 `releasesdk1.sh` 记录实际构建与测试过程。对镜像已有的 stable 工具链执行 `cargo build --release --locked --offline` 和 `cargo test --release --locked --offline`，用 Release 网关通过 SDK 互通测试后锁定 `.phase1/run/gateway-release.sha256`。本次 SHA-256 为 `8a4744647855f484a5faf43b4fc95343c91b166c21eac7ad93c2ef6c9c324ddf`。网关启动前逐次核对，缺失或不匹配会停止。跨机重建须重新核验，不能沿用旧二进制摘要作为新测量。测试时 SDK 检查程序自身使用调试版。

C0 的 `.delivery/` 保存初始归档、配套源码改动包、清单和 SDK bundle。恢复到新的空目录时依次用 `tar --no-same-owner -xzf` 解开初始归档及同版本改动包，以免保留 Mac 的用户编号导致 Git 拒绝读取。随后用 manifest.py 核对文件及基线锁定。不得在有改动的目录执行覆盖解包。

按[快测工具](../../tests/phase1/README.md)执行 HTTP 和跨机 OASP。以完整 5 例贪心输出、12 项 Agent、优化命中及负载一致为前提。首轮只给观测值和单轮差异，正式收益仍按[验收指南](../../CUDA-PLAN.md)复验。初始 CPU 探针误将编码函数当成分词器对象，已改为生成 8192 token 实际输入验证。SM120 融合 MoE 已从镜像预编译模块加载，停止重复的单独离线编译。容器未授予 NUMA 内存绑定权限，仅按现有 CPU 亲和运行。

