# 两机常驻执行 · DeepSeek-V4.1-Flash-1214

**当前选手容器**　按[arena-agent 与 arena-gpu1 接手步骤](ARENA.md)操作。C0 的 `/workspace/submission/larry_cx` 保存主副本，G1 的 `/scratch/submission/larry_cx` 为可清理副本。先用 `arena.sh status` 查询。下文涉及旧工作根、旧设备或 systemd 的操作仅适用于历史部署。

v0.6 · 2026-12-16 · L0　[目标](../../CUDA-PLAN.md) · [结果](../../reports/phase1/index.html) · [指标](../../docs/metrics.md)

**接手先读[项目优化规则](../../CUDA-PLAN.md#optimization-policy)。** G1 唯一被测模型为 [DeepSeek-V4.1-Flash-1214](../../configs/models/1214.json)。C0 的配置提议工具不参与被测模型性能统计。本手册记录已部署调度器的能力。它只评估有限参数，不能自动修改引擎或默认配置。对已确认有效的候选，开发者或开发 Agent 须在模型仓完成默认接入，验证无实验参数启动、实际命中、组合回归和回退。冻结基线须可独立复跑。未覆盖的缓存、韧性和框架缺陷另建复现与验收记录。

适用已部署的 G1 和 C0，Linux systemd 用户服务，工作根 `/home/gaac/larry_cx`，项目与私有 `.phase1` 同级。仅操作自己的 omx 服务。部署者检查 Linger、日志、模型校验、离线环境和 mTLS。下列操作从工作根执行。已配置主机可用 `bash OminiX-ds4f-Cuda/ops/phase1/services.sh g1 status` 查看状态，CPU 端将 g1 改为 c0。install 重建用户服务文件，start 启动，pause 暂停，resume 续跑。八卡调度由 G1 的 supervisor.py 承担，C0 负责本地模型提议、回执和评分。与指南远期设计相比，控制状态现存 G1，C0 保有原始 OASP 记录及去重回执。

| 主机 | 常驻程序 | 检查与控制 |
|---|---|---|
| C0 | omx-agent 从受控队列取任务。业务请求只走 OASP。Qwen2.5-Coder-1.5B-Instruct 仅在 C0 推理配置提议 | `systemctl --user status omx-agent` · `python3 -B OminiX-ds4f-Cuda/ops/phase1/link.py ping` |
| G1 | omx-bridge 提供双向 TLS。omx-plan 管理唯一八卡任务。omx-telemetry 在运行期每约 5 秒抽查逐卡利用率、功率、频率、显存及进程归属，每约 30 秒更新 HTML，终态退出。omx-gateway 与 omx-phase1-engine 按需启动 | `systemctl --user status omx-plan omx-bridge` · `cat .phase1/records/plan.json` |
| G1 暂停与续跑 | 保留任务 ID 和结果，不重复提交已完成的尝试 | `bash OminiX-ds4f-Cuda/ops/phase1/services.sh g1 pause` · `bash OminiX-ds4f-Cuda/ops/phase1/services.sh g1 resume` |
| G1 回退 | 先停计划，核对显存与身份，再用冻结 B1 验证。结束后停掉自有回退服务再续跑 | `systemd-run --user --collect --unit=omx-fallback -p UMask=0077 --working-directory="$PWD" /bin/bash "$PWD/OminiX-ds4f-Cuda/ops/phase1/engine.sh" opt` · `systemctl --user stop omx-fallback` |

- 状态文件用原子替换写入。每轮新编号。两端用户服务随系统启动。首次接手八卡后计 48 小时墙钟上限，首次等卡不计时。每项每个配置最多 2 次引擎尝试，每 15 秒查卡，单次加载等待至多 35 分钟。为本轮运行保护值，费用上限待定。需要 0–7 八张卡各自显存占用低于 1024 MiB、没有计算进程、工作区锁可用。G1 不再接受四卡模式。管理员释放占用后自动启动。开测与结束时校验引擎 TP8/EP8，检查每张卡计算进程的 cgroup 归属。该检查不能阻止其他用户在运行中另启任务。
- 执行 T1/T2 → B0 → B1 → 单项候选。每项检查 5 例 ID、工具回归、计数器和质量。C0 按实测提示本地模型在 IPC、P2P Read、门控预打包、分块、投机块长间选取，输出经白名单校验的配置补丁。生成无效记录回退。没有自由改写代码或执行模型生成命令的权限。通过快筛后才安排自比、三对正式配对、留出和回退。自动化最多到 REVIEW。T5 完整故障矩阵、独立重建、发布签核未完成前不写 DONE。
- 除文末列出的自动复验外，BLOCKED 需查 `.phase1/logs/<id>.log`、`.phase1/records/<id>/result.json` 和报告。修复后由维护者保留本轮记录并使用新运行编号，不能改写失败为通过。若手工频繁重启触发 systemd 启动频率上限，先解决具体原因，再对相应服务执行 `systemctl --user reset-failed omx-agent` 等。TLS 证书到期前须由部署者轮换。禁止导出 tls 目录、认证配置、未清理的引擎日志。
- G1 权重来自 `/mnt/arena/models/data1/DeepSeek-V4.1-Flash-1214`。`stage_model.py` 逐文件验证后在 `.phase1/DeepSeek-V4.1-Flash-1214` 写入 .verified。C0 仅读 /data1/models 下对应 tokenizer 和编码。版本见 [清单](../../configs/models/1214.json)。两个 Python 3.12 虚拟环境隔离，使用 uv、各自匹配的 CUDA 13 工具链和 `cuda_links.sh`。Rust 依赖固定 Cargo.lock，执行 `cargo build --locked --offline` 和 `cargo test --locked --offline`。新机器须重建环境、密钥并重新授权，仓库不携带凭据。
- 交互会话关闭不终止 systemd。报告生成入口 `python3 -B OminiX-ds4f-Cuda/ops/phase1/report.py --live`，同步后可在本地不带 --live 重建。G1 运行记录和 C0 轨迹分开保留，Mac 为导出快照。

### 预编译和留档

在 G1 工作根的独立 shell 中执行。先确认已有锁定环境、本机架构为 SM120、虚拟环境使用匹配的 nvcc 和运行库，且 baseenv 包含 nvidia-curand。预编译使用主机 CPU，避免占用其他作业的 GPU。对两端分别执行最后一行，对照源码清单。清单覆盖两仓业务改动、测试、启动器和指南，未列入的上游树按版本锁另验。

```bash
bash OminiX-ds4f-Cuda/ops/phase1/cuda_links.sh
source OminiX-ds4f-Cuda/ops/phase1/env.sh base
MAX_JOBS=8 FLASHINFER_CUDA_ARCH_LIST=12.0f CUDA_VISIBLE_DEVICES="" python -B "$M/ops/phase1/precompile.py"
python3 -B OminiX-ds4f-Cuda/ops/phase1/freeze.py --save
```

### 抽查和快照

执行 `python3 -B OminiX-ds4f-Cuda/tests/phase1/tools/test_telemetry.py` 检查抽样逻辑。`.phase1/records/<轮次>/gpu.jsonl` 保存每次采样的 0–7 号卡记录。加载、探针、Agent 验证、HTTP 和 OASP 分开标记。按上次已完成的步骤划分窗口，包含预热和发压间隙。八卡同时忙只表示同一次采样中八张卡利用率都大于零，且进程全部属于本轮。吞吐与计时使用请求记录。首轮功能验证只做起止归属核对，逐卡抽样从八卡 B0 加载期间启动。

对现有两仓工作区执行 `python3 -B OminiX-ds4f-Cuda/ops/phase1/archive.py --save`。在 `.phase1/snapshots` 保存代码包与逐文件清单，包含 freeze.py 列出的路径、Git 中的 sglang-opt 和 SDK 互操作源码，另记录链接目标。读取归档复算每项摘要。两机路径的时间戳可能不同，以 `source.json` 的 tree 比较源文件内容，sha256 校验该机的 tar。纯 SGLang 另按 UPSTREAM.lock 验证。源码包不含运行环境、模型和主机认证文件，复核归档不等于独立重建通过。


### 固定种子复验与恢复

G1 的 omx-recheck 只对 T1、B0 和 B1 完整通过单轮检查、却因贪心 ID 不一致而阻塞的情况执行一次复验。保留原始编号，以带 seed 的新编号重新执行三个步骤。传入相同的 `--random-seed 1214`，核验引擎回报的种子和实际图尺寸。后续候选继承该设置。复验仍有分歧时保持 BLOCKED，不进入正式选优。旧轮次的引擎种子不同，不能据此推断分歧原因。校验命令为 `python3 -B tests/phase1/tools/test_recheck.py` 和 `python3 -B -m unittest discover -s tests -p 'test*py'`。

同一配置最多两次引擎尝试。采样证实本轮与外部作业同时占卡时保留证据、作废该轮并重新等待，不占用引擎重试次数。48 小时总时限不重置。手工暂停使用 `bash OminiX-ds4f-Cuda/ops/phase1/services.sh g1 pause`，同时暂停复验和主调度。恢复用同一命令将 pause 换为 resume。核对[项目技能和现场作用域](../../docs/codex-setup.md)。

DISPATCH_STOPPED 表示 systemd 主进程仍存在但处于停止状态。核实授权与原因后，resume 对 T 状态只向本项目的调度主进程发 SIGCONT，保留原有引擎。小写 t 表示被调试器跟踪，须检查调试会话。PAUSED 表示调度已记下暂停点，resume 通过用户服务恢复。普通 start 不解除 T 状态。

### 固定种子后的环境交叉诊断

2026-12-17 的 1214 诊断使用现有 omx-plan、omx-telemetry 和 C0 Agent。原始计划保存在 G1 的 `.phase1/records/evidence/plan-<父计划 SHA-256>.json`。原 T1、B0、B1 三次固定种子结果保持只读。首次独占八卡后的 48 小时限额沿用至 2026-12-18 19:15（上海）。从 G1 工作根运行 `bash OminiX-ds4f-Cuda/ops/phase1/services.sh g1 status`。暂停与恢复分别用 `pause` 和 `resume`。不重复运行 arm。

1. `diag-cross` 使用项目 sglang-opt 源码，借用 baseenv 的 Torch、Triton、FlashInfer 和 CUDA 库，编译缓存隔离在 `.phase1/cache/cross`。当前 Python 3.12 环境仅补入 `.phase1/run/crossdeps/orjson`，它链接到 `.phase1/optenv/lib/python3.12/site-packages/orjson`。不写两套虚拟环境。单独检查参数时先在模型仓 `source ops/phase1/env.sh cross`，再执行 `python3 -B scripts/start_ds4f.py --engine cross --phase1-graphs --seed 1214 --dry-run`。
2. `diag-base` 和 `diag-opt` 复现上游与项目原始输出。每轮复查模型、五例 ID、实际 TP8/EP8、四项优化计数和 12 条 OASP 任务。另在计时外回放相同的输入 ID，保留前五个候选的对数概率与首次分歧。缺失分数不推算，回放与正常路径不一致时不使用该步分数。原始 logits 尚未采集。
3. 仅当两臂各自复现，且交叉环境和独立重启的 `diag-repeat` 都与原 B0 逐 token 一致，才在交叉环境快筛 4096 分块、PCIe IPC 和 NCCL P2P Read。未覆盖的原始 B1 分歧保持阻塞。没有修改原基线、正式门槛或默认参数。无论结果如何，诊断结束均保留 BLOCKED，按 `diagnosis.outcome` 和 [报告](../../reports/phase1/index.html)检查下一步。不可把诊断结果当作正式性能增益。

首次调度使用 `python3 -B ops/phase1/diagnose.py arm`，它只接受有完整证据且固定种子仍不一致的未过期计划。程序持有原调度锁，拒绝活动任务和重复登记。该步骤已在 G1 完成。后续继续由原用户服务托管。
