# SGLang RTX PRO 6000 自动优化：设计、口径与操作（20261124）

以已复现的 SGLang 官方 RTX PRO 6000 配置为基线 B000，在后台自动寻找优化。目标是综合性能达到基线的 **2 倍**，兼顾多并发和多轮 KV 缓存复用。

- 进展页（每个试验后自动重写）：README_SGLang_RTX6000自动优化进展_20261124.md（本地或外部资料：`README_SGLang_RTX6000自动优化进展_20261124.md`）
- 立项分析（瓶颈画像与方向）：见本目录上一级 `sglang_official_agentx/` 的复现报告，以及会话中的优化方向分析
- 代码：`scripts/sglang_opt/`；结果：`/workspace/chenxiang/results/sglang_opt_rtx6000_20261124/`

## 1. 基线

- 配置：cookbook `hw=rtx6000, variant=flash-1017, quant=fp4, strategy=low-latency`，参数与 `scripts/sglang_repro/start_sglang_official_rtx6000.sh` 一致。即 TP8 + EP8、DSpark block 5、262K 上下文、mem 0.70、chunk 8192、max running 128。
- 运行方式：未改动的 `sglang/`（commit 33a03ba）及其 `.venv`。与官方部署相比只有三处不同：端口 31010；不经过 router；加了本地 `--admin-api-key`。管理密钥存放在结果目录的 `.admin_key`，只用于调用 `/flush_cache` 和 `/start_profile`，对性能没有影响。
- 测量方式：B000 在同一引擎实例内连跑 3 次，取中位数；每完成 12 个试验，重测一次基线（B0xx_recheck），用来监控漂移。

## 2. 测试套件（fast，约 17 分钟 + 引擎启动约 6 分钟）

每个性能单元开始前都会 `flush_cache`，各单元互相独立。所有请求为 `temperature=0`、流式；性能单元用固定输出长度（`ignore_eos`）。

| 单元 | 内容 | 作用 |
|---|---|---|
| `gate_smoke` | 4 条短对话 | 门禁 |
| `gsm8k_dev` | GSM8K **train** 集 200 题（不用正式 test/oracle 题） | 质量门：准确率 ≥ 基线 − 0.03 |
| `needle` | 合成 passkey 检索，约 32K / 100K / 200K 各 2 条 | 长上下文质量门：≥ 基线 − 1 |
| `consistency` | SPEED-Bench 16 条，128 token | 与基线逐词前缀一致率，只报告，不作门禁 |
| `mt_c1` | Thoughtworks 真实多轮 Agent 会话（SWE 轨迹），1 路，3 个会话 × ≤12 轮，上下文 20K–98K | 单流交互性、多轮前缀复用 |
| `mt_c16` | 同上，16 路并发，32 个会话 | **多并发 + KV 缓存复用** |
| `sharegpt_c128` | ShareGPT 640 条，128 并发 | 高并发吞吐 |
| `agentx_c4` | 官方 AgentX 客户端（agentx-harness 1.0.14），4 路，240 s，固定 seed | AgentX 口径交互性 |

另有两个可选单元：`agentx_c16`（16 路 600 s，用于 full 验证）；`profile`（torch profiler 抓 1×64K、16×24K 两种上下文的 decode 步，输出 rank0 的 kernel 耗时表）。

## 3. 评分与门禁

**综合分**是下面 5 项"候选值 / 基线值"比值的几何平均：

- `mt_c1.interactivity_p90`
- `mt_c16.interactivity_p90`
- `mt_c16.out_tok_s`
- `sharegpt_c128.out_tok_s`
- `agentx_c4.interactivity_p90`

其中 interactivity_p90 = 1 / P90(请求端到端耗时 / 输出 token 数)，包含首字等待，与 AgentX 的主指标同口径。

**有效试验**的条件：smoke 通过、GSM8K-dev 与 passkey 门禁通过、性能单元 0 失败（AgentX 错误率 ≤ 1%）。

**两档测试（2026-11-24 起）：**

- 扫参和 Agent 试验默认走"初筛档"（screen）：fast 全套去掉 AgentX，只按前 4 项算分。每个试验约 10 分钟，原来约 17 分钟。
- 初筛分高于当前最佳 × 1.02 的试验，自动加跑一次 fast 全套确认：2 次复测，按 5 项算分。
- 排行榜只按确认分排名。

**为什么这样分档：**基线 12 次复测显示：

- 吞吐指标很稳，变异系数只有 0.3%～0.6%；
- P90 交互性指标噪声较大，为 4%～6%；
- 单次综合分的波动约 ±2.7%。

AgentX 单元耗时约 345 秒，占整套测试的 35%，噪声也最大，所以只放在确认阶段跑。

**确认机制：**

- 单次分数超过当前最佳的 1.03 倍时，自动加跑 2 次复测（`_confirm`）。排行榜只按复测后的中位数排序，至少 2 组结果才算"确认"。
- 确认分 ≥ 2.0 时，再跑一次 full 验证：fast 全套加 `agentx_c16` 和 profile，分数需 ≥ 1.9。通过即判定目标达成，活动结束。

## 4. 优化流程（控制器自动推进，状态可断点续跑）

1. **baseline**：B000，3 次复测，并抓 profile。
2. **sweep**：14 个单旋钮试验，不改代码。
   - NCCL：`NCCL_PROTO` LL/LL128、`NCCL_ALGO` Tree、通道数。
   - DSpark：block 3/4。
   - prefill：chunk 16K/32K。
   - 并发与显存：max running 256、mem 0.80。
   - 调度：lpm、mixed chunk。
   - KV 缓存：HiCache（GPU→CPU，write_through）、page size 64。
3. **combine**：合并确认分 ≥ 1.02 的旋钮，跑 3 次复测并抓 profile（C01）。
4. **agent**：每轮启动一次无人值守的 Claude Code（`claude -p`，以 ychen 身份运行，单轮 ≤ 4 h，最多 60 轮）。每轮依次：
   - 读排行榜、profile 和历史笔记；
   - 在 `sglang-opt/`（分支 `opt/rtx6000-20261124`）里改代码并提交；
   - 在开发引擎（端口 31020）上验证能正确出答案；
   - 写 `plan.json`，提出 ≤ 6 个试验，由控制器统一评分；
   - 写中文 `summary.md`，并追加 `agent_notes.md` 作为跨轮记忆。
5. **done**：目标确认达成，或轮次用完，或 Agent 说明无法继续推进。

提示词见 `scripts/sglang_opt/PROMPT.md`。其中的"Priority roadmap"一节是 2026-11-24 依据基线 profile 和扫参结果排定的优先级，Agent 按这个顺序推进：

- **P0 通信**：PCIe 自定义 all-reduce、融合 RMSNorm、量化通信、DP-attention、计算与通信重叠。
- **P1**：MoE FP4 分组 GEMM；按 batch 动态调整推测块大小。
- **P2**：注意力 decode 上限、`hc_mix` 融合、wmma 小 GEMM；KV 缓存与调度。Agent 只能改 `sglang-opt/`，不能读正式考题（oracles/quality/manifests），只能通过 `dev_engine.py` 使用 GPU。

**代码试验的运行方式：**

- 每个被测 commit 冻结成 `sglang-opt-runs/<sha12>`（git worktree）。
- 运行时设 `PYTHONPATH=<worktree>/python`，配合基线解释器使用。
- 基线树和 `.venv` 不动，任何时候都可以重跑 B000。

## 5. Supervisor 程序

| 程序 | 作用 |
|---|---|
| `chenxiang-baseline-sglang-opt-controller` | 控制器（root，autorestart=unexpected） |
| `chenxiang-baseline-sglang-opt-engine` | 试验引擎，端口 31010 |
| `chenxiang-baseline-sglang-opt-dev` | Agent 开发引擎，端口 31020 |

程序名都以 `chenxiang-baseline-` 开头，因此 **DeepInfer 后台 Agent 在整个活动期间会让出 GPU**。

## 6. 查看与控制

```
cat /workspace/chenxiang/results/sglang_opt_rtx6000_20261124/status.json
tail -f /workspace/chenxiang/results/sglang_opt_rtx6000_20261124/controller.log
```

- **暂停**（当前试验或轮次结束后释放 GPU，比如要临时启动官方服务）：`touch /workspace/chenxiang/results/sglang_opt_rtx6000_20261124/PAUSE`；删除该文件即恢复。`serve_official.sh start` 发现优化引擎在跑时会拒绝启动，并提示这一步。
- **停止**：`touch .../STOP`。控制器在当前步骤结束后退出；要立即停，执行 `sudo supervisorctl stop chenxiang-baseline-sglang-opt-controller chenxiang-baseline-sglang-opt-engine chenxiang-baseline-sglang-opt-dev`。
- **继续**：删除 STOP 文件后 `sudo supervisorctl start chenxiang-baseline-sglang-opt-controller`。会从 `state.json` 断点继续。
- **调整**：环境变量 `OPT_TARGET`、`OPT_MAX_ROUNDS`、`OPT_ROUND_TIMEOUT`，在 supervisor conf 的 `environment` 里设置。

## 7. 注意事项

- 8 卡开发机的结果只作为开发实测，不换算成比赛（16 × Max-Q）分数。
- 最终结论要用项目正式质量集（Fast48、RULER）再验证一次，由人工触发，不进入调优循环。
- 推测解码对综合分的影响取决于真实文本的接受率：mt/sharegpt 用真实文本；AgentX 用合成哈希文本，接受率偏高。报告中要分别看各项比值，不能只看综合分。
- Agent 轮次会消耗 ychen 账号的 Claude Code 用量。遇到用量上限时，控制器自动退避重试，间隔从 30 分钟加倍，最长 4 小时。

## 8. 外部论文/框架与本地调研补充评估（2026-11-24）

> 仅存档：按用户决定，本节**不作为优化依据**，未写入 Agent 提示词，也没有加入试验队列。

评估对象是本机：

- 2 × AMD EPYC 9575F；GPU 0–3 在 socket 0，GPU 4–7 在 socket 1；同一对 GPU 共用 PCIe 交换机。
- KV 已是 fp8_e4m3；decoder SWA bounded replay 默认开启。

### 8.1 通信（修正 P0 预期）

- **扁平 8 卡 one-shot 在本机大概率变慢。** rtx6kpro 在 RTX PRO 6000 上实测 PCIe one-shot all-reduce：
  - 4 卡、同一 NUMA：+7%～11%；
  - 8 卡、双 EPYC 跨 socket：不开 MTP 时 +7.2%；开 MTP 后 −4.3% / −5.2% / −15.7%（上下文 0 / 16K / 32K）。

  本机正是双 EPYC 加推测解码，所以只有"先在交换机对或 socket 内归约，再做一次跨 socket 交换、仅对 ≤ 48 KB 消息启用"的分层方案值得做。预期收益 +5%～15%，不是之前估计的 +20%～40%。
- **NCCL 拓扑 XML（`NCCL_GRAPH_FILE`）**：对方把 32 KB all-reduce 从 48 µs 降到 26 µs。只改环境变量，成本很低，可以作为试验。
- **MSCCL++**：`--enable-mscclpp` 在本机版本中已存在，可以作为一个旋钮试验。
- **flashinfer allreduce fusion 不支持 SM120**，不必再试。
- **减少或合并层内集合通信、计算与通信重叠**，本地文档有正面证据：
  - DeepInfer 合并层内通信后，时间 −11.6% / −13.1%；
  - OverlapAdvisor 在本地调研中排第 1。

  这两项的优先级不低于自定义 all-reduce。

### 8.2 MoE 与推测解码（支持 P1）

- **MoE GEMM 应按 verify 的真实形状调优。** DSpark 每一步中，verify 占约 83%。MoE 在 M≈64～384 区间偏弱，换 GEMM 路径后能 +21%。所以要针对 M = 6 × batch 来调，而不是笼统的"小 M"。
- **M=1 专用 MoE decode kernel**：对方实测端到端 +4.9%。
- **按 batch 自适应推测长度**：Nightjar 论文报告吞吐最高 +27%，与我们扫参看到的块大小取舍一致。

### 8.3 KV 缓存与调度（用户关注点）

**判断：**本机 KV 池基本没用满，前缀命中率约 90%（理论上限 94.5%）。因此下面这类"省容量"的方法在当前评测上收益很小，有损的还可能过不了门禁，**不优先做**：

- KV 量化到 nvfp4；
- H2O / SnapKV / StreamingLLM 类淘汰；
- ECHO / SlackTier 卸载；
- 单机 PD 分离。

**值得做的，按成本从低到高：**

1. **旋钮级试验**（本机版本都已支持）：
   - `SGLANG_ENABLE_UNIFIED_RADIX_TREE=1` 配合 `--enable-session-radix-cache`。LMSYS 报告 DSV4-Pro 命中率 42% → 51%，bs128 时 TTFT −11%；Rust 核心实验版 SWA TTFT −38%。
   - `--enable-encoder-swa-bounded-replay`（实验特性）。
   - 如果 S11 结果中性，再按 LMSYS 的 DSV4 配方重试 HiCache：`page_first` + `kernel` IO + page 64。
   - 这些收益主要体现在 TTFT 长尾和更高并发上。
2. **prefill/decode 干扰调度**：这是影响交互性 p90 的真正杠杆（AgentX TTFT p90 约 0.92 s，mt_c16 约 2 s）。做法：
   - 多轮会话中短的增量 prefill 优先于长的冷 prefill（PLA-Serve、AgentServe，后者 TTFT 最多快 2.8 倍）；
   - 自适应 chunk：没有 decode 在跑时用大 chunk，否则用小 chunk（arXiv 2609.07883、FlowPrefill）。
   - 静态把 chunk 调到 16K/32K，扫参结果是中性或变差。
3. **淘汰策略**（CacheScout：命中率 +10～18 个点、TTFT −18%～45%；另有研究指出 LRU 本身很稳）：只有缓存承压时才有意义。等并发提高以后再看。

### 8.4 本地调研文档覆盖情况

共 12 份文档：

- **方法清单**：MoE 时间线 92 项、四框架支持矩阵、框架外论文调研。KV 相关方法（KIVI、SnapKV、ShadowKV、CacheBlend、ECHO、SlackTier 等）在 V4.1 上全部标为"未证实"。
- **本机实测结论**：只有 AgentX 复现给出的 90.6% 命中率，以及本次扫参。
- **未覆盖**：本地没有 Dynamo KVBM 的资料，LMCache 只有链接。

### 8.5 主要来源

- https://github.com/local-inference-lab/rtx6kpro/tree/master/optimization （pcie-oneshot-allreduce、nccl-tuning、dspark-upstream-consolidation、b12x-*）
- https://www.lmsys.org/blog/2026-08-11-unified-radix-cache
- https://www.lmsys.org/blog/2026-09-10-deepseek-v41
- https://www.lmsys.org/blog/2025-09-10-sglang-hicache/
- https://vllm.ai/blog/2026-04-24-deepseek-v4
- arXiv 2512.22420（Nightjar）、2608.14624（CacheScout）、2609.28870（"When Fancy Eviction Fails"）、2601.11589（PLA-Serve）、2603.10342（AgentServe）、2602.16603（FlowPrefill）、2609.07883（自适应 chunk）

## 9. 依据 GAAC agent 负载报告补充的优化方向（2026-11-24，已写入 PROMPT.md）

来源：`docs/overview/GAAC 推理服务初步性能报告_20261124_图片版.pdf`。测试条件：同一台 8 卡机、官方配置；AgentX 真实 256K 轨迹，c8、c16、c32 各 3600 秒；平均输入约 10 万 token；命中率约 94.5%。

**报告揭示的瓶颈：**

- **decode 随并发变慢、长尾严重**：c8 → c32 时，单请求速度从 125 降到 53 tok/s，ITL P99 从 17 ms 升到 81 ms。原因是每个请求仍有约 5 千新 token 的 prefill 插进 decode。
- **首字延迟长尾**：TTFT P99 从 3.5 s 升到 10.3 s，来自长的首次请求或未命中请求造成的队头阻塞。
- **低命中过载**：Mooncake 原速回放时，成功请求的 TTFT P50 为 3.0 s，46% 的请求被 router 拒绝（在途请求超过 128）。

**补充进优化路线的方向：**

| 优先级 | 方向 | 内容 |
|---|---|---|
| P1 | prefill/decode 干扰调度 | 每步 prefill 预算随正在 decode 的请求数调整；多轮会话的短增量 prefill 优先；动态 chunk；mixed chunk。评估时要看 ITL P99、TTFT P99，不能只看 P50。 |
| P1 | 长上下文 prefill 加速 | 先 profile 冷的 64K～128K prefill，再加速主要 kernel：sparse MLA prefill（SM120 上目前关闭）、indexer、大 M 下的 MoE、大消息 all-reduce。 |
| P2 | 引擎侧过载稳健性 | 验证 max running 256 时的长尾表现；可选兼容性试验：`--context-length 524288`（真实 agent 在约 24.6 万 token 时触到 262K 上限），必须单独试验，不和性能改动混在一起。 |

**保留项（暂不做，后续单独立项专项优化）：KV cache 管理。**

- 范围：HiCache 主机/磁盘分层；持续负载下的保留时间（报告实测：30 分钟写入约 5,200 万 token 后，4 万 token 的前缀被全部逐出，GPU 池为 1,156 万 token）；淘汰和会话感知策略；通过显存占比扩容；KV 量化或压缩。
- 处理方式：扫参中的 S11（HiCache）、S13（page 64）、S14（mem 0.80）照常测量，**只作参考，不进入合并阶段**（见 `controller.py` 中的 `KV_DEFERRED`）。Agent 提示词已注明本次活动不在这方面投入轮次。

**未纳入的部分：**

- router 排队策略：不在引擎优化范围内。
- Octos 上下文压缩配置、搜索网关工具重名：属于 agent 侧问题。
- `--enable-cache-report`：属于部署配置，Agent 可以在开发引擎上用它做诊断。

## 10. Agent 阶段提效（A + C + D，2026-11-24 起）

### A. GPU 共享，轮内提交、轮内拿结果

以前每轮 Agent 独占 GPU 最长 4 小时，结束后才统一跑它提出的试验。现在 Agent 和计分试验并行推进：

- **GPU 由控制器统一出借。** Agent 用 `agentctl.py gpu-acquire` 申请，控制器在两个试验之间借出 8 张卡。
  - 每次最多借 60 分钟；队列里有试验在等时，借用和试验交替进行。
  - 归还、到期或本轮结束时，控制器会停掉开发引擎，并清理 Agent 的 GPU 进程。
  - `dev_engine.py start` 没有借用许可时会拒绝启动。
- **Agent 随时提交试验。** 改动在开发引擎上验证正确后，立刻用 `agentctl.py submit` 提交。
  - 约 20 秒内完成校验，然后进入队列。
  - Agent 用 `result` / `wait` 在同一轮里读回分数，接着迭代。
  - 每轮最多 10 个试验；`plan.json` 仍然可用，没提交的会在本轮结束时入队。
- **轮次与试验重叠。** 上一轮的试验还在跑时（队列中 Agent 试验 ≤ 3 个），下一轮就可以开始。
- **控制器重启不影响 Agent。** 轮次进程独立于控制器，控制器重启后会重新接管正在进行的轮次。
- **数据文件**（均在 `OUT/` 下）：
  - `gpu/`：`request.json`、`grant.json`、`release.json`
  - `inbox/`：提交、校验结论、已入队
  - 每轮记录：`rounds/Rxxx/controller_round.json`

### C. 微基准工具（不加载模型，几十秒出结果）

- `scripts/sglang_opt/microbench/allreduce_bench.py`：8 卡 all-reduce。
  - 使用真实 decode 消息尺寸：hidden 5120 × bf16，1～768 token，即 10 KiB～7.5 MiB。
  - NCCL 与自定义实现对比，分 eager 和 CUDA Graph 两种模式，并做正确性校验。
  - NCCL 基线结果保存在 `OUT/microbench_allreduce_nccl_baseline.json`。
- `scripts/sglang_opt/microbench/op_bench.py`：单卡 kernel 计时和误差工具，附真实 decode 形状。
  - verify 时 M = 6 × batch；每卡 48 个本地专家等。

### D. 轮次时长

单轮上限从 4 小时降到 **2 小时**（`OPT_ROUND_TIMEOUT`），最多 60 轮不变。

### 回退

改动前的代码和状态备份在 `OUT/backup_pre_ACD_0959/`。回退步骤：

1. 用备份覆盖 `scripts/sglang_opt/`；
2. 重启控制器。

旧代码会忽略状态文件里新增的字段。


> 发布说明：本页保留历史实验/研究口径；运行配置与最新验证范围见 `docs/release/REPRODUCIBILITY.md`。未随仓库分发的原件以文字路径标注。
