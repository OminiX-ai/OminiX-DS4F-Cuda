# DeepSeek-V4.1-Flash-1214 测试目录

## main-99420f1a 专项矩阵

[现行指南](../../CUDA-PLAN.md#optimization-policy)规定唯一验收门槛。[前台入口](../../ops/phase1/ARENA.md)核验锁和实际配置。quick 用于排错，formal 用于正式判定，A–D 只作专项。运行 `python3 -B tests/phase1/tools/matrix.py --context 65536` 仅列预算。模型 config 标称 1048576，不能据此认定 262144 实测通过。

| 组 | 输入 → 输出 | 并发与方法 |
|---|---|---|
| A 校准 | 1024 → 1024 | 1/16/32/64/128，3C 条。优先 32、128。用 [calibration.py](tools/calibration.py) 逐格调同提交 server_traffic。种子 1214，固定 token ID 长度，ShareGPT random 与 random-ids 分开。记录数据 SHA、预热后清理响应与实际命中。 |
| B Prefill | 4096/16384/32768/65536 → 16 | 依次为 1、8 / 1、4 / 1、4 / 1。不得截短输入以符合上下文。 |
| C Decode | 4096 → 512，32768 → 512，49152 → 256 | 依次为 1、16、64、128、256 / 1、16、64 / 16、64。 |
| D 混合和缓存 | 4K/8K/16K/32K → 512，另测 16 会话 × 4 轮 | 固定并发 16 和泊松 4/6/8 req/s，保留计划和实际到达。多轮初始 20480，追加真实输出及 128 token。容量诊断另测并发 256/384/512。 |

B–D 由 [matrix.py](tools/matrix.py) 提供逐格 `run_cell`，仅由已独占服务的前台驱动调用。先做不计时预热与缓存核验，按实际每组池容量、KV 放大与峰值余量保守放行。例，32768+512=33280 超过 32768，须升至 65536 档，并发 16 最少预留 532480 token 的逻辑预算。OMX_CONTEXT 同时控制引擎和 Gateway。Prefill 图上下文由 --graph-context 单独控制，初始 12288。全局 Chunk 8192 在 Attention DP8 下每组为 1024，图桶不超过 1024。检查实际 max-prefill-tokens 和逐 rank 负载。Attention DP8 的重复前缀探针通过 routed_dp_rank=0 固定在同一个 rank，只验证该 rank 的复用能力。计时流量仍用原生路由，跨 rank 命中另验。

`boundaries` 按真实页、Chunk、图桶生成边界前后和奇数长度，另测 16/32/48/64K。覆盖冷、热、增量后缀、混批、空闲 DP rank。对比图捕获/重放/回退和相同输入的输出一致性。原精确桶仅作起点。记录首个 token 分歧、非计时回放、必要的 logprob、NaN/Inf 和重复生成。补测 GSM8K、Needle、代码、JSON 与工具参数。原始失败不能覆盖。OASP 12 项、编码 5 项和正式留出复验继续独立执行。

## DP8 交叉回放

本批锁 `99420f1a`。上游 `python/sglang/srt/arg_groups/speculative_hook.py:876–878` 强制 DSpark 在 Attention DP 下使用 DP LM Head。两臂均启用，保持 `--attention-dp 8 --dp-lm-head`、TP8/EP8、双阶段图、Radix、CPU per_node 和种子 1214。按 `layers/engram.py:1268–1300,1751–1778`，auto 可选 all_to_all，具体批次仍可能因形状回落到全局缓冲。显式 `--engram-lookup all_reduce` 只选全局缓冲路径。以实际结果和运行日志为准，配置开关不证明每次都走了某个内核。

先做五例编码和贪心检查。独立诊断每次只发一个 /generate，五例分别路由到 0–7 共 40 个输入与 rank 组合，再将 40 条按相反顺序发送。核对实际 rank、输入长度和摘要、空缓存命中、输出与首处分歧。比较同一组合两遍的 ID、同例八个 rank 的 ID、与纯 TP8 的 ID。每臂完整保留 80 条及 Top-5 分数。改变通信方式时复用相同顺序。相同输出只能说明本组样本未见差别。无法从该试验单独归因到算子，未通过正确性时不得计时或启用。

## 历史回放

固定种子复验之后的 [环境交叉诊断](../../ops/phase1/README.md#固定种子后的环境交叉诊断) 用 [greedy_trace.py](tools/greedy_trace.py) 追加非计时回放。仅在分歧步之前的输出相同且回放复现该步时报告对数概率差。例如左候选为 −0.4、右候选为 −0.8，则分差为 −0.4 − (−0.8) = 0.4，单位为自然对数。它不能替代原始 logits 或五例逐 ID 比较。

长输入复算针对 `p1-b0-seed-7` 和 `p1-b1-seed-8` 的 quick-v1。G1 用 `python3 -B tests/phase1/tools/prefill.py extract` 导出限定字段。将输出传给有两端记录的模型仓 `python3 -B tests/phase1/tools/prefill.py summarize` 的标准输入，结果见 [prefill.json](../../reports/phase1/prefill.json)。每轮按 HTTP、OASP 顺序各排除 2 批预热，检查 16 批各 8192 token、每批一条新请求、无前缀命中且使用图。相邻首响应间隔按各自客户端的单调时钟计算，先排序再取 15 个差值的第 8 小值。发送跨度为最晚减最早发出时间。该方法仅适用于上述两轮。

v0.9 · L0　[指标](../../docs/metrics.md) · [启动与续跑](../../ops/phase1/README.md) · [结果报告](../../reports/phase1/index.html)

B0、B1、B2 均使用 [DeepSeek-V4.1-Flash-1214](../../configs/models/1214.json)。先核对模型身份、权重修订和编码，再用快速集排错，保留输出、逐请求记录、失败和重试。对照与候选使用同一程序、数据版本、轮次、参数和卡组。只在有可复现收益时启动正式配对。每组都开启投机、预填充图、解码图、Radix 缓存并验证计数。

| 入口 | 用途 |
|---|---|
| [encoding.json](data/encoding.json) | 5 个固定编码样例，包括字面标记、工具顺序与逆序。逐一比对离线、/tokenize 和实际推理请求的 prompt IDs |
| [agent.json](data/agent.json) · [agent.py](tools/agent.py) | 分支、单工具、并行逆序、工具超时、断线重放、取消隔离各 2 条。C0 文件、回执 SQLite 和事件序列逐条存档 |
| [quick.json](data/quick.json) | 默认每臂 2 格，512/C1 和 8192/C16，预热各 2，计时各 16。每条最多 128 输出，单轮 |
| [formal.json](data/formal.json) | 512 与 8192 × C1 与 C16，每臂每格预热 16、计时 128，3 对交替。留出轮号 1000–1002，其他轮号 0–2 |
| [bench.py](tools/bench.py) | 按源文件哈希校验 tokenizer 和编码。用固定种子、轮次、格和样本序号生成唯一前缀与填充，反复编码至精确长度，保存输入 ID 的 SHA-256。每格另记实际输入输出和缓存命中 |
| [planner.py](tools/planner.py) | 本地离线模型选择下一项允许的配置变更。独立读取 OASP 原始记录计算配对结果 |
| [suite127.json](data/suite127.json) · [harbor](harbor/) | 上游 87+20+20 个任务的 ID 和三个原始参考脚本，保留 MIT 许可。任务包、沙箱、Octos、OminiX-API 专用端点另需准备，未计入本地两套数据 |

参考 [Ascend 0d8cbf8 的脚本](https://github.com/OminiX-ai/OminiX-ds4f-ascend/tree/0d8cbf8717e914eb50e006785522472a7b49a269/scripts) 与 [完整结果](https://github.com/OminiX-ai/OminiX-ds4f-ascend/tree/0d8cbf8717e914eb50e006785522472a7b49a269/docs/benchmarks)。ID 取自 `{tb21,algo20,fcs20}_1214_native_oasp_low_20261214.csv`。本项目复用套件组织、OASP 任务轨迹和重复前缀测量思路，CUDA 路径独立实现。复用探针以相同 512 token 输入发两次，另报第二次缓存 token，不计入吞吐。

从模型仓执行，前两项无需占卡。第三项只在自有服务就绪、常驻调度暂停时运行，使用新目录，避免追加历史采样。

```bash
python3 -B tests/test_phase1.py
python3 -B -m unittest discover -s tests -p 'test*py'
source ops/phase1/env.sh opt
python -B tests/phase1/tools/bench.py --out "$(mktemp -d "$P/records/direct-XXXXXXXX")"
```

双路径由 `ops/phase1/trial.py` 调用同一套负载。HTTP 要求固定 128，OASP 按实际生成数计费与计时，结束后释放逻辑上下文，底层前缀复用保留。两条路径分别比较。计时不含预热、建连握手与构造数据。每次 HTTP 发送含连接开销。OASP 使用预建连接，从 task.submit 至终态。`requests.jsonl` 一行一请求，`load.json` 存参数，`summary.json` 分格汇总。正式判定先检查配对原始摘要和完整样本数。

### 离线复核

在模型仓执行 `python3 -B tests/phase1/tools/audit.py p1-t1-1`。参数是同一轮在 G1 和 C0 导出的记录名称。核对 5 例生成入口 ID、12 条轨迹摘要与真实工具回执、两个客户端输入摘要、有效样本数，按单调时钟重新计算 TTFT、E2E 和吞吐。仅限完整通过的轮次。p1-t1-1 为功能验证，核查八卡归属、优化计数、编码和工具轨迹。后续可追加已完成的 B0、B1 编号，复核在途峰值和各端计时。首轮 cg4a 是四卡诊断，预填充图上限 512，长请求超过图范围。四卡后续配对已取消。当前仅接受八卡，预填充图上限对齐实际分块。

### 1214 在 SM120 上的图尺寸

纯上游 a0646f11 预热时，breakable 预填充图把 6 行补至 8 行，C2 融合压缩要求 raw_out_loc 和 positions 等长。9b0ad089 的对应代码未变。见 [失败与重试证据](../../reports/phase1/g1/evidence/b0-retry.json) 和 [上游 C2 长度检查](https://github.com/sgl-project/sglang/blob/9b0ad089062627f263a7148faf3ed223973baab3/python/sglang/kernels/jit/csrc/deepseek_v4/c2.cuh#L476)。从 p1-b0-3 起，engine.sh 为两个引擎传 `--phase1-graphs`，展开成上游 `--cuda-graph-bs-prefill`。覆盖首次功能轮 36 个预填充批次涉及的长度、无缓存的工具输入及分块范围内的 256 倍数。对固定测试集有效性以逐轮记录为准。遇到未覆盖的长度，保留错误与请求长度，重新冻结两臂配置。不要在任意生产对话上假设此配置能解决所有填充问题。

