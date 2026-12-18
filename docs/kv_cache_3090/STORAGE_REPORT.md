# 第五轮：KV 存储、重要性淘汰与多轮窗口实测

日期：2026-12-07。结果已追加到 [原 HTML 总览的第五轮](overview.html#round5)。本轮实际完成四个方向的探索性测试；不等于全部长期矩阵或生产验收完成。

## 1. 结论

- 静态缓存单独使用没有加速。独立编译子实验热运行每步中位数：Dynamic 23.26 ms、Static 25.26 ms、Static＋compile 15.27 ms；相对 Dynamic 约 1.52×。编译首步 27.73 秒，尚未做该编译路径的自由生成质量验收。
- 真实 INT8/INT4 持久缓存降至完整 BF16 的 51.8%/26.8%（包含 scale、原型位置元数据），但 TPOT 从 25.72 ms 增至 34.73/42.09 ms。量化是实际存储，不是往返误差模拟；实现尚不高效。
- 重要性淘汰没有普遍优于随机对照：75% 预算 Snap/H2O 原型严格通过 5/6、随机 6/6；50% 时前两者各 2/6、随机 3/6。小样本不支持算法排名，也不能据此否定原论文。
- 多轮保留存在严重退化：中性项目参考编号的三轮对话，完整缓存 3/3，近期/sink 原型均 0/3。缓存容量稳定不等于任务状态可靠。

## 2. 环境、样本和计时

- RTX 3090 24 GiB，Qwen3-4B BF16，36 层、8 KV heads、head_dim=128；Torch 2.8.0+cu128，Transformers 4.56.1，SDPA。未安装依赖或修改共享环境。
- 既有 vLLM EngineCore 约 14854 MiB、匿名化进程约 260 MiB，另有显示进程。开始和结束整卡占用均 15196 MiB；测试前约 9 GiB 可用。共享环境不是隔离性能认证。
- 主性能矩阵 2 个输入长度 × 10 路径 × 5 次 = 100 组。名义 512/1024 实际为 466/978 token，每组固定 32 个 teacher-forced Decode 步骤，方法顺序随机。另补显式 mask 完整基线 10 组。
- 问答主矩阵 114 组，补显式 mask 6 组；实际只有 6 个合成上下文（2 长度 × 事实首/中/尾），每条方法运行不是一个独立样本。输出上限 24 token。无独立验收集。
- 128-token 分块输入代理 18 组（6 上下文 × 3 路径）；另做真实三轮对话 9 组（3 参考编号 × 3 路径）。工具返回使用固定日志，不访问外部工具。
- 每条测量只保留当前方法缓存，记录实际持久缓存字节、PyTorch allocated/reserved 峰值、Prefill 和固定步数 Decode。统计转换与选择开销；模型加载、CPU tokenization 和首次编译另计。
- 编译子实验无查询钩子，输入 512、4 步预热、128 步计时；只有一条序列，顺序为 Dynamic/Static/compile，不与主性能表直接相除。

## 3. 实现与机制

### 方向 1：静态缓存与定位

DynamicCache 每次追加 K/V，StaticCache 预分配并按 cache_position 写入。主实验另测双倍静态容量，验证“分配更多不一定更快”。独立脚本用 torch.compile(default, fullgraph=False)，未声称全图无 graph break 或使用 CUDA Graph。最后一步与 Dynamic 的 KL：Static 2.98e-06，compile 2.06e-06；仅为固定 continuation 的数值诊断。

Profiler 与正式计时分开：独立 Dynamic 的 8-step Decode 中 aten::mm 的 self CUDA 占约 72.18%，Static 约 61.08%。聚合算子与其子 kernel 不能重复相加。这说明当前短上下文并非只要减少 KV 就一定加速；尚未做 Nsight 带宽/占用率或逐 kernel 优化。

### 方向 2：真实低比特存储

按 token/head 最后维度，以 max(abs(x))/qmax 保存 FP32 scale；INT8 用 int8，INT4 的 [-7,7] 编码偏移后两数打包进 uint8。每层计算时还原 BF16，返回临时完整 K/V 给 SDPA，再保留压缩状态。scale 计入字节；权重、临时 BF16、位置和分配器开销不会消失。当前每步重打包整个历史，属于容量原型，不是融合低位 attention 或最优缓存更新。

完整 BF16、Static、INT8、INT4 都在 6 个合成检索题上严格通过 6/6。这不是质量无损证明：任务单一、样本极少，也没有长输出/财务推理验证。

### 方向 3：重要性选择

Query hook 捕获各层最后 16 个归一化 Q，使用同一 cos/sin 旋转，再计算这些 Q 对历史 K 的注意力。按层聚合 heads，Snap 思路首次保留重要＋近期位置，此后增长；H2O 思路累计重要性并持续裁剪。近期保留至多 32 个，其余由 top-k 选择。KV 真正缩短，不是仅修改 mask。

本实现未包含 SnapKV 的完整池化/每-head 选择，也不是原 H2O 完整复现；预算是持久保留量，单次 attention 可看到裁剪前的临时 KV。查询统计、top-k、gather 和 mask 开销全部算入。QA 先处理并压缩前缀，再输入最后 48 个 prompt token（含问题），避免压缩前已回答。首次选择时最终问题尚未到达，属于查询未知的预压缩，与原始 query-aware SnapKV 的设定不同，不能据此评价原算法质量。

### 方向 4：窗口与多轮

近期方法仅保留最新 256 token；sink 方法保留开头 4 个加近期 252 个。原始绝对位置不重编号，因此是 sink 思路原型，不是 StreamingLLM 完整位置处理。开头 4 token 不等于保留完整 system 指令。

分块代理每 128 token 输入后裁剪。真实三轮：输入项目参考编号并生成回复 → 输入约千 token 日志并生成回复 → 追问原编号；各方法使用自己的生成历史，输出长度不同，不能直接据轮次时间宣传等长加速。

首次多轮实现重新渲染完整模板，thinking 标记改变，被已有 token 前缀断言拒绝；修正为第一轮用模板、后续按 Qwen 角色标记追加精确 token。另一次“访问代码”措辞出现拒答，正式多轮复测改用中性“项目参考编号”，仍观察到窗口丢失任务状态、近期方法重复输出、sink 编造编号。保留两次尝试，不能将拒答全部等同遗忘。

## 4. 约 1K 输入的数值对照

| 方法 | TPOT 中位数 ms | 持久 KV MiB | 峰值 allocated MiB |
|---|---:|---:|---:|
| dynamic | 25.72 | 137.53 | 7980 |
| explicit | 27.07 | 137.53 | 7971 |
| static | 28.15 | 142.17 | 7983 |
| static2x | 28.32 | 284.34 | 8115 |
| int8 | 34.73 | 71.18 | 7886 |
| int4 | 42.09 | 36.80 | 7851 |
| recent | 29.99 | 68.90 | 7884 |
| random | 31.73 | 68.90 | 7884 |
| snap | 29.32 | 68.90 | 7884 |
| h2o | 37.64 | 68.97 | 7884 |
| sink | 29.83 | 68.90 | 7884 |

显式 mask 基线为单独补测，时段不同；不能将时差全部归给 mask。原型主实验均包含相同 Q 捕获 hook。第一 token 的分布在压缩前计算，因此性能组的 first_kl 不评价压缩质量。

## 5. 质量分层与控制

- 严格通过：整个输出仅为正确四位代码且遇到 EOS。代码检索正确：输出中的独立四位数字恰好只有目标代码；这是辅助指标，不等同严格任务成功。
- 例如 75% 近期窗口严格 0/6，但代码检索正确 3/6；sink 严格 0/6、检索正确 4/6。因此需区分事实遗忘、格式指令丢失、截断和生成退化。
- 与默认隐式 mask 比较，最大 log-prob 差可达 1.07，但该题答案分布极尖锐，KL 约 1e-13，top-1 相同；不能仅按最大差判错。
- 256/512/1024 名义长度控制中，自定义完整缓存与同显式 mask 的 DynamicCache 首 token 分布逐位一致（最大差 0）。该控制只覆盖首 token，不代替全部模型/边界验证。
- 详细逐预算质量、失败答案、全部性能分布及 profiler 见 [JSON 摘要](STORAGE_summary.json) 和 HTML。

## 6. 失败、范围及后续

- 约 2K 输入预检 OOM，退出进程后保留已完成 0.5K/1K 结果并继续质量阶段。没有停止原服务、提高共享显存配额或掩盖失败。失败原始记录为 formal_oom.json。
- 未完成 4K 输入、512 步长输出、并发/SLA、量化融合 CUDA kernel、原论文完整算法、正式三类 Agent、CPU/SSD 卸载及 DeepSeek/Blackwell 验收。
- 后续最有价值的是：在更长上下文或空闲显存充分时重测；将量化改成分块追加和融合读取；保留系统/任务关键状态再评估窗口；以更丰富且独立的业务数据验收编译和量化质量。

## 7. 数据、复现与清理

- 原始数据和实际执行脚本快照：`results/kv_cache_3090_20261207_round5/`（Git 忽略）。主要文件 formal.json、formal_oom.json、controls.json、compile.json、multiturn.json；manifest.json 记录 30 个归档文件 SHA256。
- 正式入口：[storage_probe.py](../../scripts/kv_cache_3090/storage_probe.py)、[control_storage.py](../../scripts/kv_cache_3090/control_storage.py)、[compile_probe.py](../../scripts/kv_cache_3090/compile_probe.py)、[multiturn_probe.py](../../scripts/kv_cache_3090/multiturn_probe.py)。主实验恢复前后脚本哈希不同，实际历史版本都在快照中。
- 重算报告：`PYTHONDONTWRITEBYTECODE=1 python3 scripts/kv_cache_3090/analyze_storage.py --results results/kv_cache_3090_20261207_round5 --docs docs/kv_cache_3090`。
- 所有自有模型/编译进程已退出；原始文件逐个 SHA256 校验后，远端 `kv_cache_round5_20261207` 目录及其中 Inductor/Triton 编译缓存已删除。没有安装临时依赖。
- 仓库外归档：`/Users/chenxiang/GAAC/experiment-backups/kv-cache-round5-20261207/artifacts.tar.gz`。归档含 30 个证据文件和 manifest，不保存可重建的编译二进制缓存。原有 vLLM、匿名化、显示进程保留，共享缓存未清空。

参考方法：[Transformers 缓存](https://huggingface.co/docs/transformers/v4.56.2/en/kv_cache)、[SnapKV](https://github.com/FasterDecoding/SnapKV)、[H2O](https://github.com/FMInference/H2O)、[StreamingLLM](https://github.com/mit-han-lab/streaming-llm)。实际执行版本以本报告环境为准。
