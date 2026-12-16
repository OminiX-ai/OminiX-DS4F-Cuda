# 设计与适用边界

版本 0.1.0 / L0，2026-12-13。适用于已固定权重的 Qwen3-0.6B、Candle 0.9.2、RTX3090/SM86、CUDA12.0。本文支持研发复现本轮行为，并落实下一阶段验证项目；研发执行命令，实际项目负责人/设备负责人复核，人员待定。通过标准和证据位于 reports/acceptance.json 与本目录测试矩阵。

## 参考实现与本项目设计映射

| 参考基线 | 本项目采用的原理 | 不能直接照搬的部分 |
|---|---|---|
| OminiX-API `460d271` 的 `src/handlers/oasp.rs` | JSON-RPC ctx/task/group，带 seq 的事件、幂等与重放；协议控制面独立于模型 | 原 API 进程有自身引擎和部署依赖，本轮没有将该网关完整进程接到本服务 |
| oasp-sdk-rs `19a4a88` | 以官方强类型 SDK 验证实际 wire 形状，分别跑 WS 和 UDS | SDK 两条通道的通过不等于全 schema/profile 认证 |
| Mac OminiX-ds4f-cluster `cea112b` | 上下文句柄与模型状态分离、分块调度和模型后端边界 | MLX/Metal/JACCL、Mac DS4F 制品不能作为 CUDA 算子或显存布局 |
| OminiX-Ascend `7769e80` 的 `deepseek-v41-ascend/src/server.rs` | 官方模板渲染、warm/pin/delta continuation；物理 KV 状态应由后端负责 | CANN/Ascend C/HCCL、DP/TP/EP、paged KV 与 DS4F 模型实现需重新适配 CUDA；未复测其 README 性能数字 |
| OminiX-Runtime `0290f00` | 后端中立的职责划分 | 公开核心是契约示例，不能当成完整可运行调度器 |

每条来源的完整 commit、URL 和快照散列见 `sources.json`。本轮重新检查了公开 Ascend Rust 服务代码，替代初期仅看网关适配器的证据缺口。

## 实际调用链

客户端 → Axum WS / 0600 UDS → 真实主体与权限 → Runtime 上下文/任务记录 → 单个原生 CUDA 工作线程 → Candle 张量/cuBLAS → Qwen3 权重与 KV。

- `src/transport.rs`：Bearer 映射主体，UDS 按内核 peer UID 映射主体；强制首消息 hello。每条连接共用一个发送队列。HTTP `/v1/responses` 是本项目的兼容子集。
- `src/runtime.rs`：上下文树保存消息和快照。只有 prompt token 数组确实以父快照 token 开头才复用，否则回到新状态，并如实报 `cached_tokens=0`。
- `src/backend.rs`：本地 safetensors、官方 tokenizer/chat_template；禁用 thinking，当前仅支持 greedy 文本。CUDA 创建失败即报错，无 CPU 静默回退。模型克隆共享不可变权重；ConcatKvCache append 产生分支的新张量。
- Candle 0.9.2 的原始 Qwen3 模型实现运行 CUDA FP32；关闭 F32 GEMM reduced precision。BF16 原版和局部精度调整试验均未达到预设数值门槛，未纳入本轮接受路径；原始源码、试验文件与失败记录保留于 docs/evidence 和 reports/iterations。不是 DS4F 算子。

在任务执行轮次边界扫描所有排队/驻留任务的取消。例外是eager ctx.fork会在worker内连续执行预热分块，完成这批命令后才检查其他任务取消；本轮取消断言只覆盖没有并发eager预热的任务路径，预热交错场景的取消/优先级响应延迟待测和改造。优先级抢占只暂停已有槽位中的低优预填充；若槽位全满，新任务仍需等待，不能声称释放了 GPU 槽位。没有连续批处理，各任务按分块/单 token 在同一个 CUDA worker 轮转。

## Warm 预热与前缀计算复用

`ctx.fork(warm=eager)` 真实计算并保存前缀 KV，保守保留最后一个 token 未预热以避免 BPE 尾部变化。任务输入采用“父上下文 + delta”。共享的是已计算的 KV，网络上的句柄不是算力本身。原型没有跨进程重启 KV 持久化。

本轮配对比较将同一父上下文、同一提示、同一模型和相同分块边界用于 cache-read on/off 两组，以隔离 FP32 GEMM 形状变化。基线关闭已有前缀的读取并重新计算；两组权重都已加载。它不代表所有 HTTP 服务缺少 prefix cache，也不是 OASP 与 vLLM 的比较。

输入 522 tokens、真实可复用 501 tokens：新增 prefill = 522−501=21 tokens；复用率 =501/522×100%=95.98%。数字由实测 usage 得到。内部首token计时从Runtime建任务/入队开始，发生在模板渲染、分词和准入检查之后；并非从传输入口t_received起计的完整TTFT，也不是客户端端到端时延。原始样本另有client_total_ms。计时结果、样本数和聚合以报告当前JSON为准，不能把这条手算当额外性能样本。

## 缓存与精度边界

KV 每 token 的逻辑字节数 = 2(K/V) × 28层 × 8 KV头 × 128维 × 4字节(FP32) = 229,376 B =224 KiB；2048 tokens 为 469,762,048 B =448 MiB。一份 8192 token 的逻辑预算相当于 1792 MiB。这里只计算 KV 内容，不含权重、CUDA 上下文、分支拼接临时张量、allocator 和 attention workspace；COW 共享也使逻辑求和不等于实际物理峰值。进程显存另由 nvidia-smi PID 采样记录。

`cache.write=false` 可以保留逻辑消息句柄但不保留 KV，续轮会重新渲染和计算。超过 native cache 预算时，新完成记录降为 cold 并给出原因；显式 eager fork 超配额返回 -32021。没有物理 tier 迁移，`ctx.hint` 明确返回 applied=false。ctx 元数据/原生缓存需显式 drop；pin 到期只是租约到期，不会自动逐出。`store=false/default` 的隐式 APC 池尚未实现。

重放缓存是有限事件环。attach 的 ACK、历史事件和后续实时订阅在同一锁及队列内衔接；同连接重新 attach 会替换已有订阅。终态后释放订阅。任务记录保留时间至少覆盖幂等 TTL，避免返回已失去事件记录的旧 queued 回执。断电/重启后 epoch 改变，内存句柄失效。

数值对照使用同权重、相同 token IDs、PyTorch/Transformers CUDA eager FP32（双方关闭 TF32），比较最后位置完整 logits。预设门槛为相对 L2≤0.02、最大绝对误差≤1.0 且 greedy top1 相同；4提示×2分块。相对 L2=||Rust−Reference||₂/||Reference||₂。例如 Reference=[3,4]、Rust=[3.03,4.04]，分子=sqrt(0.03²+0.04²)=0.05，分母=5，结果0.01，满足0.02。实际对照原始数组保留在 reports/numeric；失败迭代保留在 reports/iterations。短提示通过不外推为长上下文或模型质量认证。

## 后续替换 DS4F 的入口

优先把 Backend/Snapshot 抽为后端 trait，再实现真实 DS4F 的权重布局、量化 scale、MoE/Engram/mHC/注意力及采样，不可仅改 model_id。分别验证逐算子、逐层、整模型和 OASP 状态生命周期。3090 没有原生 FP8/FP4 Tensor Core，相关制品需要解量化/重打包和重新验证；当前小模型容量和吞吐不能用于采购结论。正式 GPU 型号、卡数、互联、模型 revision、制品格式及目标 SLA 均待定。
