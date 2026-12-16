# 开放智能体会话协议（OASP）——正式技术规范

- **文档编号：** `OASP-SPEC-1.0-DRAFT`
- **协议版本标识：** `oasp/1.0-draft`
- **规范状态：** 标准草案 *（在至少两个独立推理引擎通过里程碑 1 一致性测试前，传输协议契约保持草案状态）*
- **发布日期：** 2026-12-12
- **编写组：** OminiX AI 基础设施工作组
- **机器可读产物：**
  - JSON Schema（Draft 2020-12）：[`oasp-1.0-draft.schema.json`](./oasp-1.0-draft.schema.json)
  - 里程碑 1 一致性测试用例集：[`conformance-phase1.json`](./conformance-phase1.json)

---

## 摘要

**开放智能体会话协议（Open Agentic Session Protocol，OASP）**是一种基于 JSON-RPC 2.0 的会话、显存与调度控制协议，用于连接**智能体运行时**（编排器、编程智能体、多智能体集群、实时语音流水线）与**本地或局域网/RDMA 推理引擎及网关**。现有开放协议已分别覆盖智能体与界面（**OUP / AG-UI**）、智能体与工具（**MCP**）以及智能体与智能体（**A2A**）三个边界，而智能体与推理引擎之间仍局限于面向云端的无状态补全接口（`/v1/chat/completions`）或黑盒线性响应链（`/v1/responses`）。

OASP 面向同机进程间通信（IPC）及本地局域网/RDMA 推理集群，定义了四类核心协议原语：层次化键值（KV）缓存上下文句柄、优先级与截止时间抢占调度任务、显式成员边界关联任务组、以及服务端主动推送的闭环引擎遥测，并统一受主体级访问控制与配额上限约束。

---

## 1. 规范性用语与版本策略（规范性）

本规范依据 **GB/T 1.1—2020《标准化工作导则 第 1 部分：标准化文件的结构和起草规则》附录 F** 表述条款要求，其与 BCP 14（[RFC 2119](https://www.rfc-editor.org/rfc/rfc2119)、[RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)）关键词的严格对应关系如下：

- **应**（对应 `MUST`、`SHALL`、`REQUIRED`）：表示严格符合本规范的强制性要求；字段约束标注为**必填**。
- **不应** / **不得**（对应 `MUST NOT`、`SHALL NOT`）：表示严格禁止的行为（其中“不得”用于绝对禁止条款）。
- **宜**（对应 `SHOULD`、`RECOMMENDED`）：表示在多种实现方案中首先推荐的做法；默认参数标注为**推荐默认值**。
- **不宜**（对应 `SHOULD NOT`、`NOT RECOMMENDED`）：表示通常不推荐采用的做法。
- **可** / **不必**（对应 `MAY`、`OPTIONAL` / `NEED NOT`）：表示允许或非必需的可选行为；字段约束标注为**可选**。

标注为**（规范性）**的章节定义一致性要求；标注为**（资料性）**的章节与附录提供背景说明、示例或实测报告，不构成一致性约束。本规范中文版与英文原版条款效力等价；如遇边界歧义，以英文原版 BCP 14 文本为准。

### 1.1 协议版本策略

1. 客户端与服务端在每次 `oasp/hello` 握手中均**应**声明 `protocol` 版本标识（本草案为 `"oasp/1.0-draft"`）。
2. 同一主版本内的增量扩展**应**受控于 `oasp/hello`（§5）协商的协议能力集标识符。
3. 在至少两个独立推理引擎通过里程碑 1 一致性测试用例集（`conformance-phase1.json`）中的全部 `oasp.core.v1` 用例之前，实现**不得**宣称 `"oasp/1.0"` 协议版本。任何宣称 L1 能力集（`oasp.sched.v1` 或 `oasp.group.v1`）的实现，亦**应**通过对应能力集下的全部测试用例。
4. 实验性扩展的能力集标识符**应**以 `-exp` 为后缀（如 `oasp.ctx.compose.v1-exp`），且**不应**作为核心一致性前提。

### 1.2 渐进式协议能力集（Profile）

客户端在 `oasp/hello` 中声明请求的能力集，服务端**应**在 `accepted_profiles` 中返回其接受的子集。

| 能力集标识符 | 层级 | 规范性范围 |
|---|---|---|
| `oasp.core.v1` | **L0（核心）** | 会话握手（`oasp/hello`）、上下文树句柄（`ctx.fork`、`ctx.inspect`、`ctx.drop`）、幂等任务提交与取消（`task.submit`、`task.cancel`）、有界事件重放（`task.attach`、`-32013`）、流式 `task/event` 以及调用主体 ACL 鉴权（`-32003`）（§3—§8.1、§8.4、§13）。 |
| `oasp.sched.v1` | **L1（调度）** | 工作负载类别、数值优先级（`0..=255`）、拆分的首词元与完成截止时间、`task.reprioritize`、KV 驻留锁定与提示（`ctx.pin`、`ctx.unpin`、`ctx.hint`）、抢占模式、防饥饿保底机制（`wrr_floor`）及 `engine/state` 遥测（§7.2、§8.2—§8.3、§10.1、§11）。 |
| `oasp.group.v1` | **L1（任务组）** | 显式边界任务组（`group.create`、`group.seal`、`group.status`、`group.cancel`）、`all`/`quorum`/`race` 策略、封闭后晚交拒绝（`-32014`）、法定数不可达失败、慢尾任务提权（`straggler_boost`）及并发同前缀合并（§9）。 |
| `oasp.cluster.v1` | **L2（集群）** | 多副本 `kv/residency` 驻留变更推送、KV 亲和路由调度、解码中途挂起与恢复（`task.pause` / `task.resume`）及主机内存状态检查点（§8.5、§10.2、§11.3）。 |
| `oasp.multimodal.v1` | **L2（多模态）** | 统一 `modality` 字段（`llm`、`vlm`、`asr`、`tts`、`embed`）、WebSocket 二进制帧、本地零拷贝媒体引用（`shm://`、`file://`、`blob://`）及跨模态 GPU 仲裁（§3.3—§3.4）。 |
| `oasp.ctx.compose.v1-exp` | **实验性** | 非前缀模块化 KV 块拼接（`ctx.compose`），并须公开选择性注意力重算策略（§7.3）。 |

---

## 2. 术语、定义与架构模型

### 2.1 术语、定义和缩略语（规范性）

- **客户端（Client）：** 发起 OASP 连接并发送 JSON-RPC 请求的智能体运行时、编排器、命令行工具或 SDK。
- **服务端（Server）：** 终止客户端连接的 OASP 监听端，可为推理引擎本身，亦可为前置网关。
- **推理引擎（Inference Engine）：** 在本地或集群加速器上执行模型预填充、解码、KV 缓存分层与硬件级调度的服务进程。
- **网关（Gateway）：** 可选的集群协调代理，负责主体鉴权、访问控制、多副本路由及 OpenAI HTTP 兼容适配。
- **调用主体（Principal，`principal_id`）：** 由操作系统对端凭据或传输层认证解析出的调用方身份标识，用于句柄归属判定、ACL 校验及权限上限控制。
- **句柄（Handle）：** 服务端签发的不透明标识符（`ctx_id`、`task_id` 或 `group_id`），仅在单个 `engine_epoch_id` 内有效。
- **准入窗口（Admission Window）：** 调度器执行单次待命任务准入决策的调度周期。
- **缩略语：**
  - **ACL：** 访问控制列表（Access Control List）。
  - **BPE：** 字节对编码（Byte-Pair Encoding，子词词元化算法）。
  - **EDF：** 最早截止时间优先调度（Earliest-Deadline-First）。
  - **IPC：** 进程间通信（Inter-Process Communication）。
  - **KV：** 键值缓存（Key-Value，Transformer 注意力缓存）。
  - **mTLS：** 双向传输层安全协议（Mutual Transport Layer Security）。
  - **NDJSON：** 换行分隔 JSON（Newline-Delimited JSON）。
  - **RDMA：** 远程直接内存访问（Remote Direct Memory Access）。
  - **RoPE：** 旋转位置编码（Rotary Position Embedding）。
  - **SJF：** 最短作业优先（Shortest-Job-First）。
  - **TP：** 张量并行（Tensor Parallelism）。
  - **TTFT：** 首词元时延（Time to First Token，自服务端收到 `task.submit` 至输出首个词元或完成预填充的时间）。
  - **UDS：** Unix 域套接字（Unix Domain Socket）。
  - **WRR：** 加权轮询（Weighted Round-Robin）。

### 2.2 四边界智能体生态（资料性）

| 交互边界 | 开放标准 | 核心职责 |
|---|---|---|
| 智能体 ↔ 用户界面 | **OUP / AG-UI** | 流式交互界面、人工审批确认、会话记录回放 |
| 智能体 ↔ 工具 | **MCP** | 工具发现、沙箱执行、外部资源访问 |
| 智能体 ↔ 智能体 | **A2A** | 跨智能体任务委派、产物交换、对等移交 |
| **智能体 ↔ 推理引擎** | **OASP** *（本规范）* | **KV 上下文树、优先级与截止时间抢占调度、关联任务组、多模态仲裁、闭环引擎遥测** |

### 2.3 分离式控制平面（资料性）

OASP 将集群协调与硬件级执行职责分离：

- **推理引擎**负责微秒至毫秒级硬件执行与调度：优先级与 EDF 队列排序、防饥饿保底、分块预填充抢占、L1/L1.5/L2 三级 KV 缓存分层、并发同前缀合并，以及张量并行集合通信。
- **网关**负责调用主体鉴权、句柄 ACL、权限上限控制、跨副本 KV 亲和路由（基于 `kv/residency` 与 `engine/state`）、多副本任务组协调、跨模态仲裁，以及 OpenAI HTTP 兼容适配层（§12）。

客户端**可**经由受保护的同机 UDS 直连推理引擎，亦**可**经由 UDS 或 WebSocket 连接集群网关。

---

## 3. 传输绑定与报文分帧（规范性）

### 3.1 JSON-RPC 2.0 报文封装

所有 OASP 控制消息均**应**遵循 **JSON-RPC 2.0** 规范（`"jsonrpc": "2.0"`）：

- **请求报文**均**应**包含 `"jsonrpc": "2.0"`、`"id"`（字符串或整数）、`"method"` 与 `"params"`（对象）。服务端**应**返回匹配 `"id"` 的 `"result"` 或 `"error"` 响应。
- **通知报文**均**应**包含 `"jsonrpc": "2.0"`、`"method"` 与 `"params"`，且**不得**包含 `"id"`。服务端**不应**对通知报文发送响应。
- 客户端与服务端均**应**支持**全双工多路复用流水线**：单条连接上**可**并发在途发送多条请求，服务端推送通知（`task/event`、`group/event`、`engine/state`、`kv/residency`）**可**与 RPC 响应自由交错传输。

### 3.2 同机 Unix 域套接字（`oasp+uds`）

- **默认路径：** 实现**宜**默认使用部署配置的路径，例如 `unix:///run/oasp/oasp.sock`（系统服务）或 `unix://$XDG_RUNTIME_DIR/oasp.sock`（用户会话）。
- **报文分帧：** 采用紧凑单行 **NDJSON** 封装。每条 JSON-RPC 2.0 对象均**应**不含未转义换行符，并以单个 LF（`0x0A`）字节结尾。
- **最大帧长：** 实现**宜**支持不小于 `16 MiB` 的单帧长度；如施加更严格的上限，**应**在 `oasp/hello` 中明确通告。
- **文件系统权限：** 服务端**应**将套接字文件权限设为 `0600`（仅属主可读写）或 `0660`（受信任服务组可读写），**不得**创建 `0666` 全局可读写套接字。

### 3.3 局域网与集群 WebSocket（`oasp+ws`）

- **端点路径：** `ws://<host>:<port>/v1/oasp/ws`（受信任内网）或 `wss://<host>:<port>/v1/oasp/ws`（TLS 加密）。
- **子协议协商：** 客户端**宜**在握手头中提供 `Sec-WebSocket-Protocol: oasp.v1`，服务端收到时**宜**原样回显。
- **TCP 选项：** 客户端与服务端均**宜**启用 `TCP_NODELAY`。
- **报文分帧：** 每条 JSON-RPC 2.0 消息**应**独占一个完整的 WebSocket **Text** 帧。支持 `oasp.multimodal.v1` 的实现**可**使用 WebSocket **Binary** 帧传输原始音频或图像载荷，帧首附 16 字节二进制 `blob_id` 标头，并在 JSON-RPC `params` 中引用。

### 3.4 同机零拷贝媒体引用（`oasp.multimodal.v1`）

同机多模态任务**可**使用本地媒体引用替代内联 Base64 编码数据：

- `shm://<name>?len=<bytes>`：归属于当前调用主体的 POSIX 共享内存对象。
- `file://<abs_path>`：位于服务端白名单目录内的常规文件。服务端**应**先规范化路径，对越界路径遍历**应**返回 `-32003`（`permission_denied`）拒绝访问。
- `blob://<blob_id>`：同一连接上先前传输的 WebSocket 二进制帧。

---

## 4. 安全认证、调用主体、所有权与权限上限（规范性）

由于 `ctx_id`、`task_id` 与 `group_id` 句柄在服务端或集群范围内寻址，且同机直连绕过 HTTP 网关，所有 OASP 监听端均**应**解析调用方的 **`principal_id`** 并执行句柄 ACL 与调度权限上限校验。

### 4.1 调用主体解析

1. **同机 UDS：** 服务端**应**通过操作系统内核原语（Linux 为 `SO_PEERCRED`；macOS/BSD 为 `LOCAL_PEERCRED` 或 `getpeereid`）获取对端凭据，并构造 `principal_id = "unix:uid:<uid>"`。
2. **网关 WebSocket 或 HTTP：** 服务端**应**从已认证凭据提取 `principal_id`（例如 Bearer 令牌主体 `"token:<id>"` 或 mTLS 证书主题备用名 `"mtls:<subject>"`）。在显式配置的单租户本地回环模式下，服务端**可**赋予 `"local-default"`。
3. **推理引擎直接暴露限制：** 未启用网关鉴权的推理引擎监听端**应**仅绑定本地回环地址（`127.0.0.1` / `::1`）或 `0600`/`0660` 权限 UDS。任何绑定至非回环网卡的监听端均**应**强制接入网关鉴权或双向认证的 mTLS 代理。

### 4.2 句柄所有权与访问控制列表（ACL）

1. 每个 `ctx_id`、`task_id` 与 `group_id` 均**应**记录创建者的 `owner_principal_id`。
2. 调用方在创建句柄时**可**附加显式 ACL：
   ```json
   {
     "acl": {
       "share_with": ["token:worker-pool-a", "unix:uid:502"]
     }
   }
   ```
3. 收到任何针对已有句柄的 `ctx.inspect`、`ctx.pin`、`ctx.unpin`、`ctx.hint`、`ctx.drop`、`ctx.fork(parent_ctx_id=...)`、`task.attach`、`task.cancel`、`task.reprioritize`、`task.pause`、`task.resume`、`group.seal`、`group.status`、`group.cancel` 或 `task.submit(ctx_id=..., group_id=...)` 调用时，服务端均**应**核验调用方满足以下任一条件：
   - 为该句柄的 `owner_principal_id`；或
   - 列于该句柄的 `acl.share_with` 中；或
   - 为服务端配置的 `oasp.admin` 管理员主体。
4. 对未授权访问，服务端**应**返回 JSON-RPC 错误 **`-32003`（`permission_denied`）**。

### 4.3 调度与 KV 权限上限

服务端为每个调用主体配置以下配额上限：

- `max_class`：允许申请的最高工作负载类别（`background < batch < agent < control < interactive`）。
- `max_priority`：允许申请的最大数值优先级（`0..=255`）。
- `max_pinned_tokens`：该主体下所有生效 `ctx.pin` 租约累计锁定的 KV Token 总量上限。
- `max_concurrent_tasks`：该主体同时在途执行的并发任务数上限。
- `ceiling_policy`：超限处置策略，取值为 `"clamp"` *（推荐默认值，上限钳制）* 或 `"reject"`（直接拒绝）。

当 `task.submit` 或 `task.reprioritize` 请求超出 `max_class` 或 `max_priority` 时：

- 在 `"reject"` 策略下，服务端**应**返回 **`-32003`（`permission_denied`）**。
- 在 `"clamp"` 策略下，服务端**应**将实际授予的类别与优先级钳制至上限，在 `effective_schedule` 中将 `"clamped"` 置为 `true`，并在 RPC 响应中返回 `{ "class", "priority", "preemptible", "clamped" }`。

当 `ctx.pin` 会导致累计锁定总量超过 `max_pinned_tokens` 时，服务端**应**返回 **`-32003`（`permission_denied`）**。

---

## 5. 会话握手：`oasp/hello`（规范性）

客户端在每条新建连接上调用任何有状态方法之前，均**应**先发送 `oasp/hello` 作为首条请求。

### 5.1 请求（`oasp/hello`）

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "oasp/hello",
  "params": {
    "protocol": "oasp/1.0-draft",
    "client": {
      "name": "octos",
      "version": "2.2.0"
    },
    "profiles": [
      "oasp.core.v1",
      "oasp.sched.v1",
      "oasp.group.v1"
    ],
    "binary_transports": ["ws_binary", "file_ref"],
    "telemetry": {
      "engine_state_interval_ms": 500,
      "kv_residency_push": true
    }
  }
}
```

### 5.2 响应（`oasp/hello`）

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "protocol": "oasp/1.0-draft",
    "engine_epoch_id": "ep_1796256800_9c2b7b",
    "principal_id": "unix:uid:501",
    "server": {
      "name": "ominix-api",
      "version": "1.2.0"
    },
    "accepted_profiles": [
      "oasp.core.v1",
      "oasp.sched.v1",
      "oasp.group.v1"
    ],
    "limits": {
      "replay_capacity_events": 2048,
      "replay_ttl_ms": 300000,
      "idempotency_ttl_ms": 900000,
      "max_class": "interactive",
      "max_priority": 255
    },
    "models": [
      {
        "id": "deepseek-v41",
        "modality": "llm",
        "context_window": 131072,
        "kv_tiers": ["l1", "l1.5", "l2"],
        "preemption_modes": ["pause_in_slot"],
        "supports_constraints": []
      }
    ],
    "engine_state": {
      "ts_ms": 1796256800123,
      "replicas": [
        {
          "id": "ds4f-0",
          "models": ["deepseek-v41"],
          "active_slots": 0,
          "max_slots": 8,
          "prefill_queue_tokens": 0,
          "starvation_policy": "wrr_floor",
          "preemption_mode": "pause_in_slot",
          "overload": false
        }
      ]
    }
  }
}
```

### 5.3 引擎纪元（Epoch）语义

每当服务进程重启或清空内存句柄表时，服务端均**应**生成全新的 `engine_epoch_id`。客户端重连后若检测到 `engine_epoch_id` 变更，**应**立即作废旧纪元缓存的全部 `ctx_id`、`task_id` 与 `group_id` 句柄，并通过 `ctx.fork` 重建上下文。

---

## 6. 持久性、幂等性与有界事件重放（规范性）

### 6.1 传输断线与进程重启的持久性契约

OASP 明确区分**传输连接中断**与**推理引擎进程重启**：

| 状态或对象 | 连接中断后保留？ | 进程重启后保留？ | 规范恢复行为 |
|---|---|---|---|
| 在途或近期 `task_id` 与有界事件环形缓冲区 | **是**（保留 `replay_ttl_ms`，默认 `300,000 ms`；上限 `replay_capacity_events`，默认 `2,048` 条） | **否**（签发新 `engine_epoch_id`） | 重连后调用 `task.attach(task_id, after_seq)`；遇 `-32013` 或纪元变更按重置处理。 |
| `idempotency_key` 幂等去重表 | **是**（保留 `idempotency_ttl_ms`，默认 `900,000 ms`） | **否** | 以相同 `(principal_id, method, idempotency_key)` 重试 `ctx.fork`、`task.submit` 或 `group.create` 时，返回原句柄并附 `"deduplicated": true`。 |
| 内存态 `ctx_id`（L1 / L1.5）与 `group_id` | **是** | **否** | 通过 `ctx.fork` 重建；前缀命中时自动从 L2 NVMe 恢复 KV 数据。 |
| 内容寻址 L2 NVMe KV 分片 | **是** | **是**（启动时重建索引） | 重启后前缀匹配自动命中（`kv_tier: "l2"` 或引擎细分值 `"l2_striped_ssd"`）。 |

### 6.2 提交幂等性

1. `ctx.fork`、`task.submit` 与 `group.create` 均支持**可选**字符串字段 `idempotency_key`（**宜**采用 UUIDv4 或客户端唯一单调令牌，长度不超过 128 字节）。
2. 服务端**应**以 `(principal_id, method, idempotency_key)` 为去重作用域；不同调用主体的键**不得**发生碰撞。
3. 在 `idempotency_ttl_ms` 窗口内收到相同 `(principal_id, method, idempotency_key)` 请求时，服务端**不应**重复创建上下文、任务或任务组，而**应**返回原句柄标识符并标注 `"deduplicated": true`。
4. 对于 `task.submit`，去重命中时服务端**应**同时将当前连接自动订阅至该 `task_id` 的实时 `task/event` 通知；客户端亦**可**显式调用 `task.attach(task_id, after_seq)` 重放遗漏事件。

### 6.3 原子重放至实时切换（`task.attach`）

每个 `task_id` 发出的每条 `task/event` 均**应**携带严格单调递增、从 `1` 开始的整数序号 `seq`（`1, 2, 3, ...`）。任务终结后，服务端**应**至少保留最近 `replay_capacity_events` 条事件并维持 `replay_ttl_ms`。

服务端收到 `task.attach({ "task_id": T, "after_seq": S })` 时：

1. 服务端**应**校验句柄存在性（`-32011`）及调用主体 ACL 权限（`-32003`）。
2. 在持有任务互斥锁的临界区内，记 `earliest` 为当前保留的最小 `seq`（缓冲区为空时为 `latest + 1`），`latest` 为已发出的最大 `seq`。
3. **游标过期判定：** 若 `latest > 0` 且 `((S > 0 && S + 1 < earliest) || (S == 0 && earliest > 1))`，服务端**应**返回 **`-32013`（`replay_cursor_expired`）** 并携带 `"data": { "earliest_seq": earliest, "latest_seq": latest }`。
4. **锁内原子登记：** 否则，在**释放任务锁之前**，服务端**应**将该连接登记为订阅者，设定实时投递水位 `min_live_seq = latest`，并快照全部满足 `S < seq <= latest` 的保留事件。
5. 服务端**应**先发送 `task.attach` 的 JSON-RPC 响应（`{ "task_id", "state", "replayed", "earliest_seq", "latest_seq" }`），再按 `seq` 严格递增顺序重放快照事件，随后连续转发 `seq > latest` 的实时事件。

只要客户端在同一 `engine_epoch_id` 内且 `after_seq` 尚未滑出有界重放窗口（`replay_capacity_events` 与 `replay_ttl_ms`）时完成重连，该交接流程可保证**零事件丢失、零事件重复**。

---

## 7. 上下文管理：`ctx.*`（规范性）

`Context`（`ctx_id`）是按父子层次树组织的不可变 KV 缓存前缀句柄，对应一段经词元化（Tokenize）的系统指令、消息序列与工具模式集合。

### 7.1 `ctx.fork`（别名 `ctx.create`）

创建上下文句柄，**可**基于已有 `parent_ctx_id` 派生子分支。

- **参数（Params）：**
  - `parent_ctx_id` *（string，可选）*：父上下文句柄，继承其历史条目、模型与工具定义。
  - `items` *（消息或条目对象数组，可选）*：追加至父上下文的新条目（省略 `parent_ctx_id` 时**必填**）。条目对象遵循 OpenAI Responses/Chat 约定（`{ "role", "content" }` 或 `{ "type", ... }`）。
  - `model` *（string，可选）*：目标模型标识（省略时继承自父上下文）。
  - `instructions` *（string，可选）*：创建根上下文时前置的系统指令。
  - `tools` *（array，可选）*：绑定至提示词模板的工具定义列表。
  - `reasoning_effort` *（string，可选）*：`"none" | "low" | "medium" | "high" | "max"`。
  - `warm` *（string，可选，默认 `"none"`）*：`"eager"`（立即执行 KV 预填充但不解码）、`"lazy"`（仅注册句柄，待首个任务执行时预填充）或 `"none"`。
  - `pin` *（object，可选）*：`{ "tier": "l1" | "l1.5" | "l2", "ttl_ms": integer }`。
  - `semantic_boundaries` *（array，可选）*：客户端提供的语义边界提示（`[{ "boundary_id", "prefix_token_estimate" }]`）。
  - `idempotency_key` *（string，可选）*：幂等去重键（§6.2）。
  - `acl` *（object，可选）*：`{ "share_with": [principal_id, ...] }`。
  - `metadata` *（object，可选）*：调用方不透明元数据。
- **规范性预热裁剪规则：** 当 `warm` 为 `"eager"` 时，若前缀末尾 Token 的字节序列在模型 BPE 词表中可能与后续子分支起始文本发生跨界合并，服务端在写入前缀缓存前**应**排除该末尾 Token，以避免后续派生子分支出现词元化错位。
- **返回结果（Result）：**
  ```json
  {
    "ctx_id": "ctx_91",
    "parent_ctx_id": "ctx_40",
    "owner_principal_id": "unix:uid:501",
    "deduplicated": false,
    "token_count": 14208,
    "cached_tokens": 14190,
    "tier": "l1",
    "replica_id": "ds4f-0",
    "semantic_checkpoint": {
      "restored_boundary_id": "b_tools",
      "restored_prefix_tokens": 14190,
      "re_prefill_tokens": 18
    }
  }
  ```

### 7.2 上下文控制方法（`ctx.inspect`、`ctx.pin`、`ctx.unpin`、`ctx.hint`、`ctx.drop`）

| 方法 | 必填参数 | 可选参数 | 返回结果与规范行为 |
|---|---|---|---|
| `ctx.inspect` | `ctx_id` | — | 服务端**应**返回 `{ ctx_id, parent_ctx_id, owner_principal_id, model, token_count, tier, replica_id, pinned_until_ms, children_count, created_at_ms }`。 |
| `ctx.pin` | `ctx_id`、`ttl_ms` | `tier`（`"l1" \| "l1.5" \| "l2"`） | 锁定底层 KV 分片，使其在 `now + ttl_ms` 前免于 LRU 淘汰。服务端**应**校验调用方 `max_pinned_tokens` 配额（`-32003`）并返回 `{ ok, ctx_id, tier, pinned_until_ms }`。 |
| `ctx.unpin` | `ctx_id` | — | 解除当前驻留锁定租约并返回 `{ ok, ctx_id }`。 |
| `ctx.hint` | `ctx_id`、`state` | `eta_ms`、`target_tier` | 协作式驻留提示：`"tool_wait"`（提示外部工具执行期间将 KV 从 L1 降级至 L1.5）、`"prefetch"`（在下一轮开始前 `eta_ms` 异步预取回 L1）、`"active"` 或 `"cold"`。客户端**可**以通知方式发送 `ctx.hint`。启用 `kv_residency_push` 且层级发生变更时，服务端**应**推送 `kv/residency`。 |
| `ctx.drop` | `ctx_id` | `cascade`（`bool`，默认 `false`） | 释放上下文句柄并递减底层 KV 引用计数。当 `cascade` 为 `true` 时，服务端**应**递归级联释放调用方拥有或获权访问的全部后代上下文，并返回 `{ deleted, dropped_ids, freed_tokens_est }`。 |

### 7.3 实验性 `ctx.compose`（`oasp.ctx.compose.v1-exp`）

`ctx.compose({ "blocks": [ctx_a, ctx_b, ...], "model": "...", "recompute_ratio": 0.15 })` 预留为非前缀模块化 KV 块拼接的**实验性**扩展。由于仅执行旋转位置编码（RoPE）位置重算会导致后续块缺失对前序块的交叉注意力、进而劣化输出质量，实验性实现**应**明确说明是否执行选择性跨块注意力重算（如 CacheBlend，arXiv:2405.16444），且**不得**宣称其与全量注意力计算完全等价。

---

## 8. 任务执行与生命周期：`task.*`（规范性）

`Task`（`task_id`）是推理执行的可调度基本单元，携带显式工作负载类别、数值优先级、拆分截止时间、缓存策略以及单调递增的生命周期事件流。

### 8.1 `task.submit`

**请求：**
```json
{
  "jsonrpc": "2.0",
  "id": 42,
  "method": "task.submit",
  "params": {
    "idempotency_key": "req-9b2f7c10-6a8d-4f19-8a31-2f109840c001",
    "modality": "llm",
    "model": "deepseek-v41",
    "ctx_id": "ctx_91",
    "delta": [
      {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "{\"q4_arr\":\"$48.2M\"}"
      }
    ],
    "group_id": "grp_7",
    "schedule": {
      "class": "agent",
      "priority": 160,
      "ttft_deadline_ms": 1500,
      "completion_deadline_ms": 12000,
      "deadline_policy": "drop_if_missed",
      "preemptible": true,
      "preemption_mode": "pause_in_slot"
    },
    "cache": {
      "read": true,
      "write": true,
      "pin_ttl_ms": 60000,
      "on_complete": "keep"
    },
    "generation": {
      "max_output_tokens": 1024,
      "temperature": 0.0,
      "reasoning_effort": "none",
      "tools": [],
      "output_constraint": null
    }
  }
}
```

**准入响应：**
```json
{
  "jsonrpc": "2.0",
  "id": 42,
  "result": {
    "task_id": "tsk_1042",
    "replica_id": "ds4f-0",
    "state": "queued",
    "deduplicated": false,
    "effective_schedule": {
      "class": "agent",
      "priority": 160,
      "preemptible": true,
      "clamped": false
    },
    "estimated_ttft_ms": 185
  }
}
```

### 8.2 工作负载类别与默认优先级区间

| `schedule.class` | 默认优先级（区间） | 默认 `preemptible` | 默认 `cache.write` | 调度意图 |
|---|---|---|---|---|
| `interactive` | `220`（`200–255`） | `false` | `true` | 实时用户对话或语音交互；在分块边界抢占可抢占的 `batch`/`background` 预填充，优先 L1 驻留锁定。 |
| `control` | `190`（`170–199`） | `false` | `false` | 短输出路由器、安全护栏与分类器（`max_output_tokens <= 64`）；采用 SJF 同优先级仲裁，默认不写入 KV 分片。 |
| `agent` | `140`（`110–169`） | `false` | `true` | 自主多轮工具调用循环；配合 `ctx.hint(tool_wait)` 实现 L1 ↔ L1.5 协作分层。 |
| `batch` | `80`（`40–109`） | `true` | `true` | 并行子智能体扇出、Map-Reduce、Best-of-N；适用并发同前缀合并与慢尾任务提权（`straggler_boost`）。 |
| `background` | `20`（`0–39`） | `true` | `false` | 上下文压缩、记忆抽取、离线评测；向高优类别让渡执行槽位，同时受防饥饿保底机制保护（§11.2）。 |

### 8.3 拆分截止时间语义

所有截止时间计时器均**应**以服务端收到 `task.submit` 的时刻 **`t_received`** 为起点：

1. **`ttft_deadline_ms`** *（省略时兼容旧字段 `deadline_ms`）*：约束**首词元时延（TTFT）**（或预填充完成时间），在**准入前**依据 `est_queue_wait_ms + est_prefill_ms` 校验。
2. **`completion_deadline_ms`**：约束**任务终结完成时间**，按 `deadline_policy` 在准入前及执行中分别校验：
   - `"best_effort"` *（默认）*：仅用于 EDF 松弛度提权；服务端**不应**因超时拒绝或中止任务。
   - `"drop_if_missed"`：若服务端在准入前预估无法满足 `ttft_deadline_ms` 或 `completion_deadline_ms`，**应**在分配执行槽位前以 JSON-RPC 错误 **`-32020`（`deadline_unachievable`）** 快速拒绝，并附 `"data": { "phase": "admission", "estimated_ms": ..., "deadline_ms": ... }`。一旦准入则正常执行完毕。
   - `"abort_if_missed"`：同时执行上述准入前快速拒绝，且若执行期间 `now > t_received + completion_deadline_ms`，服务端**应**在下一个分块或解码步边界中止任务，发出携带 `"type": "task.deadline_missed"`、`"code": -32020` 与 `"phase": "decode"` 的 `task/event`。

### 8.4 规范任务状态机

合法任务状态包括：`queued`、`admitted`、`kv_restoring`、`prefilling`、`preempted`、`generating`，以及终态 `completed`、`cancelled`、`deadline_missed`、`failed`。

- 状态转移**应**严格遵循以下有向边：
  - `queued` → `admitted` | `cancelled` | `deadline_missed` | `failed`
  - `admitted` → `kv_restoring` | `prefilling` | `cancelled` | `failed`
  - `kv_restoring` → `prefilling` | `cancelled` | `failed`
  - `prefilling` → `preempted` | `generating` | `cancelled` | `deadline_missed` | `failed`
  - `preempted` → `prefilling` | `cancelled` | `deadline_missed` | `failed`
  - `generating` → `completed` | `cancelled` | `deadline_missed` | `failed`
- 终态为**吸收态**：一旦任务进入 `completed`、`cancelled`、`deadline_missed` 或 `failed`，服务端**不得**再触发状态转移或发出该 `task_id` 的任何 `task/event` 通知。

### 8.5 在途控制方法（`task.reprioritize`、`task.cancel`、`task.attach`、`task.pause`、`task.resume`）

- **`task.reprioritize`**：`{ task_id, class?, priority?, ttft_deadline_ms?, completion_deadline_ms? }`。服务端**应**原子更新排队或运行中任务的调度参数（受 §4.3 上限约束），并推送 `task/event { "type": "task.reprioritized", ... }`。
- **`task.cancel`**：`{ task_id, reason? }`。服务端**应**在下一个分块或解码步中止排队、预填充或解码中的任务，释放执行槽位并推送终态事件 `task/event { "type": "task.cancelled", "reason": ... }`。对已处于终态的任务重复调用**应**保持幂等，且**不应**重复发送终态通知。
- **`task.attach`**：`{ task_id, after_seq }`。执行有界事件重放与实时订阅原子切换（§6.3）。
- **`task.pause` / `task.resume`** *（L2 `oasp.cluster.v1`）*：跨全部张量并行节点同步挂起活动任务（`keep_kv: "l1.5" | "drop"`）、释放执行槽位，并在 `task.resume` 时恢复执行（§11.3）。

### 8.6 `task/event` 通知报文封装

所有任务生命周期通知均**应**遵循以下报文结构：

```json
{
  "jsonrpc": "2.0",
  "method": "task/event",
  "params": {
    "task_id": "tsk_1042",
    "seq": 4,
    "ts_ms": 1796256800412,
    "type": "task.delta",
    "kind": "text",
    "delta": "Q4 ARR reached $48.2M."
  }
}
```

标准 `params.type` 枚举：`task.queued`、`task.kv_restoring`、`task.prefilling`、`task.preempted`、`task.resumed`、`task.reprioritized`、`task.delta`（`kind` 取 `"text" | "reasoning" | "tool_call_start" | "tool_call_args"`）、`task.completed`（`cache.on_complete == "keep"` 时携带 `ctx_id`，以及 `output`、`usage`、`kv_tier`）、`task.cancelled`、`task.deadline_missed`（`code: -32020`）、`task.failed`。

---

## 9. 关联任务组：`group.*`（规范性）

`Group`（`group_id`）通过显式成员边界协调 `all`（全量屏障）、`quorum`（法定数）或 `race`（竞速）关联任务集合，支持引擎侧并发同前缀合并、慢尾任务提权及在下一解码步及时取消落败兄弟分支。

### 9.1 任务组方法

| 方法 | 参数 | 返回结果 |
|---|---|---|
| `group.create` | `policy`（`"all" \| {"quorum": k} \| "race"`）、`expected_members?`（`integer >= 1` 或 `null`）、`idempotency_key?`、`shared_ctx_id?`、`straggler_boost?`（`bool`，默认 `false`）、`max_concurrency?`、`deadline_ms?`、`default_schedule?`、`cancel_on_fail?`（`bool`，默认 `true`）、`acl?` | `{ group_id, policy, expected_members, sealed, shared_ctx_id, deduplicated }` |
| `group.seal` | `group_id` | `{ group_id, sealed: true, total_members, state }` |
| `group.status` | `group_id` | `{ group_id, policy, state, expected_members, sealed, total, active, completed, failed, cancelled, winner_task_ids }` |
| `group.cancel` | `group_id`、`reason?` | `{ group_id, state: "cancelled", cancelled_task_ids }` |

### 9.2 成员边界与终止规范规则

1. **定长成员与开放封闭：**
   - 若创建时指定 `expected_members: N`（`N >= 1`），服务端在准入第 `N` 个成员任务时**应**自动将任务组转为已封闭状态（`sealed = true`）。
   - 若省略 `expected_members` 或置为 `null`，任务组以**开放态**（`sealed = false`）启动，直至调用 `group.seal(group_id)`（或 `race`/`quorum(k)` 提前满足）后封闭。
2. **未封闭禁止提前满足或提权：** 当 `sealed == false` 时，服务端**不应**将 `policy: "all"` 任务组判定为 `satisfied`，亦**不应**触发 `straggler_boost`。
3. **封闭后晚交拒绝：** 任何引用已处于 `sealed`、`satisfied`、`failed` 或 `cancelled` 状态任务组（或将超出 `expected_members` 上限）的 `task.submit`，服务端均**应**在排队前以 **`-32014`（`group_closed`）** 拒绝。
4. **提前满足（`race` 与 `quorum(k)`）：** 令 `"race"` 的 `k = 1`，`{"quorum": q}` 的 `k = q`。当 `completed >= k`（即使 `sealed == false`）时，服务端**应**立即将任务组转入终态 `"satisfied"`，以 `-32014` 拒绝后续提交，记录 `winner_task_ids`，在下一分块或解码步取消全部剩余活动兄弟任务，并推送 `group/event { "type": "group.satisfied", "winner_task_ids": [...], "cancelled_task_ids": [...] }`。
5. **法定数不可达（`group.failed`）：** 任务组封闭后（或定长 `expected_members = N`），令 `"all"` 的 `required = N`、`{"quorum": k}` 的 `required = k`、`"race"` 的 `required = 1`。每当 `completed + active < required`，服务端**应**立即转入终态 **`"failed"`**，推送 `group/event { "type": "group.failed", "reason": "quorum_unreachable", "completed": ..., "required": ... }`；当 `cancel_on_fail` 为 `true` 时**应**取消其余活动成员。
6. **慢尾任务提权：** 当 `straggler_boost` 为 `true`、任务组已封闭且满足 `completed >= ceil(0.75 * total)` 且 `active >= 1` 时，服务端**宜**通过 `task.reprioritize` 自动提升剩余活动成员优先级（受任务组归属主体 `max_priority` 钳制）。

---

## 10. 闭环遥测：`engine/*`、`kv/*`（规范性）

### 10.1 `engine/state` 推送与 `engine/state.get`

服务端按协商的 `engine_state_interval_ms` 周期推送 `engine/state` 通知（`0` 表示关闭周期推送）。客户端**可**随时调用 `engine/state.get` 主动轮询。

```json
{
  "jsonrpc": "2.0",
  "method": "engine/state",
  "params": {
    "ts_ms": 1796256800123,
    "engine_epoch_id": "ep_1796256800_9c2b7b",
    "replicas": [
      {
        "id": "ds4f-0",
        "models": ["deepseek-v41"],
        "active_slots": 3,
        "max_slots": 8,
        "prefill_queue_tokens": 18400,
        "starvation_policy": "wrr_floor",
        "preemption_mode": "pause_in_slot",
        "estimated_ttft_ms": {
          "interactive": 190,
          "control": 210,
          "agent": 420,
          "batch": 1450,
          "background": 6200
        },
        "kv_occupancy": {
          "l1_entries": 12,
          "l1_tokens": 184000,
          "l1_pct": 1.3,
          "l15_entries": 4,
          "l2_entries": 184
        },
        "counters": {
          "preemptions_total": 1,
          "deadlines_dropped_total": 1,
          "cancellations_total": 2,
          "starvation_promotions_total": 0
        },
        "overload": false
      }
    ]
  }
}
```

### 10.2 `kv/residency` 驻留变更通知

当 `kv_residency_push` 为 `true` 且上下文句柄的标准 KV 层级（`"l1"`、`"l1.5"`、`"l2"` 或 `"evicted"`）发生变化时，服务端**应**推送 `kv/residency` 通知。任务完成事件中的 `task.completed.kv_tier` 字段**可**附加报告引擎细分实现值（如 `"l2_striped_ssd"` 或未命中前缀缓存时的 `"cold"`）。

```json
{
  "jsonrpc": "2.0",
  "method": "kv/residency",
  "params": {
    "ctx_id": "ctx_91",
    "replica_id": "ds4f-0",
    "prev_tier": "l1",
    "tier": "l1.5",
    "token_count": 14208,
    "ts_ms": 1796256802400
  }
}
```

---

## 11. 调度器、防饥饿保底与抢占语义（规范性）

### 11.1 有效优先级计算

遵循 L1 调度能力集（`oasp.sched.v1`）的引擎按以下有效优先级公式对待命任务排序：

```text
eff_prio(t) = min(cap(t), t.priority + delta_straggler(t) + delta_slack(t) + floor(wait_s(t) * 2))
```

其中：

- `cap(t)`：当 `t.priority >= 200`（`interactive` 区间）时为 `255`，其余类别为 `199`；仅在触发防饥饿保底机制（§11.2）时突破至 `255`。
- `delta_straggler(t)`：因 `straggler_boost`（§9.2 规则 6）触发的慢尾提权增量；**推荐默认值**为生效时 `+25`，否则 `0`。
- `delta_slack(t)`：依据剩余松弛时间 `slack_ms = ttft_deadline_ms - est_ttft_ms` 计算的 EDF 提权增量；**推荐默认值**为 `slack_ms <= 500 ms` 时 `+20`，`slack_ms <= 2,000 ms` 时 `+10`，其余为 `0`。
- `wait_s(t)`：自 `t_received` 起累计等待秒数。

同优先级仲裁**宜**依次按以下规则决胜：（1）`control` 类别优先最短未缓存提示词（SJF）；（2）L1 KV 前缀命中局部性；（3）先到先服务（FIFO）接收顺序。

### 11.2 防饥饿保底机制（`wrr_floor`）

仅靠类内上限老化无法避免持续 `interactive` 流量下 `batch`/`background` 任务的无限期饥饿。遵循 L1 的服务端**宜**实现 `starvation_policy: "wrr_floor"`：

- 当某待命任务等待时长 `>= starvation_ms`（**推荐默认值** `10,000 ms`）仍未获准入，且紧邻上一个准入窗口未发生过保底提权时，调度器**应**授予该任务一次越级提权（`eff_prio = 255`），并递增 `counters.starvation_promotions_total`。
- 如运维侧需要不设防饥饿保底的严格优先级调度，**可**配置 `starvation_ms = 0`；此时服务端**应**在 `engine/state` 中如实通告 `starvation_policy: "strict_priority"`。

### 11.3 抢占模式（`pause_in_slot` 与 `checkpoint_l15`）

服务端**应**在 `oasp/hello`（`models[].preemption_modes`）与 `engine/state` 中如实通告实际实现并启用的抢占模式：

1. **`pause_in_slot`（L1）：** 长耗时可抢占预填充按固定分块（**推荐默认值** `4,096` Token）分段推进。在分块边界处，若存在待命任务满足 `eff_prio(waiter) >= eff_prio(reader) + 30` 且尚有空闲执行槽位，引擎将高优任务准入空闲槽位，推送 `task.preempted`，并将原预填充中间状态保留在原槽位中不丢弃已算 KV。高优突发结束后自动恢复（`task.resumed`）。
2. **`checkpoint_l15`（L2 — 全槽位回收）：** 跨全部张量并行节点同步将部分预填充 KV 状态迁出活动执行槽位并存至主机内存，在槽位饱和时实现 GPU 槽位全量回收，待恢复执行时再迁回。

---

## 12. OpenAI `/v1/responses` 兼容适配（规范性）

### 12.1 持久化与缓存保留正交矩阵

通过 OASP 提供 `/v1/responses` 兼容适配层的网关**应**将 **`store`**（对话记录与 `previous_response_id` 句柄持久性）与 **`cache.write`**（KV 前缀分片写入）作为两个相互正交的控制维度：

| Responses `store` | `x_ominix_cache.cache_retention` | OASP 原语映射 | 句柄保留（`previous_response_id`） | KV 分片写入（`L1/L1.5/L2`） |
|---|---|---|---|---|
| `true` *（默认）* | `"default"` *（默认）* | `task.submit(cache: {read: true, write: true, on_complete: "keep"})` | 持久化（后续轮次返回 `200`；`response_id ↔ ctx_id` 一一对应） | 写入 KV 分层缓存 |
| `true` | `"none"` | `task.submit(cache: {read: true, write: false})` → 仅存记录锚点 | 持久化（`200`，按逻辑重放对话） | 跳过（不写入 KV 分片） |
| `false` | `"default"` | `task.submit(cache: {read: true, write: true, on_complete: "drop"})` | 不持久化（后续轮次返回 `404`） | 写入以供隐式前缀复用；任务结束后释放句柄 |
| `false` | `"none"` | `task.submit(cache: {read: true, write: false, on_complete: "drop"})` | 不持久化（后续轮次返回 `404`） | 跳过（临时私密轮次） |
| `generate: false` | `"default"` | `ctx.fork(warm: "eager")` | 持久化（`resp_id ↔ ctx_id`） | 执行 BPE 边界裁剪的 L1 预热 |

---

## 13. 标准 JSON-RPC 错误码注册表（规范性）

除标准 JSON-RPC 2.0 错误码（`-32700`、`-32600`、`-32601`、`-32602`、`-32603`）外，OASP 保留以下应用层错误码：

| 错误码 | 符号名称 | 规范触发条件 | 结构化 `error.data` |
|---|---|---|---|
| `-32003` | `permission_denied` | 跨主体未授权访问句柄、超出 `max_pinned_tokens` 配额、路径遍历越界或拒绝超限调度请求 | `{ "principal_id"?, "required_ceiling"? }` |
| `-32010` | `ctx_not_found` | `ctx_id` 不存在、已释放、已淘汰或因 `engine_epoch_id` 变更失效 | `{ "ctx_id" }` |
| `-32011` | `task_not_found` | `task_id` 不存在或已超过 `replay_ttl_ms` 过期 | `{ "task_id" }` |
| `-32012` | `group_not_found` | `group_id` 不存在 | `{ "group_id" }` |
| `-32013` | `replay_cursor_expired` | `task.attach` 的 `after_seq` 落后于 `earliest_retained_seq` | `{ "earliest_seq", "latest_seq" }` |
| `-32014` | `group_closed` | 向已封闭、已满足、已失败或已取消的任务组提交 `task.submit` | `{ "group_id", "state" }` |
| `-32020` | `deadline_unachievable` | 在 `drop_if_missed` 或 `abort_if_missed` 策略下无法满足 `ttft_deadline_ms` 或 `completion_deadline_ms` | `{ "phase": "admission" \| "decode", "estimated_ms"?, "deadline_ms"? }` |
| `-32021` | `overloaded_shed` | 引擎显存或执行槽位饱和过载卸载触发 | `{ "retry_after_ms"? }` |
| `-32022` | `context_window_exceeded` | `token_count + max_output_tokens > context_window` | `{ "token_count", "context_window" }` |
| `-32030` | `modality_unsupported` | 目标模型或工作节点不支持所请求的 `modality` | `{ "modality", "supported" }` |
| `-32031` | `constraint_invalid` | `output_constraint` 结构化模式或文法无效 | `{ "reason" }` |
| `-32040` | `preempted_unrecoverable` | 被抢占任务的检查点在内存压力下已被淘汰 | `{ "task_id" }` |

### 13.1 上下文超限恢复与交错推理连续性（规范性）

1. **保持官方模板纯净：**服务端**不得**为掩盖上下文超限而静默篡改、删减历史轮次或偏离目标模型的官方对话与推理模板。
2. **规范超限错误码（`-32022`）：**当 `token_count + max_output_tokens > context_window`（或预填充/解码步超出引擎 `max_model_len`）时，服务端**应**在直接 JSON-RPC 错误响应与终态 `task.failed` 通知中统一返回规范错误码 `-32022`（`context_window_exceeded`）。客户端解码时**可**额外兼容早期网关的旧版别名 `-32015`，并**宜**通过自主压缩对话历史后发起新的 `ctx.fork` 完成优雅恢复。
3. **交错推理链原位保留：**对于支持交错思考链的推理模型（如 DeepSeek-V4.1），会话上下文句柄**宜**在缓存的 KV 前缀中跨工具轮次保留助手的 `"type": "reasoning"` 条目，使后续轮次直接继承思考状态而无需重复推导。

---

## 附录 A. 参考实现实测报告（资料性）

参考 RFC 7942，本附录记录接入 `OminiX-API` 网关并运行 DeepSeek-V4.1-Flash 的**两套独立纯 Rust 推理引擎**验证结果，推动 `oasp/1.0` 迈向里程碑 1 稳定化。

### A.1 参考引擎一 — 4 × Mac Studio M5 Ultra（`dsv41-serve`，MLX / TB5 RDMA）

`OminiX-API` 网关 + `dsv41-serve`（`OminiX-ds4f-cluster`），运行于 4 台 Mac Studio M5 Ultra（单机 256 GB 统一内存、Thunderbolt 5 RDMA）。通过全部 10 项里程碑 1 一致性测试用例（`28/28` 网关测试 + `32/32` 引擎测试），端到端实测结果如下：

| 验证项 | 实测结果 |
|---|---|
| 同机 UDS 控制面往返时延（`ctx.inspect`） | **`117 µs` p50**（目标 `< 250 µs`） |
| 推理引擎完整重启后的 L2 NVMe 前缀恢复 | **`28 ms` 恢复 `3,918` Token**（`kv_tier: "l2_striped_ssd"`） |
| `pause_in_slot` 分块抢占（`interactive` 抢占 10 块 `background`） | 实时任务 **`1,659 ms`** 完成；被暂停后台任务自动恢复并在 **`5,858 ms`** 完成 |
| 准入前 `ttft_deadline_ms: 50` 快速拒绝（`drop_if_missed`） | 分配槽位前 **`28.3 ms`** 返回 `-32020` |
| `race` 任务组兄弟取消与晚交拒绝 | 胜出者完成；**2 个落败兄弟在下一解码步取消**；第 4 次晚交返回 `-32014` |
| 跨传输 UDS → 局域网 WS `task.attach` 重放 | 经 `/v1/oasp/ws` 原子重放 `4` 条 UDS 事件，零丢失、零重复 |
| `ctx.drop(cascade: true)` 上下文树清理 | 原子级联释放 `3` 个上下文句柄 |
| 生产级智能体基准压测（`2× TP=2` 与 `1× TP=4` 累计 `4,213` 次请求） | **`94.5%–98.4%`** KV 缓存命中率，**`0`** 次集群故障 |

### A.2 参考引擎二 — 8 × 华为昇腾 910B1（`dsv41-ascend-serve`，CANN 9.3 / HCCL）

`OminiX-API` 网关 + `dsv41-ascend-serve`（`OminiX-ds4f-ascend`，DP2/TP4/EP8、17 个自研 Ascend C AIV 融合算子、DSpark MTP `K=5/4/3`、`max_model_len=79744`），运行于 8 卡华为昇腾 910B1（单卡 64 GiB HBM），由 `octos 2.1.0` + Harbor 0.24 经 `oasp-sdk-rs` 端到端驱动（同等 `EFFORT=low`）。全部 167 组原始逐题 CSV 见 `OminiX-ai/OminiX-ds4f-ascend/docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md`：

| 基准 / 压测指标 | OpenAI Chat HTTP | 原生 OASP v2（WS + HBM 锁定） | 实测收益 |
|---|---|---|---|
| KV 淘汰冲击压测（`2×30.4K` 智能体 + `176K` 冲刷） | `5,101.6 ms` TTFT · `0.00%` KV · `412.9 KB` 报文 | **`118.7 ms` TTFT** · **`99.43%` KV** · **`2.6 KB` 报文** | **`42.98×` TTFT** · **`8.62×` 轮次** · **`158.8×` 报文** |
| 实网 `octos 2.1.0` 并发集群（`C=16` 智能体） | 总耗时 `98.72 s` · 中位 `66.00 s` · 命中 `88.8%` | **总耗时 `79.47 s`** · **中位 `51.52 s`** · **命中 `90.3%`** | **`1.24×` 总耗时** · **`1.28×` 中位** · `717.5 tok/s` |
| Harbor **TB2.1**（87 项任务，`N=4`） | `49/87`（56.32%）· 4h 20m · 3.31M 输出 | **`53/87`（60.92%）**· 3h 40m · 2.12M 输出 | **`+4.60 pp`** · **`1.18×` 提速** · **`-36.0%` 输出** |
| Harbor **Algo20**（20 项任务，`N=1`）* | 均值 `2.678×`（13/20 >=1×）· 5h 16m | **均值 `3.882×`**（20/20 出分，峰值 39.54×）· 2h 23m | **`+44.9%` 均值** · **`2.22×` 提速** · `97.69%` 命中 |
| Harbor **FCS20**（20 项超长上下文 SWE，`N=2`） | 均值 `0.1765`（8/20 >0）· 22.73M 输入 | **均值 `0.2248`**（12/20 >0）· 38.42M 输入 | **`+27.4%` 均值** · **`+69.0%` 上下文吞吐** |
| **127 项编程智能体全量对照合计** | 123/127 出分 · 70 >0 · 14h 08m · 6.62M 输出 | **126/127 出分 · 74 >0 · 10h 31m · 4.56M 输出** | **`1.34×` 提速（省 `3h 37m`）**· **`-31.1%` 输出** |
| **20h 19m 五阶段生产压测**（167 组） | 1,793,095 推理步 · 25.48M 计算词元 | **`99.26%` APC**（1.5873 亿 / 1.5991 亿）· **`3.590 tok/step`** | **`3,295` 锁定 / `0` 泄漏 · `26` 无损抢占 · `0` 故障** |

*\*Algo20 分布说明：原生 OASP v2 在总用时缩短 `2.22×` 的同时获得更高平均加速比（`3.882×` 对比 `2.678×`），但单题 `>= 1×` 达标数呈双峰分布（OASP `9/20` 对比 OpenAI HTTP `13/20`）。OASP 会话 KV 前缀中保留交错 `"type": "reasoning"`（`Δprompt / prev_out = 1.03`，对比 OpenAI HTTP `0.18`）带来了通过率提升与 `31.1%` 输出词元节省，同时规范 `-32022` 恢复机制实现了 `0` 次溢出崩溃。*

---

## 附录 B. 历史 WebSocket 协议迁移指南（资料性）

由早期 WebSocket 协议（如采用 `engine/hello`、`response.create`、`session/hint` 的 `ominix-inference/v1`）迁移至 OASP 时，实现宜将旧端点（如 `/v1/ominix/ws`）挂载为独立协议转译适配层，而非直接映射至 `/v1/oasp/ws`，以保持版本边界清晰与能力协商隔离。
