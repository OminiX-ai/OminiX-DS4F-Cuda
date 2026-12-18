# GPT-6.3 Astra 与 DS4F-1214 后台执行

v1.0 · 2026-12-16 · L0 讨论稿　[阶段结果](../reports/phase1/index.html) · [运维手册](../ops/phase1/README.md) · [接手技能](../.agents/skills/ds4f-cuda-run/SKILL.md)

接手者先核对两机状态，沿用已有队列，避免重复启动。平台维护者核对规则作用域、独立服务、断连与恢复。性能工程师按[阶段指南](../CUDA-PLAN.md)核对同配置原始记录。配置检查通过须满足项目技能在目标目录各出现一次、上游入口未引入该技能、原有技能正文摘要未改变，且只读检查能区分暂停进程和实际占卡。模型性能与正式发布另行验收。

## 按官方说明作出的调整

用户所写 CPT-6.3 Astra 按本机配置和 [OpenAI 模型页](https://developers.openai.com/api/docs/models/gpt-6.3-astra) 确认为 GPT-6.3 Astra。沿用本机 `gpt-6.3-astra` 和 `xhigh`，没有改模型、权限或费用选项。按 [GPT-6.3 使用指南](https://developers.openai.com/api/docs/guides/latest-model#prompting-best-practices) 保留明确的交付标准，减少无关流程约束，写清可自主处理的范围和必须保留的证据。

| 入口 | 范围与改动 |
|---|---|
| `~/.codex/AGENTS.md` | 优化原有全局规约。保留 L0–L2、公式算例、来源冲突和人工签核。补充授权边界、部分受阻时的行动和可恢复交接。原版备份在 `~/.codex/backups/gaac-20261216-2324/AGENTS.md`。 |
| [GAAC](../../AGENTS.md) · [模型仓](../AGENTS.md) · [算子仓](../../OminiX-Cuda/AGENTS.md) | GAAC 是多仓工作区。按 [AGENTS.md 发现规则](https://learn.chatgpt.com/docs/agent-configuration/agents-md) 分别设置入口。保留 3090 和上游文档子目录的原有约定。 |
| [ds4f-cuda-run](../.agents/skills/ds4f-cuda-run/SKILL.md) | 按[官方技能说明](https://learn.chatgpt.com/docs/build-skills)维护一份正文。工作根与算子目录通过相对符号链接发现它。两仓需同级放置，移动时保留隐藏目录及链接。禁止在上游副本直接修订内置技能。 |
| [只读检查](../.agents/skills/ds4f-cuda-run/scripts/status.py) | 在 G1 查实际 systemd 主进程、进程状态、轮次及 GPU 归属。EIGHT_OWNED 仅表示采样时独占八卡，服务可用性和结果另查该轮记录。 |

[官方长期任务说明](https://learn.chatgpt.com/docs/long-running-work) 中的 Persistent mode 可延长同一请求内的工作。本次不依赖它保持会话，也未在客户端开启它。C0 与 G1 使用启用 Linger 的 systemd 用户服务，远端调度器独立读写运行状态。远端没有检测到 Codex 命令，复制操作指南不会让 systemd 自动读取 Skill。C0 的本地模型仅选择受控配置，没有任意开发或代签权限。

## 验收记录

- Mac 工作区和本机配置初查了 22 份 AGENTS.md、238 份 SKILL.md。排除废弃 mini、依赖缓存和构建目录。工作区 198 份技能中有 30 个上游副本的字段或描述不符合本机技能创建器的严格校验。扫描按文件计数，未逐一运行上游技能。这些文件保留原样。详见[扫描与发现结果](../reports/phase1/codex-audit.json)。
- 终端 Codex 0.142.4 首次检查时自动更换了系统技能缓存。使用当前 VS Code 的 0.177.4 恢复，逐一比对原有 238 个入口 SHA-256，全部相同。官方 quick_validate.py 校验新技能通过，0.177.4 的 skills/list 在 GAAC、模型仓、算子目录各发现一次，纯基线仓为零。未评估模型自动选择的命中率或不同提示词的任务收益。
- 只读脚本在 8 种模拟状态下返回预期结果。2026-12-16 上海时间 23:27 G1 调度进程暂停时返回 DISPATCH_STOPPED，23:28 恢复后返回 EIGHT_OWNED。C0 Agent 与 G1 协议通道连通。可用运维手册中的 status、ping 和技能内脚本重查。
- 人工负责人和签核待定。尚未实测整机断电、任意故障下的自动恢复、T6 独立重建与正式提升。后台任务超出预算或门槛未通过时留档停在 BLOCKED。若进入 REVIEW，仍需独立复核。

独立 AI 于 2026-12-16 仅阅读本页、项目技能、模型仓 AGENTS.md 与运维手册，正确复述交接目标、复核分工和通过条件，并识别 T 状态及复验边界。根据复核意见统一暂停与恢复入口，补充进程停止和调度暂停的区别。未连接设备，不计人工签核。
