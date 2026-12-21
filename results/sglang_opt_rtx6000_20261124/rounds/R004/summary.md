# R004 交接：FlashInfer RS/AG 实验尚未完成

2026-12-03 整理。原轮次在 2026-11-25 被中止，无完整计分试验。已有修改现保存为 `0958d8a`，标签 `wip/r004-fi-rsag-unvalidated-20261203`，待郑老师继续优化。

- 新增 FlashInfer PCIe-IPC RS/AG 后端，默认仍为 NCCL。
- 当前代码与 [原 WIP 补丁](r004_uncommitted_wip.patch) 对应的功能一致（该补丁是提交前留档）。
- [NCCL 微基准](mb/res_make_tree_nccl.json) 与 [FI 微基准](mb/res_make_tree_fi.json)：1024/2048/4096/8192 token，8 GPU，eager/no-graph，FI 约慢 5.6%–6.7%。
- [测试实现](mb/fi_large.py) 和 [运行脚本](mb/run.sh) 保留。测试直接调用底层传输，并未覆盖完整服务的后端选择和回退。
- 未找到完整服务、模型质量、AgentX、Graph/超容量回退和持续运行的验收证据。不能把 R002 的收益归到 R004。
- 原始完整对话和重复提示已移入工作区外清理备份；工具、微基准、结果和补丁仍在本目录。
