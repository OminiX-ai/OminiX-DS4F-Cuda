# 可行性现行状态

2026-12-13 / 0.1.0 / L0。方案阶段已转为真实实施，现行入口为 [实测报告](../index.html)、[设计](DESIGN.md)、[验收记录](../reports/acceptance.json)。原先“尚未实现/未下载权重/未编译”的 0.1.0 方案已归档至 [planning/FEASIBILITY-0.1.0.md](planning/FEASIBILITY-0.1.0.md)，仅供追溯。

单卡 RTX3090 可以承载真实小模型上的 Rust/CUDA OASP 初版。是否通过本轮数值和行为门槛，以报告记录为准。DS4F 实际部署容量、GPU型号/卡数、量化制品和目标负载待定，不从0.6B结果外推。参考 Ascend 的固定 Rust 源码已补充到 sources.json，性能表只作上游参考，未计为本项目真机实测。
