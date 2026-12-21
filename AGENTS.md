# DS4F CUDA 模型与服务

唯一现行规则与三级漏斗见 [SPEC.md](SPEC.md)（索引入口 [CUDA-PLAN.md](CUDA-PLAN.md)，历史全文归档于 [docs/archive/CUDA-PLAN-v0.9.2.md](docs/archive/CUDA-PLAN-v0.9.2.md)）。

- **定位**：负责 1214 推理引擎定制、并行与调度、KV Cache、Rust OASP 网关、两机原子执行与端到端评测。通用 SM120 算子与八卡通信微基准放同级 `../OminiX-Cuda`。
- **选手环境**：按 [ARENA.md](ops/phase1/ARENA.md) 仅使用 `ssh-agent.gaac.cloud`（C0: `/workspace/submission/larry_cx`）与 `ssh-gpu1.gaac.cloud`（G1: `/scratch/submission/larry_cx`）。执行单轮任务使用 [atomic_run.sh](ops/phase1/atomic_run.sh)，前台硬超时并确保退出释放 GPU 0–7。
- **自底向上与门禁**：P0 锚点 → **L6 → L5 → L4–L1**。常开 DSpark、预填充/解码双 CUDA 图、Radix 前缀缓存与 FP4 Indexer；Tier 1 必过 5 例贪心，Tier 2 必过 3 对同机配对（全正、中位数 `≥+3%` 且超噪声、P95 `≤105%`）与 12 项 OASP 沙箱任务。
- **默认路径与回退**：通过 Tier 2 的优化直接接入标准无参默认路径；低/负收益项默认关闭，正确性失败立即回退并保留反例。
- **L0 / L2 同步解耦**：日常试错仅存轻量 `result.json` 与更新 [SPEC.md](SPEC.md) 看板；仅在阶段基线、正式晋级或交还环境时同步 Mac 并按 [CUDA-PLAN.md](CUDA-PLAN.md#mac-本地-git-与同步记录) 本地提交，不自动推送。
- **本地回归**：Python 单测 `python3 -B -m unittest discover -s tests && python3 -B -m unittest discover -s tests/phase1/tools`；网关修改在 G1 锁定环境执行 `cargo test --locked --offline` 与 `tests/sglang_gateway.py`。运维接手见 [ds4f-cuda-run](.agents/skills/ds4f-cuda-run/SKILL.md)。
