# 第三方来源与许可

运行代码使用 crates.io Candle 0.9.2（MIT OR Apache-2.0）及 Cargo.lock 的其余依赖；实际模型实现直接调用 candle_transformers::models::qwen3，使用 CUDA FP32。官方 oasp-sdk-rs 作为独立测试程序的 git 依赖，固定至 19a4a8864f46f7463e1cd05faa6b1dee60dc2110。两者未替换为未固定分支。

docs/evidence/qwen3-candle-0.9.2.rs 是 Candle 对应版本原始模型代码快照。docs/evidence/qwen3-bf16-experiment.rs 是从该文件派生的未接受实验：调整 RMSNorm、RoPE逐步舍入及softmax精度后，仍未满足原定BF16门槛，故不在 src/main.rs 模块树中构建。保留仅为复盘，许可见 evidence/licenses/LICENSE-MIT、LICENSE-APACHE。最终验收使用原始Candle FP32路径，不能把该实验说成已修复BF16。

参考 Mac/Ascend/API 仓库的固定代码用于理解协议和后端边界；来源和文件散列见 sources.json，各源码快照保留原有注释/版权。没有把其 DS4F 引擎当作本项目已实现代码。Qwen3 权重及 tokenizer 许可沿用模型仓库 LICENSE，只下载至服务器 models/，不随本项目源码报告分发。

本项目新写的 Rust 控制面、传输层和测试脚本按 Cargo.toml 中 MIT OR Apache-2.0 授权；此处不是完整第三方依赖许可法律审计，正式分发前需按锁定依赖生成并复核完整license清单。
