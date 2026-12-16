# 构建、启动和复测

0.1.0 / L0，适用 Linux x86_64 + RTX3090 SM86，CUDA12.0、g++12.4、Rust1.94.1。该主机默认 GCC13 不适配现有 nvcc12，所以仅为本命令指定 g++12；不改变默认编译器/驱动。Mac本机只保存源码和报告，不宣称本机CUDA可运行。

```sh
cd /home/ubuntu/data_1/chenxing/ominix-ds4f-cuda
CUDA_COMPUTE_CAP=86 NVCC_CCBIN=/usr/bin/g++-12 CARGO_BUILD_JOBS=4 /home/ubuntu/.cargo/bin/cargo build --locked --release --features cuda
CUDA_COMPUTE_CAP=86 NVCC_CCBIN=/usr/bin/g++-12 CARGO_BUILD_JOBS=4 /home/ubuntu/.cargo/bin/cargo test --locked --release --features cuda
```

依赖锁在 Cargo.lock。模型权重由 scripts/download_model.py 固定至 Qwen/Qwen3-0.6B 的 `c1899de289a04d12100db370d81485cdf75e47ca`；查看脚本中的实际下载目录/文件白名单后运行。SHA256和大小见 reports/build-baseline.json。首次在另一环境复现时下载：

```sh
/home/ubuntu/data_1/chenxing/gaac_single_gpu_20261201/.venv/bin/python scripts/download_model.py --directory models/qwen3-0.6b
```

本开发机已准备好该目录，不需重复下载；另一环境可使用具备huggingface_hub的独立Python环境，记录版本。不把权重放进源码发布包。

```sh
python3 scripts/dev_service.py
# loopback :18193；2 slots；chunk64；2048 context window；8192 native-cache token budget
# 首次启动生成 configs/auth-dev.json（0600），仅用于本机开发。
```

若需本地访问，可通过用户已有 SSH 连接转发该 loopback 端口。请保持 Bearer 认证。服务管理脚本只处理本项目 PID 记录，并核对 /proc cmdline 后停止。遇到残留 socket 会报错，应先确认所属服务已停，不覆盖现有 socket。不要清理其他 GPU 任务。

本轮使用开发机已有独立环境中的 Python，仅作测试参考，不参与 Rust 服务推理：

```sh
PYTHON_TEST=/home/ubuntu/data_1/chenxing/gaac_single_gpu_20261201/.venv/bin/python
python3 scripts/capture_resources.py "$PYTHON_TEST" tests/integration.py
CARGO_BUILD_JOBS=4 CARGO_TARGET_DIR=.cache/sdk-target /home/ubuntu/.cargo/bin/cargo build --release --locked --manifest-path tests/sdk-interop/Cargo.toml
OASP_PROJECT_ROOT="$PWD" .cache/sdk-target/release/oasp-cuda-sdk-interop > reports/sdk-interop.json
python3 scripts/dev_service.py stop
"$PYTHON_TEST" tests/edge_cases.py
"$PYTHON_TEST" scripts/numeric_check.py
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

edge_cases.py 自行管理独立的 :18194 CUDA 子进程（1 slot、chunk32、100ms replay TTL、3000ms idem TTL、512 token KV预算），测试后 SIGINT 停止自己启动的进程。数值对照需额外 PyTorch/Transformers CUDA 环境。本轮版本见 numeric-check.json，不应无记录升级。测试日志、协议轨迹、原始 logits 和资源采样写 reports；重复执行前自行归档旧记录，以保留证据链。

本地 `python3 scripts/build_report.py` 从 JSON 生成离线 index.html，`node tests/browser.cjs` 使用隔离 Chrome 配置检查 file:// 展示、筛选、轨迹切换和移动端。最终独立阅读与人工审核状态见 reports/independent-review.json、reports/acceptance.json。测试完成后开发服务已停止；再次启动按以上命令。
