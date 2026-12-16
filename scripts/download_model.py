"""One-time artifact preparation only; not part of the Rust inference path."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument("--directory", required=True)
args = p.parse_args()
snapshot_download(
    repo_id="Qwen/Qwen3-0.6B",
    revision="c1899de289a04d12100db370d81485cdf75e47ca",
    local_dir=str(Path(args.directory)),
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "README.md", "LICENSE"],
    max_workers=2,
)
print("artifact download complete")
