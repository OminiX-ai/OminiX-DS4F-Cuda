"""Use SGLang's own CLI while keeping credentials off the process command line."""
import os
import runpy
import sys

if __name__ == "__main__":
    sys.argv.extend(["--api-key", os.environ["SGLANG_API_KEY"]])
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)
