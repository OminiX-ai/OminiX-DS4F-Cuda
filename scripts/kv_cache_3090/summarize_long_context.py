"""Validate the longer-context measurements and update the offline HTML report."""
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from html import escape
from pathlib import Path
from overview_sections import update_overview

source = Path(sys.argv[1])
docs = Path(__file__).resolve().parents[2] / "docs/kv_cache_3090"
run = json.loads(source.read_text())
performance = defaultdict(list)
quality = defaultdict(list)
for row in run["rows"]:
    key = (row["nominal_length"], row["mode"])
    if row["kind"] == "qa":
        assert row["passed"] == (row["answer"] == row["expected"] and row["eos"])
        quality[key].append(row)
    else:
        assert row["kind"] == "performance" and row["steps"] == 32
        performance[key].append(row)
assert len(run["cap_control"]) == 10 and len(performance) == 22 and len(quality) == 16
assert all(sorted(r["repeat"] for r in group) == [0, 1, 2] for group in performance.values())
assert all(sorted(r["position"] for r in group) == [0, .5, 1] for group in quality.values())

summary = {"environment": run["environment"], "raw_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
           "warmup_36pct": {r["mode"]: r.get("oom", "ok") for r in run["cap_control"]}, "performance": [], "qa": []}
for (length, mode), samples in sorted(performance.items()):
    def median(field):
        return statistics.median(row[field] for row in samples)
    summary["performance"].append(dict(length=length, tokens=samples[0]["input_tokens"], mode=mode,
        prefill_ms=median("prefill_ms"), tpot_ms=median("tpot_ms"), tpot_range=[min(r["tpot_ms"] for r in samples),max(r["tpot_ms"] for r in samples)],
        kv_mib=median("cache_bytes_after_prefill")/2**20, peak_allocated_gib=max(r["peak_allocated_bytes"] for r in samples)/2**30))
for (length, mode), samples in sorted(quality.items()):
    summary["qa"].append(dict(length=length,mode=mode,passed=sum(r["passed"] for r in samples),
                              by_position=[(r["position"],r["answer"]) for r in samples]))
summary_path = docs / "LONG_CONTEXT_summary.json"
summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n")

def table(headers, rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th scope="col">'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(cell))+'</td>' for cell in row)+'</tr>' for row in rows)+'</tbody></table></div>'

perf_table = table(["输入 token","方法","Prefill ms","每步 ms","KV MiB","进程分配峰值 GiB"],
                   [[r["tokens"],r["mode"],f'{r["prefill_ms"]:.1f}',f'{r["tpot_ms"]:.2f}',f'{r["kv_mib"]:.1f}',f'{r["peak_allocated_gib"]:.2f}'] for r in summary["performance"]])
qa_table = table(["方法","约 2K 正确数","约 4K 正确数"], [[mode]+[str(sum(r["passed"] for r in quality[length,mode]))+"/3" for length in (2048,4096)] for mode in sorted({m for _,m in quality})])
failures = [r["mode"] for r in run["cap_control"] if "oom" in r]
control = ("触及分配上限的路径为 "+", ".join(failures)) if failures else "10 条路径均通过两步预检"
off = sum(1 for r in run["cap_control"] if "oom" not in r)
longest = {r["mode"]: r for r in summary["performance"] if r["length"] == 4096}
def describe(name):
    row = longest[name]
    return f'{row["kv_mib"]:.1f} MiB、{row["tpot_ms"]:.2f} ms/token'
section = f'''<section id="round6"><h2>第六轮 · 释放显存后的长上下文复测</h2>
<p>2026-12-07，单张 RTX 3090，Qwen3-4B BF16。暂停同卡 vLLM 后观测到 23,786 MiB 空闲显存。先沿用第五轮 36% 的 PyTorch 进程分配上限、相同 2K 输入与预热顺序，完成 {off}/10 条路径。{control}。随后将上限设为 80%，完成下表的 2K 和 4K 正式测试。两次预检的分配器历史不同。</p>
<p>沿用第五轮代码。动态缓存逐步增长，静态缓存在固定位置写入，static2x 预留双倍长度。INT8 和打包 INT4 逐层还原 BF16，再量化更新。淘汰原型实际裁剪 K/V，初始预算为输入的一半。snap 首次按注意力筛选后继续增长，h2o 每步累计重要性，sink 留开头 4 个位置与最近历史。explicit 是完整 KV 的显式因果掩码对照。</p>
<p>每个长度、每种方法预热后随机排序测 3 次，每次固定解码 32 步。下表给出中位数，显存列取 3 次中的最高 allocated。KV 取 Prefill 后的持久存储。测试使用 Transformers eager 调用 SDPA。</p>{perf_table}
<p>问答将事实放在开头、中间或末尾。缓存处理完前段后才送入最后 48 个 token，最多生成 24 个 token，只输出正确代码并结束计为通过。同一事实位置始终匹配同一个代码，三道题只反映这些样例的表现。</p>{qa_table}
<p>在 {longest["dynamic"]["tokens"]} token 输入下，DynamicCache 的持久缓存与解码时间为 {describe("dynamic")}，INT8 为 {describe("int8")}，INT4 为 {describe("int4")}。这些耗时包含当前原型逐层解包与重打包的成本。</p>
<p>本轮计时范围为独立模型进程的 Prefill 和固定步数 Decode。样本量适合定位容量与耗时，不足以估计线上尾延迟。原理细节与编译对照见第五轮。</p>
<div class="links"><a href="LONG_CONTEXT_summary.json">第六轮数值与控制组</a><a href="../../scripts/kv_cache_3090/long_context_probe.py">测试实现</a></div></section>
'''
update_overview(docs / "overview.html", 6, section)
