"""Regenerate the seventh-round section from checksummed raw measurements."""
import hashlib
import json
import statistics
import sys
from html import escape
from pathlib import Path
from overview_sections import update_overview

raw = Path(sys.argv[1])
docs = Path(__file__).resolve().parents[2] / "docs/kv_cache_3090"
decode = json.loads((raw/"decode.json").read_text())
state = json.loads((raw/"state.json").read_text())["rows"]
assert set(decode["checks"])=={"4","8"}
assert len(decode["runs"])==12 and len(decode["qa"])==18 and len(state)==54
summary={"source_sha256":{f:hashlib.sha256((raw/f).read_bytes()).hexdigest() for f in ("decode.json","state.json","state_late.json","positions.json")},
         "decode":{}, "state":{}, "checks": decode["checks"]}
for mode in ("dynamic","explicit","int8","chunk8","int4","chunk4"):
    runs=sorted((r for r in decode["runs"] if r["mode"]==mode),key=lambda r:r["repeat"])
    assert [r["repeat"] for r in runs]==[0,1] and all(len(r["steps_ms"])==512 and r["input"]==4050 for r in runs)
    qs=[r for r in decode["qa"] if r["mode"]==mode]
    assert sorted(r["position"] for r in qs)==[0,.5,1]
    assert all(not r["pass"] or r["expected"]==r["answer"] for r in qs)
    summary["decode"][mode]={"ms_first128":[statistics.mean(r["steps_ms"][:128]) for r in runs],
                            "ms_last128":[statistics.mean(r["steps_ms"][-128:]) for r in runs],
                            "ms_all512":[statistics.mean(r["steps_ms"]) for r in runs],
                            "cache_end_mib":runs[0]["bytes"]["512"]/2**20,
                            "peak_gib":max(r["peak"] for r in runs)/2**30,
                            "qa_pass":sum(r["pass"] for r in qs)}
late_rows=json.loads((raw/"state_late.json").read_text())["rows"]
positions=json.loads((raw/"positions.json").read_text())
assert len(late_rows)==54 and len(positions)==18
assert all(lo>=96 and hi<r["length"]-256 for r in positions if r["late"] for lo,hi in r["spans"][1:])
summary["event_positions"]=positions
summary["late_state"]={}
for group,state in [("state",state),("late_state",late_rows)]:
    for mode in ("dynamic","dynamic+state","recent","pin96","recent+state","pin96+state"):
        rs=sorted((r for r in state if r["mode"]==mode),key=lambda r:r["case"])
        assert [r["case"] for r in rs]==list(range(9))
        assert all(r["pass"]==(r["expected"]==r["answer"] and r["answer_tokens"]<24) for r in rs)
        summary[group][mode]={"correct":sum(r["pass"] for r in rs),
                              "median_replay_ms":statistics.median(r["ms"] for r in rs),
                              "variants":[sum(r["pass"] for r in rs if r["variant"]==v) for v in range(3)],
                              "input_range":[min(r["input_tokens"] for r in rs),max(r["input_tokens"] for r in rs)],
                              "cache_end_mib":statistics.median(r["final_cache_bytes"] for r in rs)/2**20,
                              "outputs":[r["answer"] for r in rs],"expected":[r["expected"] for r in rs]}
(docs/"ROUND7_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")

def table(headers, rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th scope="col">'+escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def pair(values):
    return ' / '.join(f'{v:.2f}' for v in values)
labels={"dynamic+state":"完整 KV＋状态回填","dynamic":"DynamicCache","explicit":"完整 KV＋显式 mask","int8":"INT8 全历史打包","chunk8":"INT8 分块追加","int4":"INT4 全历史打包","chunk4":"INT4 分块追加","recent":"近期 256","pin96":"开头 96＋近期 160","recent+state":"近期 256＋状态回填","pin96+state":"开头 96＋近期 160＋状态回填"}
d=summary["decode"]
s=summary["state"]
performance=table(["方法","前 128 步 ms/token","末 128 步 ms/token","全部 512 步 ms/token","末尾 KV MiB","峰值 GiB","检索题"],[[labels[m],pair(r["ms_first128"]),pair(r["ms_last128"]),pair(r["ms_all512"]),f'{r["cache_end_mib"]:.1f}',f'{r["peak_gib"]:.2f}',f'{r["qa_pass"]}/3'] for m,r in d.items()])
quality=table(["方法","仅他项目变化","本项目更新","两项目更新","总正确数","输入 token 范围","最终 KV 中位数 MiB"],[[labels[m]]+[str(i)+'/3' for i in r["variants"]]+[str(r["correct"])+'/9','–'.join(str(v) for v in r['input_range']),f'{r["cache_end_mib"]:.1f}'] for m,r in s.items()])
def mean_time(m):
    return statistics.mean(d[m]["ms_all512"])
late=summary["late_state"]
late_quality=table(["方法","仅他项目变化","本项目更新","两项目更新","总正确数"],[[labels[m]]+[str(i)+'/3' for i in r["variants"]]+[str(r["correct"])+'/9'] for m,r in late.items()])
section=f'''<section id="round7"><h2>第七轮 · 512 步解码与多轮状态保留</h2>
<p>RTX 3090，Qwen3-4B BF16，单请求，Torch {escape(decode["torch"])}，Transformers {escape(decode["transformers"])}。vLLM 停用。模型在 Transformers 中执行，各路径均使用上一轮相同的 query 钩子。</p>
<h3>写入量化缓存的成本</h3><p>固定输入 4,050 token 后喂入相同的 512 个已知 token。每种方法先预热，随后随机排序跑两次。下表依次列出两次的同步前向耗时均值，前、末 128 步取自同一轨迹，可观察缓存增长时每步延迟的变化。Prefill 和 tokenizer 耗时排除在这两列之外。</p>
<p>全历史打包每层、每步把旧 KV 解量化后再次量化。分块原型保留不足 64 个 token 的 BF16 尾部，满块后打包一次，之后只读。首次 Prefill 的完整块合并存储。注意力仍逐层解量化全部旧块并拼到一起。显存统计包含量化 scale，分块缓存和全历史原型的元数据布局有差异。对照检查覆盖两个位宽的第 127、128、137 个位置，K 和 V 均与独立分块重建值逐位一致。</p>
{performance}
<p>按两次 512 步均值计算，从全历史打包改为分块追加，INT8 从 {mean_time("int8"):.2f} 到 {mean_time("chunk8"):.2f} ms/token，INT4 从 {mean_time("int4"):.2f} 到 {mean_time("chunk4"):.2f} ms/token。原生动态缓存为 {mean_time("dynamic"):.2f} ms/token。此对照同时改变了写入方式、临时拼接和尾部精度。检索题另做自由生成，三个事实位置各一题。</p>
<h3>多轮工具结果中哪些状态值得保留</h3><p>重放相同的三轮聊天记录，前两轮的助手回复固定为 OK。用户提供结构化事件，随后是一段长审计日志，最后追问排版页数、资料来源编号或财务预算。每个字段各有三种更新情况。缓存每次接收最多 128 个 token。近期缓存只保留最后 256 个位置；固定前缀方法将同样的预算分给最早 96 个位置与最近 160 个位置。</p>
<p>Harness 从实际输入事件按「项目、字段」保存最后一次写入的值，在最终提问前回填所有项目的当前记录。预期答案由测试夹具独立计算。回填增加了输入 token，依赖工具返回可解析的字段及可靠的事件顺序。该组测量任务成功率，未测系统端到端吞吐。</p>
<h3>更新在历史开头</h3>{quality}
<p>完整 KV 严格通过 {s["dynamic"]["correct"]}/9，近期窗口 {s["recent"]["correct"]}/9，加入状态回填后 {s["recent+state"]["correct"]}/9。只输出预期数字并正常结束才计为成功。这九题测量字段检索与更新，正式报告撰写、开放文本摘要及多 Agent 工具执行仍需独立验收。</p>
<h3>把更新移到两个保留区域之间</h3><p>在更新之前再插入 64 条中性日志，保留更新后的原长日志。逐一核对 tokenizer 偏移，九个样例中的更新均落在第 96 个 token 之后，提问时距离末尾超过 256 个 token。其余生成与评分条件相同。新增文字也改变了输入长度。</p>{late_quality}
<p>固定前缀由首组 {s["pin96"]["correct"]}/9 变为 {late["pin96"]["correct"]}/9，固定前缀并回填最新记录得到 {late["pin96+state"]["correct"]}/9。两组使用相同九个题目，不能当作 18 个独立任务。</p>
<div class="links"><a href="ROUND7_summary.json">数值与逐题答案</a><a href="../../scripts/kv_cache_3090/long_decode_probe.py">长解码实现</a><a href="../../scripts/kv_cache_3090/agent_state_probe.py">多轮回放实现</a></div></section>
'''
update_overview(docs / "overview.html", 7, section)
