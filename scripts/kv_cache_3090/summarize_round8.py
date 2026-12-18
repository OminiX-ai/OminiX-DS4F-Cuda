"""Validate and publish the four single-card follow-up comparisons."""
import hashlib
import json
import statistics
import sys
from html import escape
from pathlib import Path
from overview_sections import update_overview

raw=Path(sys.argv[1])
docs=Path(__file__).resolve().parents[2]/"docs/kv_cache_3090"
def read(name):
    return json.loads((raw/name).read_text())

capacity,quality,check=map(read,["capacity.json","quality.json","check.json"])
assert [len(capacity[k]) for k in ("timings","capacity")]==[8,12]
assert len(quality["selection"])==108 and len(quality["state"])==60
for r in quality["selection"]+quality["state"]:
    assert r["passed"]==(r["expected"]==r["answer"] and r["eos"])
summary={"sha256":{name:hashlib.sha256((raw/name).read_bytes()).hexdigest() for name in ["capacity.json","quality.json","check.json","observation.json"]},
         "profile":{},"capacity":[],"selection":[],"state":{}}
for row in check["rows"]:
    mode=row["mode"]
    assert row["update_calls"]==288
    op=row["ops"]["aten::cat" if mode=="dynamic" else "aten::index_copy_"]
    assert op["calls"]==576
    timings=[statistics.mean(r["ms"]) for r in capacity["timings"] if r["mode"]==mode]
    assert len(timings)==4
    summary["profile"][mode]=dict(update_calls=row["update_calls"],op=op,ms=statistics.median(timings),trials=timings,
                                 kl=row["kl_vs_dynamic"],top1=row["top1_vs_dynamic"])
for n in [4050,8146]:
    for m in ["explicit","chunk8","chunk4"]:
        rs=[r for r in capacity["capacity"] if r["tokens"]==n and r["mode"]==m]
        assert len(rs)==2 and all(r["batch"]==2 for r in rs)
        # Both repetitions use identical input and weights; count distinct token positions once.
        assert rs[0]["top1_agreement"]==rs[1]["top1_agreement"]
        summary["capacity"].append(dict(tokens=n,mode=m,kv_mib=rs[0]["kv_bytes"]/2**20,
            resident_mib=statistics.mean(r["prefill_alloc_increment"] for r in rs)/2**20,
            peak_gib=max(r["peak_alloc"] for r in rs)/2**30,ms=statistics.mean(statistics.mean(r["ms"]) for r in rs),
            kl=statistics.mean(v for r in rs for positions in r["kl"] for v in positions),
            top1=sum(v for a in rs[0]["top1_agreement"] for v in a)))
for aware in (False,True):
    for mode in ["explicit","snap","h2o","recent","random"]:
        for budget in ([1] if mode=="explicit" else [.25,.5]):
            rs=[r for r in quality["selection"] if (r["aware"],r["mode"],r["fraction"])==(aware,mode,budget)]
            assert sorted(r["case"] for r in rs)==list(range(6))
            summary["selection"].append(dict(aware=aware,mode=mode,fraction=budget,passed=sum(r["passed"] for r in rs),
                retention=statistics.mean(r["evidence_retained"] for r in rs),prefill_ms=statistics.median(r["first_ms"]+r["rest_ms"] for r in rs),
                failures=[(r["case"],r["expected"],r["answer"]) for r in rs if not r["passed"]]))
for mode in ["dynamic","pin","pin+arrival","pin+version","recent+version"]:
    rs=[r for r in quality["state"] if r["mode"]==mode]
    assert sorted(r["case"] for r in rs)==list(range(12))
    for r in rs:
        selected=[e for e in r["events"] if e["field"]==r["events"][0]["field"]]
        latest=max(selected,key=lambda e:e["revision"])["value"]
        assert r["expected"]==("NONE" if latest is None else latest)
    summary["state"][mode]=dict(passed=sum(r["passed"] for r in rs),variants=[sum(r["passed"] for r in rs if r["variant"]==v) for v in range(4)],
                                answers=[r["answer"] for r in sorted(rs,key=lambda r:r["case"])])
obs=read("observation.json")["rows"]
assert len(obs)==24
summary["observation"]=[]
for m in ["snap","h2o"]:
    for aware in [False,True]:
        rs=[r for r in obs if r["mode"]==m and r["aware"]==aware]
        assert sorted(r["case"] for r in rs)==list(range(6))
        assert all(r["passed"]==(r["eos"] and r["answer"]==r["expected"]) for r in rs)
        if aware:
            original={r["case"]:r for r in quality["selection"] if r["mode"]==m and r["aware"] and r["fraction"]==.25}
            assert all(original[r["case"]]["answer"]==r["answer"] and original[r["case"]]["evidence_retained"]==r["retention"] for r in rs)
        summary["observation"].append(dict(mode=m,aware=aware,passed=sum(r["passed"] for r in rs),retention=statistics.mean(r["retention"] for r in rs)))
(docs/"ROUND8_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")

def table(headers,rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th scope="col">'+escape(v)+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table></div>'
p,c,q,s=(summary[k] for k in ["profile","capacity","selection","state"])
prof=table(["模式","缓存内写入算子","8 步合计 GPU ms","独立计时 ms/token"],[[m,"cat" if m=="dynamic" else "index_copy_",f'{r["op"]["self_cuda_us"]/1000:.2f}',f'{r["ms"]:.2f}'] for m,r in p.items()])
capacity_table=table(["每序列 token","缓存","持久 KV MiB","Prefill 后 allocated 增量 MiB","进程峰值 GiB","每批解码一步 ms","平均 KL","top-1 / 8"],[[r["tokens"],r["mode"],f'{r["kv_mib"]:.1f}',f'{r["resident_mib"]:.1f}',f'{r["peak_gib"]:.2f}',f'{r["ms"]:.2f}',f'{r["kl"]:.5f}',r["top1"]] for r in c])
selection_table=table(["首次裁剪","方法","初始预算","正确 / 6","证据 token 保留率","两段前向 ms"],[["含问题" if r["aware"] else "问题前",r["mode"],f'{100*r["fraction"]:.0f}%',r["passed"],f'{100*r["retention"]:.1f}%',f'{r["prefill_ms"]:.1f}'] for r in q])
state_table=table(["策略","旧版本晚到","删除后旧值晚到","重复投递","异字段更新","合计 / 12"],[[m]+r["variants"]+[r["passed"]] for m,r in s.items()])
observation_table=table(["方法","评分 query 所在位置","正确 / 6","证据保留率"],[[r["mode"],"问题结尾" if r["aware"] else "文档结尾",r["passed"],f'{r["retention"]:.1%}'] for r in summary["observation"]])
section=f'''<section id="round8"><h2>第八轮 · 缓存更新成本、双请求容量与状态正确性</h2>
<p>单张 RTX 3090、Qwen3-4B、BF16、SDPA。Torch {capacity["versions"][0]}，Transformers {capacity["versions"][1]}。模型从本地加载，vLLM 停用。以下结果来自四个独立变量对照。</p>
<h3>1 · 动态拼接与静态写入</h3><p>输入 4,050 token 后，用 profiler 标记每层 Cache.update。8 步各有 36 层，共 288 次缓存更新、576 次 K/V 写入算子。表中 self CUDA 是更新范围内指定算子的 GPU 时间。整步计时另做 4 遍，每遍 32 步，汇总每遍均值的中位数。静态缓存容量紧配输入与输出，采用 eager 执行。两路径同一固定续写第 1 和第 8 步的 logits 对照见 JSON。</p>{prof}
<p>静态缓存的指定写入算子总耗时从 12.46 降至 1.63 ms，整步延迟却从 24.73 增至 30.53 ms。当前 eager 路径中，写入节省不足以抵消整步其余开销；本组没有进一步定位其余差值。</p>
<h3>2 · 双请求真实低比特缓存</h3><p>每批两个等长输入，事实位置及值不同。explicit 为显式因果 mask 的 BF16 对照。chunk8/4 将历史按块打包、保存 FP32 scale，尾部保留至多 63 个 BF16 token，attention 时还原。每组执行两遍固定 32 步，每一步同时处理两个请求。allocated 增量包含 query 钩子等仍驻留的张量，峰值为整个进程的 PyTorch 分配峰值。用第 1、8、16、32 步两条序列的下一 token 分布与 BF16 比较，共 8 个位置。</p>{capacity_table}
<p>双请求各 8,146 token 时，INT8 节省约 1.08 GiB 峰值分配，INT4 节省约 1.64 GiB。两者的每批解码一步均慢于同掩码 BF16，INT4 在八个抽查位置有一次首选 token 改变。</p>
<h3>3 · 在问题到达前后选择重要 KV</h3><p>相同 token 序列分成两段，第一次前向分别在文档结尾、问题结尾截止，两种布局均留有助手回答标记在第二段。问题后裁剪路径在第一次前向中已让问题读取完整历史。结果包含这种分段计算效应，因此无法把差异全部归给注意力评分。完整显式 mask 为两种布局各自的基线。初始预算按同一文档长度的 25% 或 50% 取整，Snap 后续增长，H2O 后续继续淘汰。六题含三个相似项目，交替查询文档不同位置的四位编号。证据保留率按首次裁剪后目标数字 token 在各层实际保留的比例取均值。两段耗时含评分、裁剪和前向，排除保留率统计与生成。</p>{selection_table}
<p>补充对照固定 25% 预算和同一前向分段，两组均让问题先读取完整文档，再在问题结尾裁剪。唯一实验变量是选择文档末尾还是问题末尾的 16 个 query 计算重要性。问题末尾组的逐题输出与证据保留率已和主实验交叉核对。</p>{observation_table}
<p>同一分段下，两种原型的证据保留率均从 49.8% 提高到 93.5%，严格答对由 3/6 提高到 6/6。两者在首次裁剪共用同一种评分实现，主要区别发生在后续更新，本组无法区分它们的算法优劣。</p>
<h3>4 · 有限窗口遇到乱序、删除和重复事件</h3><p>复用三轮回放格式。排版页数、资料编号和预算各测四类变化。完整 KV 对照直接读事件；pin 固定开头 96 个位置和最近 160 个；recent 只保留最近 256 个。arrival 回填最后到达的值，version 按项目与字段保留最大修订号，并保留删除标记。新增事件之后有长日志，最终提问才回填状态。匹配最新数字或删除后的 NONE，且正常结束，计为严格通过。表中每个变化类型有三题。</p>{state_table}
<p>按版本回填并固定前缀为 12/12，按到达顺序回填只有 6/12，六道乱序或删除后重放的题全部失败。完整 KV 在删除后又收到旧版本的三题均答错。这里 Harness 显式算出了最新状态，其收益依赖版本号、字段标识和删除语义。</p>
<p>这些结果覆盖单卡、小批量和可评分的合成回放。事件版本规则由测试协议给定。Snap/H2O 为按层聚合的研究原型；生产模型、开放文本任务和并发 SLA 需要独立评估。</p>
<div class="links"><a href="ROUND8_summary.json">汇总数值与失败答案</a><a href="../../scripts/kv_cache_3090/capacity_profile_probe.py">性能与容量实现</a><a href="../../scripts/kv_cache_3090/selection_state_probe.py">选择与状态实现</a></div></section>
'''
update_overview(docs / "overview.html", 8, section)
