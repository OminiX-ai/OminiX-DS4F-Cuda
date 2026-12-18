"""Static snapshots for arena, keyed to one campaign and its own raw records."""
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
import time
from datetime import datetime

import report

CAMPAIGN = "arena-gpu1-20261218"
H = html.escape
def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def page(root):
    d = report.collect(root)
    s = d["state"]
    assert s["campaign"] == CAMPAIGN
    phase = H(s["phase"])
    now = H(s.get("current",{}).get("id") or s.get("current",{}).get("reason",""))
    last = d.get("latest") or {}
    ts = max(s.get("updated",s["start"]),last.get("ts",0))
    stamp = datetime.fromtimestamp(ts,report.CST).strftime("%Y-%m-%d %H:%M:%S")
    proofs, rows, errors = [],[],[]
    arms = {}
    samples = []
    trials = []
    reference=next((r for r in d["runs"] if r["key"].startswith("p1-b1-seed-") and r["ok"]),None)
    ref=report.read(root/reference["key"]/"result.json",{}) if reference else {}
    trial_names={"ipc":"PCIe IPC 归约","read":"NCCL P2P Read","prefill":"4096 分块","packed":"门控预打包","dspark":"DSpark 3"}
    audits = set()
    b = root.parent.parent
    for left,right,example,pos,x,y in d["mismatches"]:
        errors.append(f"<li>{H(left)} 与 {H(right)} · {H(example)} 第 {pos} 个输出 token 首次分歧，ID 为 {H(str(x))} 和 {H(str(y))}。</li>")
    def order(run):
        nr=run["key"].rsplit("-",1)[-1]
        return int(nr) if nr.isdigit() else 0
    for r in sorted(d["runs"], key=order):
        key=r["key"]
        if not re.fullmatch(r"p1-[a-z0-9-]+",key):
            continue
        label = key.split("-")[1].upper()
        pf=r["proof"]
        flags=pf.get("flags",{})
        dl=pf.get("delta",{})
        ok=r["ok"]
        state="通过" if ok else "未通过" if r["ended"] else "执行中"
        hits=pf.get("prefix",[])
        hits=hits[1].get("cached") if len(hits)>1 else None
        checks = report.read(b/"verified"/(key+".json"),{}) if b.name==CAMPAIGN else {}
        if checks.get("key")==key and checks.get("sha256")==hashlib.sha256((root/key/"result.json").read_bytes()).hexdigest():
            audits.add(key)
        if label=="PROBE" and r["ended"] and ok and ref:
            run=report.read(root/key/"result.json",{})
            cmp=report.compare_checks(ref,run)
            good=cmp["complete"] and cmp["inputs"]==cmp["outputs"]==5
            audited=key in audits and "quick_eligible" in checks
            if not good:
                state="输出不一致"
                errors.append(f"<li>{key} 与 B1 的 5 例贪心输出中仅 {cmp['outputs']} 例一致，排除该候选，吞吐仅供诊断。</li>")
                if audited:
                    for case,n,left,right in checks["mismatches"]:
                        errors.append(f"<li>{key} · {H(case)} 第 {n} 个 token 首次分歧，B1 为 {H(str(left))}，本轮为 {H(str(right))}。</li>")
            elif not audited:
                state="待复算"
            else:
                state="可复验" if checks["quick_eligible"] else "未入选"
            for via in ("http","oasp"):
                for m in r[via]:
                    verdict=state
                    if good and audited:
                        item=next(t for t in checks["measurements"] if t["via"]==via and t["cell"]==[m["length"],m["concurrency"]])
                        verdict=f"{item['change_pct']:+.2f}% · {state}"
                    cols=[key.split("-")[-1],trial_names.get(key.split("-")[2],key),via.upper(),
                          f"{m['length']} / {m['concurrency']}",f"{cmp['outputs']}/5",fmt(m["tok_s"]),
                          fmt(m["ttft_ms"]["p95"]),fmt(m["e2e_ms"]["p95"]),verdict]
                    trials.append("<tr>"+"".join(f"<td>{H(str(v))}</td>" for v in cols)+"</tr>")
        if r["ended"] and not ok and not r["err"]:
            message="本轮不完整，排除该轮。"
            if b.name==CAMPAIGN:
                client=b/"c0/records"/(key+"-oasp")/"requests.jsonl"
                if client.exists():
                    failed=[]
                    for line in client.read_text().splitlines():
                        x=json.loads(line)
                        if not x.get("ok"):
                            cause="握手超时" if "timed out while waiting for handshake response" in x.get("error","") else "请求未成功"
                            failed.append(f"{int(x['length'])} 输入 / 并发 {int(x['concurrency'])}，索引 {int(x['index'])}，{cause}")
                    if failed:
                        message+=" C0 OASP 记录显示 " + "、".join(failed[:4]) + "。"
            errors.append(f"<li>{key} · {H(message)}</li>")
        obs = r["activity"] or {}
        stats = report.read(root.parent/"graphs"/(key+".json"),{}) if b.name==CAMPAIGN else {}
        if stats.get("id")==key:
            c=stats["counts"]
            def graph_count(stage):
                good=c.get(stage+"_True",0)
                total=good+c.get(stage+"_False",0)+c.get(stage+"_unknown",0)
                return f"{good}/{total}" if total else "—"
            samples.append(f"<tr><td>{key}</td><td>{graph_count('Prefill')}</td><td>{graph_count('Decode')}</td></tr>")
        values=[dl.get(x) for x in ("spec_verify_calls_total","prefill_cuda_graph","decode_cuda_graph")]
        proofs.append("<tr><td>"+key+"</td><td>"+state+"</td><td>"+str(r["ids"] if r["ids"] is not None else "—")+
                    "/5</td><td>"+str(r["passed"] if r["cases"] else "—")+"/12</td>"+
                    "".join("<td>"+("—" if v is None else str(int(v)))+"</td>" for v in values+[hits])+
                    f"<td>{obs.get('samples',0) if label in ('B0','B1','PROBE') else '—'}</td><td>{'通过' if key in audits else '—'}</td></tr>")
        if r["err"]:
            errors.append(f"<li>{key} · {H(r['err'])}</li>")
        if label not in ("B0","B1") or not ok:
            continue
        arms[label]=r
        for route in ("http","oasp"):
            for m in r[route]:
                cols=[label,route.upper(),f"{m['length']} / {m['concurrency']}",f"{m['ok']}/{m['sent']}",m['peak_inflight'],
                      fmt(m['tok_s']),fmt(m['ttft_ms']['p95']),fmt(m['tpot_ms']['p95']),fmt(m['e2e_ms']['p95']),fmt(m['goodput'])]
                rows.append("<tr>"+"".join(f"<td>{c}</td>" for c in cols)+"</tr>")
    msg="两组快测尚未全部通过。暂不计算性能差异。"
    if len(arms)==2:
        pair=d["comparisons"][-1]
        cells=d["matched"]
        v=all(r.get("activity") and r["activity"]["samples"] and not r["activity"]["foreign"] and
              r["proof"]["flags"].get("random_seed")==1214 and all(r["proof"]["verified"].values())
              for r in arms.values())
        msg=f"5 例贪心对照中，输入一致 {pair['inputs']}/5，输出逐 token 一致 {pair['outputs']}/5。"
        if (v and not d["mismatches"] and b.name==CAMPAIGN and
            all(r["key"] in audits for r in arms.values()) and
            any(k.startswith("p1-t1-seed-") for k in audits) and len(cells)==4 and all(x["pct"] is not None for x in cells)):
            msg+=" B1 相对 B0 的单轮吞吐差异为 "+"，".join(f"{x['via'].upper()} {x['cell'][0]}/C{x['cell'][1]} {x['pct']:+.2f}%" for x in cells)+"。需正式配对复验。"
        else:
            msg+=" 尚未通过全部可比性检查，保留单项实测。"
    def table(title,headers,items):
        if not items:
            return "<h2>"+title+"</h2><p>等待有效记录。</p>"
        return "<h2>"+title+"</h2><div><table><thead><tr>"+"".join("<th>"+i+"</th>" for i in headers.split("|"))+"</tr></thead><tbody>"+"".join(items)+"</tbody></table></div>"
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DS4F 1214 · arena-gpu1 八卡快测</title>
<style>body{{max-width:1160px;margin:40px auto;padding:0 18px;color:#172e43;background:#f6f8fc;font:16px/1.65 system-ui}}header{{padding:24px;background:#12324a;color:white;border-radius:14px}}h1{{font-size:clamp(21px,4vw,30px);margin:8px 0}}h2{{font-size:20px;margin:25px 0 9px}}b{{color:#0b7668}}small{{color:#c1e7f5}}div{{overflow-x:auto;border-radius:11px}}table{{width:100%;border-collapse:collapse;background:white;white-space:nowrap;font-size:14px;text-align:right;font-variant-numeric:tabular-nums}}th,td{{padding:10px;border-bottom:1px solid #e4ebf1}}th{{color:#325270;background:#e1ebf7}}td:first-child,th:first-child{{text-align:left}}li{{overflow-wrap:anywhere}}section{{margin-top:14px;border-left:4px solid #138575;padding:12px;background:#e4f4ee}}</style>
<header><small>ARENA-GPU1　/　RTX PRO 6000 Blackwell Max-Q × 8　/　上海时间 {stamp}</small>
<h1>DeepSeek-V4.1-Flash-1214 · 八卡快测</h1>{phase}　{now}　·　当前机器已尝试 {s['epoch']-s['prior_epoch']} 次</header>
<section>{msg}</section>
<p><b>B0</b> 纯上游 SGLang 9b0ad089　 <b>B1</b> OminiX sglang-opt，b631e8e5 含工作区改动。两组使用同一台 GPU-1、同一份已校验的权重 1589eba、PyTorch 2.15.0+cu134、FlashInfer 0.7.6.post1、Triton 3.9.0。固定种子 1214，TP8 / EP8，DSpark 块长 5，预填充 breakable 图上限 8192，解码 full 图上限 128，启用 Radix 前缀缓存。</p>
<p>T1 只检查功能。B0 和 B1 均要求网关使用同一份锁定的 Rust Release 二进制。两组串行运行，GPU 0–7 须全部独占。单轮快测不能证明全局最优。</p>
{table("基线结果","基线|路径|输入 / 并发|成功 / 实发|实测并发|输出 tok/s|TTFT P95 ms|TPOT P95 ms|端到端 P95 ms|达标请求/s",rows)}
<p>每格预热 2 次，计时 16 次，每次最多输出 128 token。吞吐按成功请求输出 token 总数除以首发至末次结束的秒数计算。首 token ≤ 500 ms 且端到端 ≤ 3000 ms 计入达标吞吐。HTTP 在 GPU 机直测，OASP 从 Agent 跨机发起。OASP 事件缺少逐块累计 token 数，TPOT 留空。P95 使用线性插值，输入单位为 token。</p>
{table("B2 单项快测 · 对照 B1","轮次|变更|路径|输入 / 并发|贪心一致|输出 tok/s|TTFT P95 ms|端到端 P95 ms|差异与判定",trials)}
<p>probe 表示只调整一项的候选轮次。输出不一致时保留实测，禁止据此报告优化收益。离线复算通过只代表记录可复现。可复验要求贪心输出一致、负载对齐、抽查未发现图回退且 8192 输入并发 16 的 OASP 吞吐高于 B1。进入默认路径前还需正式配对及复验。</p>
{table("运行与优化生效证据","轮次|结果|编码|Agent|投机验证次数|预填充图次数|解码图次数|重复前缀命中 token|压测阶段采样|离线复算",proofs)}
<p>p1 为第一阶段，T1 为功能检查，seed 表示固定种子，末尾数字为全局尝试编号。第一轮从 11 继续编号，前 10 轮不纳入本机测量。计数器为单轮增量，含探针和预热。压测阶段每约 5 秒记录八卡归属。离线复算需在持久盘或 Mac 核对数据摘要、工具回执、实际并发和逐请求计时，破折号表示无数据。</p>
{table("引擎日志抽查","轮次|预填充图命中 / 记录|解码图命中 / 记录",samples) if samples else ""}
{"<p>仅统计 TP0 记录的批次，包含预热和探针。日志不会逐步记录解码，分母为日志样本量，不能推断所有请求的命中率。</p>" if samples else ""}
<h2>异常与验收范围</h2><ul>{''.join(errors) or '<li>当前已保存的测试记录中无已知失败。</li>'}</ul>
<p>初始导入缺少 orjson，已在 B1 隔离环境补齐。SM120 融合 MoE 自动选用镜像内预编译模块。容器未获 NUMA 内存策略权限。八卡 PCIe 环境不支持上游原生自定义归约，使用 NCCL。未完成正式配对和独立验收。</p>
<footer>{CAMPAIGN} · L0 运行快照 · 数据源为该轮 plan.json、result.json、gpu.jsonl 及已同步的复算和采样记录</footer></html>"""


def write(root, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp=dest.with_name(f".arena-{os.getpid()}.tmp")
    tmp.write_text(page(root))
    tmp.replace(dest)


if __name__=="__main__":
    root=report.ROOT.parent/".phase1"/"campaigns"/CAMPAIGN/"g1"/"records"
    while True:
        write(root,report.OUT/"index.html")
        if sys.argv[1:]!=["watch"] or json.loads((root/"plan.json").read_text())["phase"] in ("DONE","BLOCKED","REVIEW","NO_GAIN","PAUSED"):
            break
        time.sleep(30)

