"""Summarize the full prefetch sweep and independent threshold confirmations."""
import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

THRESHOLD = 0.10
ARMS = ("resident", "demand", "early")


def p90(values):
    return statistics.quantiles(values, n=10, method="inclusive")[8]


def measure_cell(rows):
    ratios = [r["early"]["wait_ms"] / r["demand"]["wait_ms"] for r in rows]
    result = {"repeats": len(rows), "residual_ratio_p90": p90(ratios),
              "residual_ratio_p50": statistics.median(ratios)}
    for arm in ARMS:
        result[arm] = {key: statistics.median(r[arm][key] for r in rows)
                       for key in rows[0][arm] if key.endswith("_ms")}
    for baseline in ("resident", "demand"):
        delta = [r["early"]["total_ms"] - r[baseline]["total_ms"] for r in rows]
        q1, q2, q3 = statistics.quantiles(delta, n=4, method="inclusive")
        result[f"paired_early_minus_{baseline}_ms"] = [q1, q2, q3]
    return result


def analyze(path):
    raw = json.loads(path.read_text())
    assert raw["payload_removed"]
    grouped = defaultdict(list)
    for row in raw["rows"]:
        for arm in ARMS:
            assert row[arm]["disk_bytes"] == (0 if arm == "resident" else row["tokens"] * 4096)
        grouped[row["tokens"], row["run"], row["phase"], row["window"]].append(row)
    cells = {}
    for (n, run, phase, window), rows in grouped.items():
        assert sorted(r["rep"] for r in rows) == list(range(raw[phase + "_reps"]))
        cells.setdefault((n, run), {}).setdefault(phase, {})[window] = measure_cell(rows)
    history = raw.get("history_tokens", 4096)
    assert len(cells) == (11 if history == 4096 else 4)
    outcomes = []
    for (n, run), phases in sorted(cells.items()):
        scan, confirm = phases["scan"], phases["confirm"]
        assert set(scan) == set(range(raw["target_layer"] + 1))
        passing = [w for w in sorted(scan) if scan[w]["residual_ratio_p90"] <= THRESHOLD]
        eligible = [w for w in passing if w in confirm and confirm[w]["residual_ratio_p90"] <= THRESHOLD]
        outcomes.append(dict(mib=n/256, calls=n//run, layout="contiguous" if run==n else "scattered",
                             first_scan=min(passing, default=None), shortest_confirmed=min(eligible, default=None),
                             lowest_scan_median_total_window=min(scan,key=lambda w:scan[w]["early"]["total_ms"]),
                             scan=scan, confirm=confirm))
    x = [g["mib"] for g in outcomes if g["layout"]=="contiguous" and g["shortest_confirmed"] is not None]
    y = [g["shortest_confirmed"] for g in outcomes if g["layout"]=="contiguous" and g["shortest_confirmed"] is not None]
    fit_summary = None
    if len(y) >= 2 and len(set(y)) >= 2:
        fit = statistics.linear_regression(x,y)
        estimates = [fit.intercept+fit.slope*j for j in x]
        residual_ss = sum((a-b)**2 for a,b in zip(y,estimates))
        fit_summary = dict(slope_layers_per_mib=fit.slope,intercept_layers=fit.intercept,
                           r2=1-residual_ss/sum((j-statistics.mean(y))**2 for j in y),
                           mae_layers=statistics.mean(abs(a-b) for a,b in zip(y,estimates)),
                           min_mib=min(x),max_mib=max(x),points=len(x))
    return dict(model=raw["model"],history_tokens=history,target_layer_index=raw["target_layer"],kv_sha256=raw["kv_sha256"],
                raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),paired_conditions=len(raw["rows"]),
                total_measurements=len(raw["rows"])*3,scan_reps=raw["scan_reps"],confirm_reps=raw["confirm_reps"],
                phase_cells={phase:sum(len(g[phase]) for g in outcomes) for phase in ("scan","confirm")},
                definition="Smallest tested integer lead with inclusive P90(early wait / demand wait) <= 0.10 in both scan and independent confirmation.",
                contiguous_fit=fit_summary,curves=outcomes)


def draw(report, extended, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "kv-window-curve", "font.family": "DejaVu Sans"})
    fig, (left,right) = plt.subplots(2,1,figsize=(8.4,7.8),layout="constrained")
    no_pass_label = "No pass through 35"
    for series, layout, label, style, color in [
        (report,"contiguous","4K history, contiguous","o-","#00745c"),
        (report,"scattered","4K history, serial 4 KiB reads","s--","#b25a15"),
        (extended,"contiguous","8K history, contiguous","D-.","#5d529b"),
    ]:
        group = [g for g in series["curves"] if g["layout"]==layout]
        valid = [g for g in group if g["shortest_confirmed"] is not None]
        left.plot([g["mib"] for g in valid],[g["shortest_confirmed"] for g in valid],style,color=color,label=label)
        for g in group:
            if g["shortest_confirmed"] is None:
                left.scatter(g["mib"],35,marker="x",color=color,s=65,label=no_pass_label)
                no_pass_label = "_nolegend_"
    left.set_xscale("log",base=2)
    ticks=[0.25,0.5,1,2,4,8,12,16,24,32]
    left.xaxis.set_major_locator(FixedLocator(ticks))
    left.xaxis.set_major_formatter(FuncFormatter(lambda value,pos:f"{value:g}"))
    left.set(xlabel="KV fetched per step (MiB, log scale)",ylabel="Shortest confirmed lead (layers)",ylim=(-1,40),
             title="Minimum lead to hide 90% of on-demand waiting at P90")
    for layout, size, color in [("contiguous",1,"#00745c"),("contiguous",4,"#3058a0"),
                                ("contiguous",16,"#874c87"),("scattered",1,"#b25a15")]:
        g=next(g for g in report["curves"] if g["layout"]==layout and g["mib"]==size)
        w=sorted(g["scan"])
        right.plot(w,[100*g["scan"][k]["residual_ratio_p90"] for k in w],
                   label=f"{size} MiB, {layout}",color=color,ls="--" if layout=="scattered" else "-")
    right.axhline(10,color="#424242",ls=":",label="10% threshold")
    right.set(xlabel="Lead before target attention (real predecessor layers)",ylabel="Remaining wait / demand wait (%)",
              title="P90 residual waiting across the full integer-window scan",xlim=(0,35),ylim=(0,None))
    for axis in (left,right):
        axis.grid(axis="y",alpha=0.22)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=7,integer=True))
        axis.legend(frameon=False,fontsize=9)
    fig.savefig(output,metadata={"Date":None})
    plt.close(fig)


def publish(report, extended, docs):
    from base64 import b64encode
    from html import escape

    def rows(headers, data):
        def tr(items, tag):
            return "<tr>" + "".join(f"<{tag}>{escape(str(i))}</{tag}>" for i in items) + "</tr>"
        return ("<div class=\"table-wrap\"><table><thead>" + tr(headers, "th") + "</thead><tbody>" +
                "".join(tr(items, "td") for items in data) + "</tbody></table></div>")

    curves, latency, fastest = [], [], []
    for series in (report, extended):
        for g in sorted(series["curves"], key=lambda v: (v["layout"], v["mib"])):
            w = g["shortest_confirmed"]
            observed = w if w is not None else max(g["confirm"])
            cell = g["confirm"][observed]
            label = f'{g["mib"]:g} MiB'
            history = f'{series["history_tokens"]:,}'
            scope = "连续" if g["calls"] == 1 else f'{g["calls"]} 次小读'
            status = str(w) if w is not None else f"未达标（列 {observed} 层）"
            curves.append([history,label,scope,status,f'{cell["early"]["window_ms"]:.2f}',
                           f'{cell["demand"]["wait_ms"]:.3f}',f'{cell["early"]["wait_ms"]:.3f}',
                           f'{cell["residual_ratio_p90"]:.1%}'])
            speed_window = g["lowest_scan_median_total_window"]
            speed_cell = g["scan"][speed_window]
            holdout = g["confirm"].get(speed_window)
            fastest.append([history,label,scope,speed_window,f'{speed_cell["early"]["total_ms"]:.3f}',
                            f'{holdout["early"]["total_ms"]:.3f}' if holdout is not None else "未复测该层"])
            latency.append([history,label,scope,observed,
                            *[f'{cell[arm]["total_ms"]:.3f}' for arm in ARMS],
                            f'{cell["paired_early_minus_resident_ms"][1]:+.3f}'])
    fit = report["contiguous_fit"]
    allruns = sum(s["total_measurements"] for s in (report,extended))
    nconfirm = sum(s["phase_cells"]["confirm"] for s in (report,extended))
    def profile(series, layout):
        points = sorted((g for g in series["curves"] if g["layout"]==layout),key=lambda g:g["mib"])
        return "，".join(f'{g["mib"]:g} MiB → ' + (f'{g["shortest_confirmed"]} 层'
                         if g["shortest_confirmed"] is not None else "未达标") for g in points)
    fig = (docs/"nvme_window_curve.svg").read_bytes()
    image = '<img style="display:block;width:100%;max-width:800px;height:auto" alt="每步从 SSD 取回的 KV 量与最短达标层数，以及各层数对应的剩余等待比例。数值详见下表。" src="data:image/svg+xml;base64,' + b64encode(fig).decode() + '">'
    html = f'''<article class="study" id="nvme-window-curve"><h3>KV 缺页量与最短提前窗口</h3>
<p class="finding">4,096-token 历史、连续读取的实测边界为 {profile(report,"contiguous")}。层数从提交读请求起计，到目标 attention 使用数据为止。</p>
<details class="data"><summary>关系曲线、确认数据与显存对照</summary><div class="study-body">
<figure>{image}<figcaption>上图为两阶段都达标的最短层数，交叉标记表示测量上限处仍无确认点。线段连接实测点。下图为 4K 历史全扫描，纵轴是同一轮提前组等待除以按需组等待的 P90。<a href="nvme_window_curve.svg">单独打开矢量图</a></figcaption></figure>
<h3>怎样定义“最佳”</h3><p>每轮配对计算剩余等待比例 r = 提前组在目标层的等待 / 按需组在目标层的等待。全扫描和独立复测都满足 P90(r) ≤ 10% 时，取最短整数层数。在该目标下，可以尽量晚地保留或调入 KV，同时遮住大部分等待。驻留显存的对照组用于核对总时延和结果。P90 用组内线性插值估计。</p>
<h3>测试方法</h3><p>RTX 3090 24 GiB，Qwen3-4B BF16，Intel 670p 系统 NVMe，ext4 普通文件与 O_DIRECT。目标从上轮的层索引 17 移至索引 35。三路均从层 0 开始重放全部 35 个前序层，输入、选块和运算量在配对内固定。只在目标之前 W 层时提交提前读取；按需组到达目标层再提交；显存对照预置相同 KV。各路在相同层边界同步。计时包含前序层重放、等数据、目标 Q 投影和 attention。此前缀重放沿用真实权重、预计算的前序 K/V 和末位置输入，不包含整模型 prefill、前序层 K/V 新增写入或全步生成。</p>
<p>主组 4,096-token 历史，8 档连续读取与 3 档分散读取。扩展组 8,192-token 历史，测 16、20、24、32 MiB 连续读取。同为 16 MiB 的两行用于观察历史加长后的变化，拟合时分组处理。每份 KV 单层每 token 4 KiB。连续组一次发起直接读；分散组按原位置排序，逐页串行读，然后经页锁定主存和独立 CUDA stream 搬到 GPU。地址已知，所有选中块都需要读盘。</p>
<p>两个上下文长度分开运行。各自对 0–35 的每个整数窗口进行扫描，合计 540 个条件，每条件 1 次预热、9 次正式重复。围绕首次过线处另取前 3 至后 5 层（限于可测边界），未过线时复测上限附近，共 {nconfirm} 个条件，各预热 1 次，正式测 21 次。两阶段分别以 811、817 随机打乱条件、路径和分散地址。总计 {allruns:,} 路正式计时。每组三路均检查缺页字节数和输出逐元素一致。</p>
<h3>各读取量最短达标窗口</h3><p>窗口、按需等待、提前等待均为确认组 P50，单位 ms。最后一列为逐对剩余等待比例的 P90。未达标的行列出已确认区域最远窗口的观测值。</p>'''
    html += rows(["历史 token","缺页量","读法","最短窗口 / 层","实际窗口 ms","按需等待 ms","提前等待 ms","剩余等待 P90"],curves)
    html += f'''<p>4K 历史、4 KiB 串行分散读取的边界为 {profile(report,"scattered")}。8K 历史的连续读取为 {profile(extended,"contiguous")}。同样的数据量也需要同时考虑 I/O 次数与每个前序层实际提供的毫秒数。</p>'''
    bridge = []
    for series in (report, extended):
        item = next(g for g in series["curves"] if g["mib"] == 16 and g["layout"] == "contiguous")
        w = item["shortest_confirmed"]
        if w is not None:
            c = item["confirm"][w]
            bridge.append(f'{series["history_tokens"]:,}-token 历史为 {w} 层，按需等待 {c["demand"]["wait_ms"]:.2f} ms，提前窗口 {c["early"]["window_ms"]:.2f} ms')
    html += "<p>16 MiB 衔接点：" + "；".join(bridge) + "。两组分时运行，取数时间也发生变化，层数差异无法单独归因于上下文长度。</p>"
    if fit:
        html += f'''<p>仅对 4K 历史的 {fit["points"]} 个连续读取达标点作等权最小二乘描述，窗口（层）≈ {fit["slope_layers_per_mib"]:.2f} × 缺页量（MiB）{fit["intercept_layers"]:+.2f}，样本内 R² 为 {fit["r2"]:.3f}，平均绝对误差 {fit["mae_layers"]:.2f} 层。适用的实测区间为 {fit["min_mib"]:g}–{fit["max_mib"]:g} MiB，实际选窗以复测表中的整数为准。</p>'''
    html += '<h3>相同工作量下的总耗时</h3><p>同一窗口的三路墙钟 P50，单位 ms。最后一列是逐轮相减后的中位数。达到等待目标时仍可能留下调度、复制竞争与同步开销。</p>'
    html += rows(["历史 token","缺页量","读法","比较窗口 / 层","显存总计","按需总计","提前总计","提前减显存"],latency)
    html += "<details><summary>如果目标是总耗时最短，扫描观测到哪些窗口？</summary><p>取全扫描 36 个窗口中提前组总耗时 P50 最小者，每格 9 次。只对边界附近进行独立确认，故这些极小值比最短达标窗口更易受随机波动影响。中间窗口还带有一次真实的主流同步切分，而 0 和 35 层把这一同步移到了端点；这也可能影响最低耗时所在的位置。在同平台使用时，应再以业务请求的总时延验证。</p>"
    html += rows(["历史 token","缺页量","读法","最低总耗时窗口 / 层","扫描 P50 ms","同层确认 P50 ms"],fastest) + "</details>"
    html += '''<p>本曲线量化“已知缺页地址时，当前硬件需要多少准备时间”。工作线程发起 I/O，GPU 上重放单请求稠密层。实际引擎的选块何时可用、缓存命中率、I/O 队列深度、同时预取的多层容量、并发吞吐和生产 P99 均未在本轮测量。层数不能直接搬到 MiniMax-M4 或 16 卡 DeepSeek。复现时分别在 NVMe 上两个空目录执行 <code>python /path/to/nvme_window_curve.py --model /path/to/Qwen3-4B --repeats 21</code>；扩展组设置环境变量 <code>KV_CURVE_CONTEXT=8192</code>。原始数据在 <code>results/kv_window_curve_20261208/</code>。运行脚本、原始计时与环境快照已校验 SHA256，存于工作区仓库外的 experiment-backups/kv-window-curve-20261208/。两次 GPU 进程均已退出，NVMe 测试文件和远端专属目录已删除，测试前后的监听端口一致，原有 GPU 进程保留。</p>
<div class="links"><a href="NVME_WINDOW_CURVE_summary.json">全部窗口、等待比例与配对差值</a><a href="../../scripts/kv_cache_3090/nvme_window_curve.py">GPU 实验</a><a href="../../scripts/kv_cache_3090/summarize_window_curve.py">统计与制图实现</a></div></div></details></article>'''
    path=docs/"overview.html"
    page=path.read_text()
    begin="<!-- nvme-window-curve -->"
    end="<!-- /nvme-window-curve -->"
    content=begin+"\n"+html+"\n"+end+"\n"
    if begin in page:
        left,remainder=page.split(begin)
        _,right=remainder.split(end)
        page=left+content.rstrip("\n")+right
    else:
        i=page.index('<a class="back"',page.index('<article class="study" id="nvme-prefetch">'))
        page=page[:i]+content+page[i:]
    if 'id="round11"' not in page:
        i=page.index('</div></section>',page.index('<div class="entry" id="round10">'))
        page=page[:i]+'<div class="entry" id="round11"><h3>第11轮 · 最短预取窗口</h3><div class="links"><a href="#nvme-window-curve">KV 量与最短窗口曲线</a></div></div>\n'+page[i:]
    page=page.replace("上十轮 KV Cache","上十一轮 KV Cache").replace("· 十轮实测","· 十一轮实测")
    page=page.replace("沿用第十轮相同的 4,096-token 输入和目标层","沿用第九轮相同的 4,096-token 输入和目标层")
    path.write_text(page)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("raw",type=Path)
    parser.add_argument("extended_raw",type=Path)
    parser.add_argument("docs",type=Path)
    args=parser.parse_args()
    report=analyze(args.raw)
    extended=analyze(args.extended_raw)
    (args.docs/"NVME_WINDOW_CURVE_summary.json").write_text(json.dumps({"primary":report,"extended":extended},indent=2)+"\n")
    draw(report,extended,args.docs/"nvme_window_curve.svg")
    publish(report,extended,args.docs)
