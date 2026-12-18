#!/usr/bin/env python3
"""Validate raw probe data and append a reproducible fifth-round HTML section."""
import argparse,json,statistics,hashlib,html,re
from pathlib import Path
from overview_sections import update_overview
from collections import defaultdict
p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--docs',required=True);a=p.parse_args()
root=Path(a.results);docs=Path(a.docs);raw=json.loads((root/'formal.json').read_text());comp=json.loads((root/'compile.json').read_text()) if (root/'compile.json').exists() else {}
assert not raw.get('fatal') and not raw['errors'],raw.get('fatal',raw['errors'])
perf=[r for r in raw['rows'] if r['kind']=='performance'];qa=[r for r in raw['rows'] if r['kind']=='qa'];stream=[r for r in raw['rows'] if r['kind']=='stream_qa']
assert len(perf)==100 and len(qa)==114 and len(stream)==18,(len(perf),len(qa),len(stream))
control=json.loads((root/'controls.json').read_text())
assert all(r['max_logprob_diff']==0 for r in control['controls'] if r['reference']=='explicit')
multi=json.loads((root/'multiturn.json').read_text())
assert len(multi['rows'])==9
for r in raw['rows']:
    assert r['cache_bytes_after_prefill']>0 and r['prefill_ms']>0 and r['tpot_ms']>=0
    if r['kind']!='performance':assert r['passed']==(r['answer']==r['expected'] and r['eos'])
    else:assert r['steps']==32
summary={'raw_sha256':hashlib.sha256((root/'formal.json').read_bytes()).hexdigest(),'compile_sha256':hashlib.sha256((root/'compile.json').read_bytes()).hexdigest() if comp else None,'environment':{k:raw[k] for k in ['gpu','torch','transformers','config_sha256','tokenizer_sha256','script_sha256']},'counts':{'performance':len(perf),'qa':len(qa),'stream_qa':len(stream)},'controls':raw['controls'],'same_mask_controls':control,'multiturn':multi,'attempts':raw.get('attempts',[]),'performance':[],'qa':[],'stream':[],'compile':comp,'limits':raw['notes']}
groups=defaultdict(list)
for r in perf:groups[(r['nominal_length'],r['mode'])].append(r)
for (n,m),rs in sorted(groups.items()):
    assert len(rs)==5
    summary['performance'].append({'nominal_length':n,'actual_length':rs[0]['input_tokens'],'mode':m,'samples':len(rs),'tpot_median_ms':statistics.median(r['tpot_ms'] for r in rs),'tpot_min_ms':min(r['tpot_ms'] for r in rs),'tpot_max_ms':max(r['tpot_ms'] for r in rs),'prefill_median_ms':statistics.median(r['prefill_ms'] for r in rs),'cache_mib':statistics.median(r['cache_bytes_after_prefill'] for r in rs)/2**20,'peak_allocated_mib':max(r['peak_allocated_bytes'] for r in rs)/2**20})
for kind,rows in [('qa',qa),('stream',stream)]:
    g=defaultdict(list)
    for r in rows:g[(r['mode'],r.get('fraction',0))].append(r)
    for (m,f),rs in sorted(g.items()):summary[kind].append({'mode':m,'fraction':f,'passed':sum(r['passed'] for r in rs),'total':len(rs),'code_retrieved':sum(re.findall(r'(?<!\d)\d{4}(?!\d)',r['answer'])==[r['expected']] for r in rs),'failures':[{'length':r['input_tokens'],'position':r['position'],'answer':r['answer'],'expected':r['expected']} for r in rs if not r['passed']]})
(docs/'STORAGE_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
esc=html.escape
names={'dynamic':'DynamicCache','static':'StaticCache','static2x':'StaticCache 2×容量','int8':'真实 INT8','int4':'真实打包 INT4','recent':'近期窗口','random':'随机保留','snap':'SnapKV 思路原型','h2o':'H2O 思路原型','sink':'Sink＋窗口原型'}
def table(headers,rows):return '<div class="table-wrap"><table><thead><tr>'+''.join('<th scope="col">'+esc(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
for r in control['performance']:
    assert r['mode']=='explicit' and r['steps']==32
for n in [512,1024]:
    rs=[r for r in control['performance'] if r['nominal_length']==n]
    summary['performance'].append({'nominal_length':n,'actual_length':rs[0]['input_tokens'],'mode':'explicit','samples':len(rs),'tpot_median_ms':statistics.median(r['tpot_ms'] for r in rs),'tpot_min_ms':min(r['tpot_ms'] for r in rs),'tpot_max_ms':max(r['tpot_ms'] for r in rs),'prefill_median_ms':statistics.median(r['prefill_ms'] for r in rs),'cache_mib':statistics.median(r['cache_bytes_after_prefill'] for r in rs)/2**20,'peak_allocated_mib':max(r['peak_allocated_bytes'] for r in rs)/2**20})
summary['qa'].append({'mode':'explicit','fraction':.5,'passed':sum(r['passed'] for r in control['qa']),'total':len(control['qa']),'code_retrieved':sum(re.findall(r'(?<!\d)\d{4}(?!\d)',r['answer'])==[r['expected']] for r in control['qa'])})
(docs/'STORAGE_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
names['explicit']='完整 KV＋显式 mask（补测）'
performance=table(['实际输入','方法','TPOT 中位数 ms','5 次范围 ms','Prefill ms','KV MiB','峰值 allocated MiB'],[[r['actual_length'],names[r['mode']],f"{r['tpot_median_ms']:.2f}",f"{r['tpot_min_ms']:.2f}–{r['tpot_max_ms']:.2f}",f"{r['prefill_median_ms']:.2f}",f"{r['cache_mib']:.2f}",f"{r['peak_allocated_mib']:.0f}"] for r in summary['performance']])
quality=table(['方法','保留比例','严格通过 / 总题数','代码检索正确 / 总题数'],[[names[r['mode']],f"{r['fraction']:.0%}" if r['mode'] not in ['dynamic','static','explicit','int8','int4'] else '完整历史',f"{r['passed']} / {r['total']}",f"{r['code_retrieved']} / {r['total']}"] for r in summary['qa']])
streamtable=table(['方法','严格通过 / 总题数','代码检索正确 / 总题数','缓存预算'],[[names[r['mode']],f"{r['passed']} / {r['total']}",f"{r['code_retrieved']} / {r['total']}",'完整' if r['mode']=='dynamic' else '256 token'] for r in summary['stream']])
multitable=table(['路径','正确 / 总题数','实际多轮行为'],[[names[m],str(sum(r['passed'] for r in multi['rows'] if r['mode']==m))+' / 3','记住代码 → 长工具日志 → 追问代码'] for m in ['dynamic','recent','sink']])
compiletable=table(['路径','首步 ms','热运行 TPOT 中位数 ms','最后一步 KL'],[[r['mode'],f"{r['first_step_ms']:.2f}",f"{statistics.median(r['step_ms']):.2f}",f"{r['last_kl']:.6g}"] for r in comp.get('rows',[])])
fragment='''<section id="round5"><h2>第五轮：存储、淘汰与窗口 · 单卡实测</h2>
<p class="sub">2026-12-07 · Qwen3-4B BF16 · RTX 3090 24 GiB · Torch 2.8.0+cu128 / Transformers 4.56.1。原有服务占用约 15 GiB，测试前空闲约 9 GiB；未停止共享服务。以下为研究原型，不是 DeepSeek 或正式 Agent 验收。</p>
<p class="note">主矩阵 100 组性能测量（2 种长度 × 10 路径 × 5 次，每次固定 32 步）；补测显式 mask 性能 10 组。主问答 114 组、显式 mask 问答 6 组；分块历史问答 18 组；中性编号三轮对话 9 组。问题来自 6 个合成上下文，方法运行数不是独立问题数。输入名义 512/1024，实际长度以表格为准。</p>
<article class="round"><h3>1 · 静态缓存：减少动态扩容，为编译提供稳定形状</h3><p><b>原理：</b>DynamicCache 逐步拼接历史，StaticCache 提前分配并按位置写入。静态形状有利于编译，但超额容量可能增加显存与掩码计算，不能预设一定更快。</p><p><b>实现：</b>比较动态、按输入加生成预算分配、双倍预分配；相同模型、SDPA、固定 continuation。另以无查询捕获钩子的独立脚本测 512-token 输入、4 步预热后的 128 步 Decode，以及 torch.compile(default, fullgraph=False)。首步编译开销单列，不等同部署启动总成本。</p>'''+compiletable
fragment+='''<p class="note">编译子实验与主实验的钩子、输出长度和测量时段不同，不能将两张表直接计算跨实验加速比。各路径串行执行，只有单条长序列；128 个连续步骤不是 128 次独立请求。</p></article>
<article class="round"><h3>2 · 真实低比特缓存：存储确实变小，转换成本也确实存在</h3><p><b>原理：</b>按 token/head 的最后维度缩放，INT8 使用 int8；INT4 将两个 4-bit 编码打包进一个 uint8。保存 FP32 scale，读取时还原 BF16 供 SDPA 使用。</p><p><b>实现：</b>每层持久状态仅保留量化数据和 scale，计算时临时解量化，再打包更新后的历史；没有同时持有完整 BF16 基线缓存。本实现每步重打包历史，属于真实压缩存储原型，尚无融合量化 attention。统计实际存储字节及全流程峰值，显存峰值不会按 KV 比例下降，因为权重和临时张量仍存在。</p></article>
<article class="round"><h3>3 · 重要性淘汰：减少 KV 读取，同时承担选择开销与信息丢失</h3><p><b>原理：</b>SnapKV 思路在预填充末端观察注意力，H2O 思路累计历史注意力并保留近期 token。两者均用有限 KV 预算换取容量，不能保证任意后续问题准确。</p><p><b>实现：</b>捕获最后 16 个归一化 query，应用同一 RoPE 后计算注意力，按层聚合各 head 的重要性，保留重要位置和至多 32 个近期位置。Snap 原型仅首次选择，此后缓存增长；H2O 原型逐步累计、淘汰。真正 index_select 缩短 KV，原始绝对位置保留；选择和额外 attention 统计计入时间。QA 的首次选择发生在最终问题到达之前，是查询未知的预压缩，尤其不能代表原始 query-aware SnapKV 的效果。未实现原论文每 head 独立选择、池化等全部细节，不能称完整复现。随机/近期方法作为同预算对照。</p></article>
<article class="round"><h3>4 · 窗口与 Sink：固定容量不能等同永久记忆</h3><p><b>原理：</b>仅保留最近历史，或额外保留开头 4 个 attention sink token，可限制历史 KV 增长；被删除的事实不保证可恢复。</p><p><b>实现：</b>将含早/中/晚位置秘密代码的历史按 128-token 块输入，每块后淘汰，预算 256 token。Sink 原型保留原始 RoPE 位置，未实现 StreamingLLM 的全部位置处理；这是工具结果逐块到达的代理实验，不是真正多轮工具 Agent。每块内部先完整计算再裁剪，瞬时工作集可能超过保留预算。</p>'''+streamtable+'''<h3>补测：实际三轮对话</h3><p>第一轮提供项目参考编号并生成回复；第二轮追加长日志并生成回复；第三轮追问参考编号。每轮验证 chat template 的已有 token 前缀完全一致，复用缓存并仅输入新增后缀。各方法使用自己的生成历史，属于端到端对照；工具日志为固定文本，不执行外部工具。</p>'''+multitable+'''</article>
<details open><summary>性能与实际存储：包含选择、量化及数据复制成本</summary>'''+performance+'''<p>TPOT 是每次固定 32 个 teacher-forced 步骤的平均值，再对 5 次取中位数；不等于真实生成速度或 p99。主实验保留相同 query 捕获钩子。性能组所有方法先完成整个输入 Prefill，故首 token KL 不能用来评估压缩后质量。峰值 allocated 是本进程 PyTorch 分配量，不含其他进程，也不是整卡占用。</p></details>
<details open><summary>压缩后提问：质量结果</summary><p>先处理历史并压缩，再输入最后 48 个 prompt token（包含提问）与真实生成。完整/静态/量化基线每种 6 题；淘汰法分别测试 75%/50%/25%，每档 6 题。严格通过要求仅返回秘密代码且正常 EOS；另列代码检索正确率（输出中的独立四位数字恰好只有正确代码），区分格式退化与信息丢失。输出最多 24 token，未结束可能是截断，不能一概视为遗忘。这是单一检索任务，无独立大规模验收集，不能外推财务推理或报告生成。</p>'''+quality+'''</details>
<p class="note">正确性补测：完整自定义缓存与相同显式 mask 的 DynamicCache 在三个长度上首 token 分布逐位相同；默认隐式 mask 的差异另外记录。显式 mask 本身也有执行开销，不能把全部原型耗时归给量化或筛选。</p><p class="note warn">容量改善、解码加速、任务准确率需要分别判断。约 2K 输入预检 OOM，正式矩阵只测至约 1K 输入、主实验 32 步，编译子实验 128 步；未覆盖计划的 4K/512 步、真实外部工具、摘要工程或业务数据。CPU/SSD 分层缓存未执行。</p>
<div class="links"><a href="STORAGE_REPORT.md">第五轮解释与结论</a><a href="STORAGE_summary.json">数值摘要与 profiler</a><a href="../../scripts/kv_cache_3090/storage_probe.py">主实验实现</a><a href="../../scripts/kv_cache_3090/compile_probe.py">编译实验实现</a></div>
</section>'''
base=next(r for r in summary['performance'] if r['mode']=='dynamic' and r['nominal_length']==1024)
i8=next(r for r in summary['performance'] if r['mode']=='int8' and r['nominal_length']==1024)
i4=next(r for r in summary['performance'] if r['mode']=='int4' and r['nominal_length']==1024)
cr={r['mode']:r for r in comp.get('rows',[])}
ratio=statistics.median(cr['dynamic']['step_ms'])/statistics.median(cr['compiled']['step_ms']) if 'compiled' in cr else None
verdict='<div class="verdict"><h3>本轮结论</h3><p>静态缓存单独使用未加速；静态缓存＋编译的独立子实验热运行约 '+(f'{ratio:.2f}×' if ratio else '未完成')+'，需计入首次编译成本。约 1K 输入时 INT8/INT4 持久 KV 为完整基线的 '+f'{i8["cache_mib"]/base["cache_mib"]:.1%} / {i4["cache_mib"]/base["cache_mib"]:.1%}'+'，但当前原型解码更慢。重要性与窗口方法有质量损失，不能直接部署。</p></div>'
fragment=fragment.replace('<article class="round"><h3>1 ·',verdict+'<article class="round"><h3>1 ·',1)
fragment=fragment.replace('每轮验证 chat template 的已有 token 前缀完全一致','首轮使用模板，后续追加 Qwen 角色标记；每轮验证已有 token 前缀完全一致')
fragment=fragment.replace('工具日志为固定文本，不执行外部工具。','工具日志为固定文本，不执行外部工具。预检曾因整段重渲染模板改变 thinking 标记而拒绝复用，改为追加 token 后复测。另一次访问代码措辞试验出现拒答，最终多轮复测改用中性的项目参考编号，原始尝试一并保留。')
update_overview(docs / "overview.html", 5, fragment)
print(json.dumps({'counts':summary['counts'],'controls':summary['controls'],'qa':summary['qa'],'stream':summary['stream']},ensure_ascii=False,indent=2))
