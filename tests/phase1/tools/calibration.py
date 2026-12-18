"""Run SGLang's PR 51410 workload with a local credential, no exported payloads."""
import json, hashlib, subprocess, sys, os, time, tempfile, math
from pathlib import Path
import bench, link

def measure(folder,concurrency=(32,128),source='random'):
    if source not in ('random','random-ids') or not set(concurrency)<=set((1,16,32,64,128)):
        raise ValueError('invalid calibration cell')
    if not os.getenv('SGLANG_ADMIN_API_KEY'):
        raise RuntimeError('no authenticated cache flush')
    if Path(os.environ['PYTHONPATH']).resolve() != bench.P/'upstream/99420f1a/python':
        raise RuntimeError('client differs from locked upstream')
    env=dict(os.environ,OPENAI_API_KEY=(bench.TLS_DIR/'engine.key').read_text().strip())
    f=bench.P/'cache/b0-data/ShareGPT_V3_unfiltered_cleaned_split.json'
    checksum=None
    if source=='random':
        with f.open('rb') as src:
            checksum=hashlib.file_digest(src,'sha256').hexdigest()
        if checksum!='35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4':
            raise ValueError('ShareGPT checksum mismatch')
    results=[]
    for c in concurrency:
        tag='A-'+source+'-'+str(c)
        n=3*c
        out={'dataset_sha256':checksum,'target':n,'c':c,'seed':1214,'dataset':source,'ok':False,'start':time.time()}
        path=folder/(tag+'.json')
        if path.exists():
            raise FileExistsError(path)
        link.save(path,out)
        try:
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                output=Path(temp)/'private.jsonl'
                cmd=[sys.executable,'-B','-m','sglang.benchmark.server_traffic','--backend','sglang','--host','127.0.0.1',
                     '--port','31010','--model',bench.MODEL,'--tokenizer',os.environ['DEEPSEEK_MODEL_PATH'],
                     '--dataset-name',source,'--tokenize-prompt','--dataset-path',str(f),'--random-input-len','1024',
                     '--random-output-len','1024','--random-range-ratio','1.0','--num-prompts',str(n),
                     '--max-concurrency',str(c),'--seed','1214','--cache-report','--output-details','--flush-cache',
                     '--output-file',str(output)]
                print('COOKBOOK',c,n,'start',flush=True)
                out['before']=bench.counters()
                with (bench.P/'logs'/(folder.name+'-'+tag+'.log')).open('xb') as log:
                    subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=400,check=True)
                out['after']=bench.counters()
                values=json.loads(output.read_text())
                for name in ('duration','completed','total_input_tokens','total_output_tokens','output_throughput',
                             'median_itl_ms','p95_ttft_ms','p95_e2e_latency_ms','concurrency','max_concurrent_requests',
                             'accept_length','input_lens','output_lens','ttfts','cached_tokens'):
                    out[name]=values.get(name)
                out['errors']=sum(bool(x) for x in values['errors'])
                out['cache_verified']=out.get('cached_tokens')==[0]*n
                out['ok']=(out['cache_verified'] and out['input_lens']==[1024]*n and not out['errors'] and out['completed']==n and len(out['input_lens'])==n and
                    out['total_output_tokens']==n*1024 and out['output_lens']==[1024]*n and
                    math.isclose(out['total_output_tokens']/out['duration'],out['output_throughput'],rel_tol=1e-6))
        except Exception as err:
            out['exception']=type(err).__name__
        finally:
            out['end']=time.time()
            link.save(path,out)
        print('COOKBOOK',c,out['ok'],out.get('output_throughput'),out.get('exception'),flush=True)
        results.append(out['ok'])
    return results

