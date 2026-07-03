#!/usr/bin/env python3
"""Poll candidate model readiness and run matching Matrix Runner tasks."""
from __future__ import annotations
import argparse, json, subprocess, time, urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
REPO_ROOT=Path(__file__).resolve().parents[1]
STATE_PATH=REPO_ROOT/'results'/'auto_run_ready_models_state.json'
TARGETS=[
 {'model_id':'qwen25_14b_instruct','tasks':['configs/tasks/week4-task4b-tool-call-qwen25-14b-v2.json'],'gpu_ids':[7]},
 {'model_id':'qwq_32b','tasks':['configs/tasks/week4-task4c-tool-call-qwq-32b-v2.json','configs/tasks/week4-task6c-reasoning-stream-qwq-32b-v2.json'],'gpu_ids':[1,2]},
 {'model_id':'glm45_air_fp8','tasks':['configs/tasks/week4-task4d-tool-call-glm45-air-fp8-v2.json','configs/tasks/week4-task6d-reasoning-stream-glm45-air-fp8-v2.json'],'gpu_ids':[1,2,3,4]},
]
def stamp(): return datetime.now().strftime('%Y%m%d_%H%M%S')
def load_state():
    return json.loads(STATE_PATH.read_text(encoding='utf-8')) if STATE_PATH.exists() else {'completed_tasks':{}, 'failed_tasks':{}}
def save_state(s): STATE_PATH.parent.mkdir(parents=True, exist_ok=True); STATE_PATH.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')
def run(cmd, timeout_s=None): return subprocess.run(cmd, cwd=REPO_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout_s, check=False)
def readiness_by_model_id():
    p=run(['python3','scripts/check_candidate_models.py','--json'],60)
    if p.returncode not in {0,1}: raise RuntimeError(p.stdout)
    return {r['id']:r for r in json.loads(p.stdout)}
def endpoint_free():
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open('http://127.0.0.1:8000/v1/models', timeout=2): return False
    except Exception: return True
def gpu_memory_used():
    p=run(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],20)
    if p.returncode: raise RuntimeError(p.stdout)
    out={}
    for line in p.stdout.splitlines():
        if line.strip():
            a,b=[x.strip() for x in line.split(',',1)]; out[int(a)]=int(b)
    return out
def gpus_free(ids, threshold):
    used=gpu_memory_used(); return all(used.get(i, 10**9) <= threshold for i in ids)
def run_task(task_config):
    task_name=Path(task_config).stem; run_id=f'auto_{task_name}_{stamp()}'
    p=subprocess.run(['python3','scripts/matrix_runner.py',task_config,'--execute','--run-id',run_id], cwd=REPO_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_dir=REPO_ROOT/'results'/'auto_runner_logs'; log_dir.mkdir(parents=True, exist_ok=True); (log_dir/f'{run_id}.log').write_text(p.stdout, encoding='utf-8')
    if p.returncode: return False, run_id
    n=run(['python3','scripts/normalize_results.py',f'results/raw/{run_id}'],300); (log_dir/f'{run_id}.normalize.log').write_text(n.stdout, encoding='utf-8')
    return n.returncode==0, run_id
def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--poll-seconds',type=int,default=300); ap.add_argument('--gpu-threshold-mib',type=int,default=1000); ap.add_argument('--once',action='store_true'); args=ap.parse_args()
    while True:
        state=load_state(); ready=readiness_by_model_id()
        for t in TARGETS:
            mid=t['model_id']
            if not ready.get(mid,{}).get('ready'): print(f'{stamp()} WAIT model {mid} not ready', flush=True); continue
            if not endpoint_free(): print(f'{stamp()} WAIT endpoint busy', flush=True); continue
            if not gpus_free(t['gpu_ids'], args.gpu_threshold_mib): print(f'{stamp()} WAIT GPUs busy {t["gpu_ids"]}', flush=True); continue
            for task in t['tasks']:
                if task in state['completed_tasks']: continue
                print(f'{stamp()} RUN {task}', flush=True); ok,run_id=run_task(task); state=load_state()
                (state['completed_tasks'] if ok else state['failed_tasks'])[task]=run_id; save_state(state)
                print(f'{stamp()} {"DONE" if ok else "FAILED"} {task} run_id={run_id}', flush=True); break
        state=load_state(); all_tasks=[x for t in TARGETS for x in t['tasks']]
        if all(x in state['completed_tasks'] for x in all_tasks): print(f'{stamp()} ALL_DONE', flush=True); return 0
        if args.once: return 0
        time.sleep(args.poll_seconds)
if __name__=='__main__': raise SystemExit(main())
