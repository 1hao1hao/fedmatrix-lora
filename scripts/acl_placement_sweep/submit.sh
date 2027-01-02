#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source ~/.bashrc
source activate bjh_lora || conda activate bjh_lora
set -u
d=scripts/acl_placement_sweep
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash -n "$d/submit.sh"
bash -n "$d/worker.slurm"
CUDA_VISIBLE_DEVICES="" python "$d/test_contract.py"
python - <<'PY'
import datetime, importlib.metadata, os, re, shutil, subprocess, sys
sys.path.insert(0,'scripts/acl_placement_sweep')
from collect import (R,ROOT,HERE,SPEC,KS,ARGS,GROUPS,check_protocol,task_spec,
                     checksums,lock,digest,atomic,read,collect)

def cmd(*args):
    return subprocess.check_output(args,text=True).strip()

def hours(t):
    if t in ('UNLIMITED',''):
        return 999
    days,_,clock=t.rpartition('-')
    return int(days or 0)*24+int(clock.split(':')[0])

def submit():
    (R/'logs').mkdir(exist_ok=True)
    slurm=all(shutil.which(x) for x in ('sbatch','sacct','squeue','scontrol','sacctmgr'))
    limit,cap=999,3
    resources={}
    if slurm:
        assoc=cmd('sacctmgr','-nP','show','assoc','user='+os.environ['USER'],
                  'format=account,partition,qos,maxjobs,maxsubmit,maxtres')
        row=next(r.split('|') for r in assoc.lower().splitlines() if r.startswith('a_xmwang|gpua800|') and 'normal' in r)
        qos=cmd('sacctmgr','-nP','show','qos','normal',
                'format=name,maxwall,maxjobsperuser,maxsubmitjobsperuser,maxtresperuser').split('|')
        part=cmd('scontrol','show','partition','gpuA800')
        limit=min(hours(re.search(r'MaxTime=(\S+)',part)[1]),hours(qos[1]))
        cap=min([3]+[int(x) for x in (row[3],qos[2]) if x.isdigit()]+
                [int(x) for x in re.findall(r'gres/gpu=(\d+)',row[5]+','+qos[4])])
        resources=dict(association=row,qos=qos,limit_hours=limit,cap=cap)
        assert limit>=1 and cap>0
    split=limit<3
    config=R/'protocol.json'
    if not config.exists():
        data=dict(args=ARGS,groups=GROUPS,order=KS,split=split,primary=[0,6],reference=[0,12],
                  search_seeds=[2024,2025,2026],confirm_seeds=[2027,2028,2029],
                  rank=8,alpha=16,dropout=0.1,steps=20,warmup=100,resources=resources,
                  rules=SPEC.read_text(),hashes=checksums(),git_head=cmd('git','rev-parse','HEAD'),
                  workspace=cmd('git','status','--short','-uall'),python=sys.version,
                  versions={p:importlib.metadata.version(p) for p in
                            ('torch','transformers','datasets','numpy','peft')},
                  cache={x:(ROOT/x).is_dir() for x in ['models_zoo/roberta-base','data_local/qnli','data_local/sst2']},
                  created=datetime.datetime.now().isoformat())
        atomic(config,dict(data,id=digest(data)))
    p=check_protocol()
    assert p['split']==split
    path=R/'jobs.json'
    jobs=read(path) if path.exists() else dict(protocol=p['id'])
    assert jobs['protocol']==p['id']
    for stage in ['search','confirm']:
        count=(36 if split else 9) if stage=='search' else 3
        duration=3 if stage=='search' and not split else 1
        name='aclpl_'+stage+'_'+p['id'][:8]
        tasks=[task_spec(stage,j,split) if stage=='search' else dict(seed=2027+j,cell='selection.json')
               for j in range(count)]
        dep='afterany:'+jobs['search']['id'] if stage=='confirm' and slurm else ''
        args=['sbatch','--parsable','--job-name='+name,f'--array=0-{count-1}%{cap}',
              f'--time=0{duration}:00:00']
        if dep:
            args+=['--dependency='+dep]
        args+=['scripts/acl_placement_sweep/worker.slurm',stage,str(duration)]
        job=jobs.setdefault(stage,dict(tasks=tasks,name=name))
        job.update(command=args,dependency=dep)
        atomic(path,jobs)
        if not slurm:
            continue
        queued=cmd('squeue','-h','-u',os.environ['USER'],'-n',name,'-o','%F|%T|%E')
        past=cmd('sacct','-nPX','-S',p['created'][:10],'-u',os.environ['USER'],
                 '--name='+name,'--format=JobID,State')
        ids={x.split('|')[0].split('_')[0] for x in (queued+'\n'+past).splitlines() if x.strip()}
        ids.update(x.name.split('_')[-2] for x in (R/'logs').glob(name+'_*.out'))
        if len(ids)>1:
            raise RuntimeError('ambiguous job ids: '+str(ids))
        if ids:
            recovered=next(iter(ids))
            assert recovered.isdigit() and job.get('id',recovered)==recovered
            job['id']=recovered
        if not job.get('id'):
            if job.get('pending'):
                raise RuntimeError('unresolved submission; check queue/accounting/logs')
            job['pending']=True
            atomic(path,jobs)
            result=subprocess.run(args,stdout=subprocess.PIPE,text=True)
            if result.returncode:
                job['pending']=False
                atomic(path,jobs)
                result.check_returncode()
            jid=result.stdout.strip().split(';')[0]
            assert jid.isdigit(),jid
            job['id']=jid
        job['pending']=False
        atomic(path,jobs)
        print(stage,job['id'],args,flush=True)
    if slurm:
        print(cmd('squeue','-j',jobs['search']['id']+','+jobs['confirm']['id'],'-o','%i %j %T %E %R'))
    else:
        print('未提交')
    collect()

with lock('.submit.lock'):
    submit()
PY
