"""CPU-only ledger, fixed ranking and one-shot confirmation lock."""
import contextlib
import csv
import datetime
import fcntl
import hashlib
import io
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
R = ROOT/'results/acl_placement_sweep_v1'
HERE = Path(__file__).resolve().parent
OLD = ROOT/'paper_assets/04_manuscript/acl2027/author/probe_ledger.csv'
SPEC = ROOT/'paper_assets/04_manuscript/newfile_12_27/FedMATRIX_Fig1_Probe_Sweep.md'
GROUPS = [('qnli','dirichlet:1.0'), ('qnli','dirichlet:0.1'), ('sst2','dirichlet:1.0')]
KS = [6,3,9,12]
METHODS = ['Matrix','Layer','V-only']
KEY = ['stage','group','dataset','distribution','K']
ARGS = dict(local_bs=16, local_ep=1, total_budget=4800, max_rounds=80, lr=1e-5,
            optimizer='adamw', memory_model='position', gpu=0,
            position_calibration_mode='legacy', score_utility_mode='raw', lambda_prime=0.05)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def read(path):
    return json.loads(path.read_text())


@contextlib.contextmanager
def lock(name):
    R.mkdir(exist_ok=True, parents=True)
    with (R/name).open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def table(name, rows, fields=KEY):
    buf = io.StringIO()
    cols = list(dict.fromkeys(fields + [k for r in rows for k in r]))
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in rows:
        writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    atomic(R/(name+'.csv'), buf.getvalue())


def checksums():
    paths = [HERE/f for f in ['run.py','collect.py','submit.sh','worker.slurm','test_contract.py']]
    paths += [OLD, SPEC, ROOT/'FedEnv.py', ROOT/'main_drl.py']
    paths += [ROOT/'scripts'/f for f in ('acl_qnli_probe.py','acl_qnli_probe.slurm',
              'run_matrix_granularity_p2.py','run_matrix_score_validation_20261025.py',
              'run_sst2_scoring_ablation_20261025.py')]
    for folder in ('models','utils','baselines'):
        paths += list((ROOT/folder).rglob('*.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def check_protocol():
    p = read(R/'protocol.json')
    if digest({k:v for k,v in p.items() if k != 'id'}) != p['id'] or checksums() != p['hashes']:
        raise RuntimeError('frozen protocol or input changed')
    return p


def job_info():
    task = int(os.environ['SLURM_ARRAY_TASK_ID'])
    job = os.environ['SLURM_ARRAY_JOB_ID']
    return dict(run_id=f'{job}_{task}',job_id=job,task=task, attempt=int(os.getenv('ATTEMPT','1')))


def write_status(stage, info, state, **more):
    data = dict(info, stage=stage, state=state, time=datetime.datetime.now().isoformat(), **more)
    print(data, flush=True)
    suffix = str(more.get('K',''))
    atomic(R/'status'/f"{info['run_id']}_{info['attempt']}_{state}{suffix}.json", data)


def task_spec(stage, task, split=False, selection=None):
    if stage == 'search':
        assert 0 <= task < (36 if split else 9)
        g, seed = (task%9)//3, 2024+task%3
        ks = [KS[task//9]] if split else KS
    else:
        assert 0 <= task < 3
        if selection['target'] == 'no_candidate':
            return None
        g, seed, ks = selection['group'], 2027+task, [selection['K']]
    dataset, distribution = GROUPS[g]
    return dict(group=g, seed=seed, ks=ks, dataset=dataset, distribution=distribution)


def valid(rows):
    if len(rows) != 3 or [r['method'] for r in rows] != METHODS:
        return False
    for r in rows:
        if r['status'] != 'ok' or not r['feasible']:
            return False
        if not all(math.isfinite(r[f]) for f in ('before','after','gain','memory','delay')):
            return False
        if r['gain'] != r['before']-r['after'] or len(set(r['mask'])) != r['K']:
            return False
    if any(len({r[f] for r in rows}) != 1 for f in KEY+['seed','client','params','rng','start',
           'train_hash','holdout_hash','score_hash','protocol']):
        return False
    if max(r['before'] for r in rows)-min(r['before'] for r in rows) > 1e-6:
        return False
    return all(a['mask'] != b['mask'] or a['gain'] == b['gain'] for a in rows for b in rows)


def differences(m,l,v):
    return dict(D_L=m-l, D_V=m-v)


def paired(rows):
    m,l,v = rows
    return dict({f:m[f] for f in KEY+['seed','client','before','overlap','identical','depth_power']},
                **differences(m['gain'],l['gain'],v['gain']),
                G_M=m['gain'], G_L=l['gain'], G_V=v['gain'],
                mask_M=m['mask'], mask_L=l['mask'], mask_V=v['mask'], unit='cross_entropy')


def stats(rows):
    out = dict(n=len(rows))
    if rows:
        out.update(identical=sum(r['identical'] for r in rows), overlap_mean=mean(r['overlap'] for r in rows))
        for f in ['G_M','G_L','G_V','D_L','D_V','before']:
            out[f] = mean(r[f] for r in rows)
    for b in 'LV':
        ds = [r['D_'+b] for r in rows]
        out[b+'_wins'] = sum(d>0 for d in ds)
        out[b+'_ties'] = ds.count(0)
        out[b+'_losses'] = sum(d<0 for d in ds)
        if rows and out['before'] > 0:
            out['E_'+b] = 100*out['D_'+b]/out['before']
    return out


def summarize(stage, pairs, choice=None):
    cells, seeds, ready = [], [], []
    if stage == 'search':
        grid = [(g,k) for g in range(3) for k in sorted(KS)]
        ss = range(2024,2027)
    else:
        grid = [(choice['group'],choice['K'])] if choice and 'group' in choice else []
        ss = range(2027,2030)
    for g,k in grid:
        key = dict(zip(KEY,[stage,g,*GROUPS[g],k]))
        rows = [r for r in pairs if all(r[f]==v for f,v in key.items())]
        cell = dict(key, **stats(rows))
        parts = []
        for seed in ss:
            subset = [r for r in rows if r['seed']==seed]
            rec = dict(key, seed=seed, **stats(subset))
            seeds.append(rec)
            parts.append(rec)
            for b in 'LV':
                cell[f'D_{b}_{seed}'] = rec.get('D_'+b)
                cell[f'E_{b}_{seed}'] = rec.get('E_'+b)
            ready.extend(dict(r, seed_D_L=rec['D_L'], seed_D_V=rec['D_V']) for r in subset)
        cell['complete'] = all(p['n']==5 and 'E_L' in p for p in parts)
        for f in ['G_M','G_L','G_V','D_L','D_V','E_L','E_V','before']:
            cell.pop(f,None)
            if cell['complete']:
                cell[f] = mean(p[f] for p in parts)
                cell[f+'_sd'] = stdev(p[f] for p in parts)
        if cell['complete']:
            for label, sides in [('layer','L'),('both','LV')]:
                es = [p['E_'+b] for p in parts for b in sides]
                cell[label+'_min'] = min(es)
                cell[label+'_mean'] = mean(es)
        cells.append(cell)
    return cells, seeds, ready


def ranking(cells, label):
    return sorted((c for c in cells if c['complete']),
                  key=lambda c:(-c[label+'_min'],-c[label+'_mean'],c['group'],KS.index(c['K'])))


def choose(cells):
    for label in ('both','layer'):
        for c in ranking(cells,label):
            if c[label+'_min'] > 0 and c['G_M'] > 0:
                return dict(target=label, group=c['group'], K=c['K'], cell=c)
    return dict(target='no_candidate', reason='No complete cell passes positive minimum and positive mean G_M')


def scan(stage, protocol, choice=None):
    raw, pairs, failures = [], [], []
    fingerprints = defaultdict(set)
    pending = []
    for path in sorted((R/stage).glob('g*_s*/k*/*.json')):
        rows = read(path)
        m = rows[0]
        key = (m['group'], m['seed'], m['client'])
        expected = R/stage/f'g{key[0]}_s{key[1]}'/f"k{m['K']}"/f'{key[2]}.json'
        if path != expected or m['stage'] != stage or m['protocol'] != protocol['id']:
            raise ValueError('key/protocol mismatch: '+str(path))
        raw.extend(rows)
        if valid(rows):
            fingerprints[key].add(tuple(m[f] for f in ('start','train_hash','holdout_hash','score_hash')))
            pending.append((key,rows))
        else:
            for row in rows:
                if row['status'] != 'ok':
                    failures.append({f:row.get(f) for f in KEY+['seed','client','method','status','error','run_id']})
    for key,rows in pending:
        if len(fingerprints[key]) == 1:
            pairs.append(paired(rows))
        else:
            failures.append(dict(stage=stage, group=key[0],seed=key[1],client=key[2],
                                 K=rows[0]['K'],error='cross-K fingerprint mismatch'))
    cells,seeds,ready = summarize(stage,pairs,choice)
    for s in seeds:
        if s['n'] < 5:
            failures.append(dict(s,error=f"missing {5-s['n']} valid pairs; check status, client audit and logs"))
    return raw,pairs,failures,cells,seeds,ready


def lock_candidate():
    with lock('.collect.lock'):
        path = R/'selection.json'
        if not path.exists():
            p = check_protocol()
            _,pairs,_,cells,_,_ = scan('search',p)
            atomic(path, dict(choose(cells), frozen_cells=cells, search_digest=digest(pairs),
                              locked_at=datetime.datetime.now().isoformat(), protocol=p['id']))
        return read(path)


def legacy():
    with OLD.open() as f:
        old = {(int(r['seed']),int(r['client']),r['method'].replace('V-only','V').replace('V','V-only')):
               float(r['gain']) for r in csv.DictReader(f)}
    assert len(old)==45
    return old


def compare(raw):
    old = legacy()
    actual = {(r['seed'],r['client'],r['method']):r['gain'] for r in raw
              if r['group']==0 and r['K']==12 and r['status']=='ok'}
    rows, diffs = [], []
    flips = 0
    def sign(x):
        return int(x>0)-int(x<0)
    for key, val in old.items():
        s,i,m = key
        new = actual.get(key)
        diff = abs(new-val) if new is not None else None
        if diff is not None:
            diffs.append(diff)
        base = (s,i,'Matrix')
        old_sign = sign(old[base]-val)
        now = sign(actual[base]-new) if base in actual and new is not None else None
        flips += int(now is not None and now != old_sign)
        rows.append(dict(stage='search',group=0,dataset='qnli',distribution='dirichlet:1.0',K=12,
                         seed=s,client=i,method=m,old=val,new=new,abs_diff=diff,old_sign=old_sign,new_sign=now))
    result = dict(matched=len(diffs),max_abs_diff=max(diffs,default=None),changes=flips,
                  check='复现' if len(diffs)==45 and max(diffs)<=1e-6 and not flips else '待核查')
    table('legacy_check',[dict(r,**result) for r in rows])
    return result


def report(cells,confirm,choice,history,failures,post):
    def fmt(c):
        if not c:
            return '暂无完整格'
        return f"{c['dataset']} {c['distribution']} K={c['K']}"
    def vals(c):
        if not c['complete']:
            return '不完整'
        return f"ΔL={c['D_L']:.7g}, ΔV={c['D_V']:.7g}"
    def top(label):
        ranked = ranking(cells,label)
        return (fmt(ranked[0])+f"（最低 E={ranked[0][label+'_min']:.6g}%）" if ranked else '暂无完整格')
    status = '尚未锁定'
    if choice:
        status = '无合格候选'
    if confirm:
        c = confirm[0]
        if not c['complete']:
            status = '复核不完整'
        elif c['G_M']>0 and c[choice['target']+'_min']>0:
            status = '方向复现'
        else:
            status = '方向未稳定复现'
    lines = [f"原图核对：{history['check']}，匹配 {history['matched']}/45，最大绝对差 {history['max_abs_diff']}，胜负平变化 {history['changes']}。",
             f"QNLI D1 主观察点 K=6：{vals(cells[1])}；参照 K=12：{vals(cells[3])}。",
             '探索阶段对 Layer 最稳定：'+top('layer')+'。',
             '双对照最低优势排名第一：'+top('both')+'（最低值须为正才同时领先）。',
             f"新种子复核：{status}，目标 {choice.get('target') if choice else '未定'}。",
             f"探索阶段 Matrix 与 V-only 完全相同：{sum(c.get('identical',0) for c in cells)}/{sum(c['n'] for c in cells)} 对。",
             '', 'Δ 为 Matrix 减对照的留出交叉熵下降量，E 为占初始损失的百分比，非准确率；小差值按原量级列示。分布变化伴随默认深度校准变化。复核仅检查同任务随机性。']
    for title,grid in [('探索筛选',cells),('新种子复核',confirm)]:
        lines += ['', '## '+title,'','|任务、分布、K|有效配对|均值|L 胜/平/负|V 胜/平/负|相同掩码|平均重合数|',
                  '|---|---:|---|---|---|---:|---:|']
        for c in grid:
            counts = ['/'.join(str(c[b+'_'+f]) for f in ['wins','ties','losses']) for b in 'LV']
            lines.append(f"|{fmt(c)}|{c['n']}/15|{vals(c)}|{counts[0]}|{counts[1]}|{c.get('identical',0)}|{c.get('overlap_mean',0):.3f}|")
    lines += ['', '## 缺项与核对', '','锁定后新增或变化的配对：'+str(post)+'；锁定候选不变。',
              '历史差异需核查起点、训练顺序、设备数值误差及评分掩码；不以旧值填补。',
              '任务、方法、种子、run_id、指标、配置与原始路径见 records.csv；逐种子与标准差见 by_seed.csv 和 all_12.csv。']
    lines += [f"- {r.get('stage')} g{r.get('group')} K={r.get('K')} seed={r.get('seed')} client={r.get('client')}：{r.get('error') or r.get('status')}" for r in failures]
    atomic(R/'summary_zh.md','\n'.join(lines)+'\n')
    return status


def collect():
    with lock('.collect.lock'):
        protocol = read(R/'protocol.json')
        choice = read(R/'selection.json') if (R/'selection.json').exists() else None
        raw,pairs,failed,cells,seeds,ready = scan('search',protocol)
        post = bool(choice and choice['search_digest'] != digest(pairs))
        hist = compare(raw)
        other,ps,fs,confirm,ss,rd = scan('confirm',protocol,choice)
        for pathname in sorted(R.glob('status/*_exit.json')):
            x = read(pathname)
            if x.get('code'):
                failed.append(dict(x,error='nonzero attempt; see logs'))
        failed += fs
        status = report(cells,confirm,choice,hist,failed,post)
        for c in confirm:
            c.update(verdict=status,target=choice['target'])
        for label in ('layer','both'):
            table('rank_'+label,ranking(cells,label))
        table('all_12',cells)
        table('confirmation',confirm)
        table('failed',failed)
        for name, rows in [('pairs',pairs+ps),('by_seed',seeds+ss),('fig1_ready',ready+rd),('records',raw+other)]:
            rows.sort(key=lambda r:(r['stage']!='search',r['group'],r['K'],r['seed'],r.get('client',0)))
            if name == 'records':
                atomic(R/'records.json',rows)
                rows = [{k:v for k,v in r.items() if k not in ('targets','scores','raw_scores')} for r in rows]
            table(name, rows)
        progress = dict(search_records=len(raw),search_pairs=len(pairs),planned_pairs=180,
                        complete_cells=sum(c['complete'] for c in cells),confirm_records=len(other),
                        confirm_pairs=len(ps),confirmation=status,legacy=hist,post_lock_changes=post)
        atomic(R/'progress.json',progress)
        print(progress)


if __name__ == '__main__':
    collect()
