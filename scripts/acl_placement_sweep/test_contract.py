"""No model construction, dataset loading, or GPU use."""
import sys
import tempfile
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import collect as c
from run import best_v, eligible
import numpy as np
import run_matrix_granularity_p2 as p2
import run_sst2_scoring_ablation_20261025 as original

for path in c.HERE.glob('*.py'):
    compile(path.read_text(), str(path), 'exec')
for split in (False, True):
    tasks = [c.task_spec('search', i, split) for i in range(36 if split else 9)]
    assert len({(t['group'],t['seed'],k) for t in tasks for k in t['ks']}) == 36
assert eligible([50,10,160,200,159,240,180,190,220,260],1)[1] == [2,3,5,6,7]
assert eligible([50]*10,0)[1] == list(range(5))
groups = {b:list(range(3*b,3*b+3)) for b in range(12)}
values = tuple(range(2,36,3))
scores = np.arange(36)
def accept(mask,client):
    return mask != values[-6:],1,1

with patch.object(p2,'feasible',accept):
    for k in c.KS:
        mask = p2.best_layer(scores,None,groups,k)[1]
        assert len(mask)==k and sum(set(js)<=set(mask) for js in groups.values())==k//3
        assert len(p2.best_matrix(scores,None,k)[1])==k
        v = best_v(scores,None,values,k,accept)[1]
        assert len(v)==k and set(v)<=set(values)
        if k==12:
            assert v==values
        if k==6:
            assert v==(values[-7],*values[-5:])
assert best_v(np.ones(36),None,values,3,accept)[1]==values[:3]

legacy = c.legacy()
for m, expected in zip(c.METHODS,[.0354915453,.0352143372,.0354836891]):
    assert abs(mean(v for k,v in legacy.items() if k[2]==m)-expected)<1e-10
pairs=[]
for s in range(2024,2027):
    for i in range(5):
        m,l,v=[legacy[s,i,method] for method in c.METHODS]
        pairs.append(dict(stage='search',dataset='qnli',distribution='dirichlet:1.0',
                          group=0,seed=s,client=i,K=12,before=1,identical=False,overlap=0,
                          G_M=m,G_L=l,G_V=v,**c.differences(m,l,v)))
cells = c.summarize('search',pairs)[0]
assert (cells[3]['L_wins'],cells[3]['V_wins'])==(14,9)
assert c.choose(c.summarize('search',pairs[:-1])[0])['target']=='no_candidate'
for r in pairs:
    r.update(D_L=.1,D_V=0,identical=True)
cells = c.summarize('search',pairs)[0]
assert cells[3]['V_ties']==15 and c.choose(cells)['target']=='layer'
assert c.choose([cells[3],dict(cells[3],K=6)])['K']==6
with tempfile.TemporaryDirectory() as tmp, patch.object(c,'R',Path(tmp)), \
        patch.object(c,'check_protocol',return_value={'id':'mock'}), \
        patch.object(c,'scan',return_value=([],pairs,[],cells,[],[])):
    first=c.lock_candidate()
    cells.clear()
    assert c.lock_candidate()==first and first['target']=='layer'
# Exercise the actual submission controller without contacting Slurm or writing R.
import subprocess
source = (c.HERE/'submit.sh').read_text().split("<<'PY'\n")[1].split('\nPY\n')[0]
controller = source.split("with lock('.submit.lock'):")[0]
with tempfile.TemporaryDirectory() as tmp, patch.object(c,'R',Path(tmp)), \
        patch.object(c,'check_protocol',return_value={'id':'mock','split':False,'created':'2026-12-31'}), \
        patch.object(c,'collect'), patch('shutil.which',return_value=True):
    c.atomic(c.R/'protocol.json',{})
    scope={}
    exec(controller,scope)
    scope['cmd']=lambda tool,*args: {'scontrol':'MaxTime=UNLIMITED',
        'sacctmgr':('a_xmwang|gpua800|normal|||' if 'assoc' in args else 'normal||||gres/gpu=16'),
        'squeue':'','sacct':''}[tool]
    with patch.object(subprocess,'run',side_effect=[subprocess.CompletedProcess([],0,str(i)) for i in (1,2)]) as mock, \
            patch('builtins.print'):
        scope['submit']()
        scope['submit']()
        assert mock.call_count==2 and '--dependency=afterany:1' in mock.call_args.args[0]
print('CPU contract passed: grid, Layer/V-only, ties, gaps, lock, legacy 14/9, idempotent submission')
