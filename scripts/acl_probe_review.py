"""Validate the 2480043 paired runs and render the ACL placement panel."""
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import math
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root / 'paper_assets/04_manuscript/acl2027'
seeds = range(2024, 2027)
results, records, same = [], [], []
for seed in seeds:
    pair, triple, fixed = [], [], []
    for cid in range(5):
        path = out / f'author/qnli_{seed}/{cid}.json'
        data = json.loads(path.read_text())
        assert (data['seed'],data['client']) == (seed,cid)
        assert len(data['train']) == 320 and data['validation']
        assert set(data['train']).isdisjoint(data['validation'])
        starts = set()
        for key in ('Matrix','Layer','V'):
            r = data[key]
            if r is not None:
                assert len(set(r['mask'])) == len(r['mask']) == 12
                assert all(0 <= j < 36 for j in r['mask'])
                assert r['memory'] <= data['limit'] and r['delay'] <= 200
                assert math.isclose(r['before']-r['after'],r['gain'],abs_tol=1e-12)
                starts.add(r['before'])
                if key=='V':
                    assert all(data['targets'][j].endswith('.value') for j in r['mask'])
                if key=='Layer':
                    assert len({data['targets'][j].rsplit('.',1)[0] for j in r['mask']})==4
            records.append([f'2480043_{seed-2024}', 'qnli',key,seed,cid,'held_out_CE_decrease',
                            'scripts/acl_qnli_probe.py',path.relative_to(root),r is not None,
                            r['gain'] if r else 'NA'])
        assert len(starts)<=1
        m,l,v = (data[k] for k in ('Matrix','Layer','V'))
        if m and v and set(m['mask'])==set(v['mask']):
            same.append(abs(m['after']-v['after']))
        if m and l:
            pair.append(m['gain']-l['gain'])
            if v:
                triple.append(pair[-1])
                fixed.append(m['gain']-v['gain'])
    results.append([seed,len(pair),len(triple),mean(pair),mean(triple),mean(fixed)])
print(results, 'identical',len(same),max(same,default=None))
for col in zip(*results):
    print(mean(col),stdev(col))
with (out/'author/probe_ledger.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow('run_id dataset method seed client metric config_path raw_result_path feasible gain'.split())
    w.writerows(records)
plt.rcParams.update({'pdf.fonttype':42,'font.size':8})
fig,(ax,b)=plt.subplots(1,2,figsize=(3.32,1.62),layout='constrained')
for i in range(12):
    for j in range(3):
        for x,active in [(0,i%3==0),(4,j==2)]:
            ax.scatter(x+j,i,s=12,marker='s',c='#21639b' if active else '#dee5eb')
ax.set(xticks=[0,1,2,4,5,6],xticklabels=list('QKVQKV'),yticks=[],ylim=(11.6,-.6))
ax.set_title('Illustrative',fontsize=8)
ax.tick_params(length=0)
for spine in ax.spines.values():spine.set_visible(False)
b.axhline(0,ls='--',color='#89959b',lw=.8)
for j,row in enumerate(results):
    for k in range(2):
        b.scatter(k+(j-1)*.15,1e6*row[4+k],color=['#21639b','#c06119'][k],marker=['o','s','^'][j],s=20)
b.set(xticks=[0,1],xticklabels=['Layer','V-only'],xlim=(-.45,1.45),ylabel=r'CE gain gap ($\times 10^{-6}$)')
b.set_title('Matrix minus',fontsize=8)
b.tick_params(axis='y',labelsize=7)
fig.savefig(out/'placement.pdf')
