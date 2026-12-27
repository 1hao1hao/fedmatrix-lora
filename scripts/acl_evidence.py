"""Reconstruct anonymous ACL table rows from the archived traces."""
import csv
import json
import subprocess
from pathlib import Path
from collections import defaultdict,Counter
from statistics import mean,stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path('paper_assets/04_manuscript')
dest=base/'acl2027'
audit=dest/'author'
def rows(p):
    with open(p,encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def save(name,data):
    with (audit/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
def tex(name,lines):
    (dest/(name+'.tex')).write_text(''.join(' & '.join(row)+r' \\'+'\n' for row in lines))
report=subprocess.check_output(['python','scripts/audit_fedmatrix.py','.'],text=True)
(audit/'audit.txt').write_text(report)
main=rows('paper_assets/06_tables/final/table1_main_results.csv')
names=['FedAvg-LoRA homogeneous','Uniform allocation','MS','LEGEND','HETLoRA-style','FAH-QLoRA-style','Fed-HeLLo','Ours-FIM']
short=['Avg','Uniform','MS','LEGEND','HET','FAH','HeLLo','FM']
data=defaultdict(dict)
for r in main:
    tr=rows(r['raw_result_path'])
    v=[float(t[r['metric']]) for t in tr]
    r.update(rounds=len(tr),logged_final=v[-1],logged_best=max(v),actual_cost=tr[-1]['Cumulative_Budget'],
             eval_ids='TODO-METADATA',resource_draws='TODO-METADATA',selection='last row; peak over logged values')
    assert abs(v[-1]-float(r['final_metric']))<.00006 and abs(max(v)-float(r['best_metric']))<.00006,r
    label=dict(iid='IID',**{'dirichlet:1.0':'D1','dirichlet:0.1':'D.1','length_skew:mild':'M','length_skew:severe':'S'})[r['distribution']]
    task={'sst2':'SST-2','samsum':'SAMSum','cifar100':'CIFAR'}.get(r['dataset'],r['dataset'].upper())
    data[task,label][names.index(r['method'])]=r
save('main.csv',main)
summary=[]
for kind in ('final','best'):
    lines=[]
    for task,dist in sorted(data):
        group=data[task,dist]
        v=[group[j]['logged_'+kind]*100 for j in range(8)]
        lines.append([task,dist]+[f'{x:.2f}' for x in v])
        if kind=='final' and task!='CIFAR':
            j=max(range(6),key=v.__getitem__)
            print(task,dist,group[7]['rounds'],group[7]['actual_cost'],group[7]['seed'],group[7]['raw_result_path'].split('/')[-1])
            summary.append([task,dist,short[j],f'{v[j]:.2f}',f'{v[7]:.2f}',f'{v[7]-v[j]:+.2f}'])
    tex(kind,lines)
tex('summary',summary)
ledger=[]
for path in sorted(Path('evaluation_results/qnli').glob('SCORE_ABL_MULTI_20261102_QNLI_D1_B4800_R80_*_seed*/metadata.json')):
    r=json.loads(path.read_text())
    if r['method'] not in ('Full','Layer-Level') or r.get('pilot'):continue
    tr=rows(r['raw_result_path'])
    sel=rows(next((path.parent/'traces').glob('selection_trace*')))
    pairs=Counter((x['round'],x['client_id']) for x in sel)
    assert len(tr)==80 and len(sel)==int(float(tr[-1]['Cumulative_Budget']))
    vals=[float(t['Accuracy'])*100 for t in tr]
    ledger.append(dict(run_id=r['run_id'],dataset='qnli',method=r['method'],seed=r['seed'],metric=r['metric'],
                       config_path=str(path),raw_result_path=r['raw_result_path'],cost=len(sel),participations=len(pairs),
                       count=mean(pairs.values()),V=100*mean(x['module_name'].endswith('.value') for x in sel),
                       final=vals[-1],best=max(vals)))
save('qnli.csv',ledger)
qrows=[]
for method in ('Full','Layer-Level'):
    rr=[x for x in ledger if x['method']==method]
    assert sorted(r['seed'] for r in rr)==[2024,2025,2026]
    qrows.append([method]+[f'{mean(x[k] for x in rr):.2f}' for k in ('cost','participations','count','V','final','best')])
tex('qnli',qrows)
print(qrows)
schedule=rows('paper_assets/05_figures/scheduler_ablation_20261115/run_ledger.csv')
tex('seeds',[[r['dataset'].upper(),r['seed'],r['method'].split('-')[0]]+
    [f'{float(r[k])*scale:.2f}' for k,scale in [('final_accuracy',100),('best_accuracy',100),('consumed_budget',1),('modeled_elapsed_time',1)]]
    for r in schedule if not r['method'].startswith('Greedy')])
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
for i,method in enumerate(('Full','Layer-Level')):
    y=[r['final'] for r in ledger if r['method']==method]
    b.errorbar(i,mean(y),yerr=stdev(y),fmt='o',capsize=3,color=['#21639b','#c06119'][i])
b.set(xticks=[0,1],xticklabels=['Matrix','Layer'],xlim=(-.5,1.5),ylabel='Final acc. (%)')
b.set_title('QNLI · 80 rounds',fontsize=8)
fig.savefig(dest/'placement.pdf')
