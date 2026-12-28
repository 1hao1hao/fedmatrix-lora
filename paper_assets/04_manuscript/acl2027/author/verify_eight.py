"""Read only the archived ledgers. Generate the paired table and report scheduling rows."""
import csv
from pathlib import Path
from statistics import mean, stdev
from collections import Counter

here=Path(__file__).resolve().parent
repo=here.parents[3]
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

main=read(here/'main.csv')
gaps=[]
for task in ['mnli','qnli','qqp','sst2']:
    for split in ['dirichlet:1.0','iid']:
        if task=='mnli' and split!='iid':
            continue
        scores={r['method']:100*float(r['logged_final']) for r in main
                if r['dataset']==task and r['distribution']==split and r['method']!='Fed-HeLLo'}
        fm=scores.pop('Ours-FIM')
        gaps.append(round(fm-max(scores.values()),2))
        if task=='sst2' and split=='iid':
            assert scores['Uniform allocation']==scores['HETLoRA-style']==93
        if task in ('qnli','sst2') and split!='iid':
            for method in ('Ours-FIM','FedAvg-LoRA homogeneous'):
                r=next(r for r in main if (r['dataset'],r['distribution'],r['method'])==(task,split,method))
                trace=read(repo/r['raw_result_path'])
                assert len(trace)==80 and float(trace[-1]['Accuracy'])==float(r['logged_final'])
                print(task,method,r['logged_final'],[k for k in trace[0] if 'eval' in k.lower()])
assert gaps==[4.2,3.8,6.2,1.4,1.8,1.2,0]
print('GLUE',gaps)
seeds=['2024','2025','2026']
q=read(here/'qnli.csv')
assert len(q)==6
def values(r):
    slots,visits=map(float,(r['cost'],r['participations']))
    assert abs(slots/visits-float(r['count']))<1e-10
    return slots,visits,slots/visits,float(r['V']),float(r['final']),float(r['best'])
pairs={(r['seed'],r['method']):values(r) for r in q}
policies=['Full','Layer-Level']
for idx,target in [(4,[14,10.8,13]),(1,[218,56,111])]:
    assert [round(pairs[s,'Full'][idx]-pairs[s,'Layer-Level'][idx],2) for s in seeds]==target
lines=[]
for s in seeds+['Mean']:
    if s=='Mean':
        lines.append(r'\midrule')
    for m,name in zip(policies,['Matrix','Layer']):
        cols=list(zip(*(pairs[k,m] for k in seeds)))
        if s=='Mean':
            slots,visits,ratio,v,acc,best=map(mean,cols)
            sd=stdev(cols[4])
            assert [round(x,2) for x in (slots,visits,ratio,v,acc,sd,best)]==(
                [4799,723.33,6.64,95.83,76.07,.92,76.87] if m=='Full' else [4800,595,8.15,33.33,63.47,.81,65.8])
            visits=f'{visits:.2f}'
            final=rf'${acc:.2f}\pm {sd:.2f}$'
        else:
            slots,visits,ratio,v,acc,_=pairs[s,m]
            visits=f'{visits:.0f}'
            final=f'{acc:.2f}'
        lines.append(f'{s} & {name} & {slots:,.0f} & {visits} & {ratio:.2f} & {v:.2f} & {final} '+r'\\')
sched=[r for r in read(repo/'paper_assets/05_figures/scheduler_ablation_20261115/run_ledger.csv')
       if r['method'] in ('Full','Random-Schedule')]
assert len(sched)==18
signs=Counter()
deltas=[]
for task,expected in zip(['qnli','sst2','qqp'],[63.1,62.3,60.6]):
    def get(method,key):
        lookup={r['seed']:float(r[key]) for r in sched if r['method']==method and r['dataset']==task}
        return [lookup[s] for s in seeds]
    result=[]
    for method in ['Full','Random-Schedule']:
        times=get(method,'modeled_elapsed_time')
        acc=get(method,'final_accuracy')
        result.append((times,acc,mean(get(method,'best_accuracy'))))
        print(task,method,round(mean(get(method,'consumed_budget'))),f'{100*mean(acc):.2f}',round(mean(times)))
    (t,a,b),(u,c,d)=result
    assert all(x<y for x,y in zip(t,u)) and round(100*(1-mean(t)/mean(u)),1)==expected
    if task!='qqp':
        assert d>b
    signs.update((x>y)-(x<y) for x,y in zip(a,c))
    deltas.append(round(100*(mean(a)-mean(c)),2))
assert signs=={1:5,0:2,-1:2} and (min(deltas),max(deltas))==(.07,1.27)
print('Joint',signs,deltas)
(here.parent/'placementrows.tex').write_text('\n'.join(lines)+'\n')
