"""Render the fixed-client diagnostic from unrounded paired gains."""
from pathlib import Path
import csv
from statistics import mean, stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root/'probe_ledger.csv').open()))
assert len(rows) == 45 and all(r['feasible']=='True' for r in rows)
g = {(int(r['seed']),int(r['client']),r['method']):float(r['gain']) for r in rows}
seeds = range(2024,2027)
assert set(g)=={(s,i,m) for s in seeds for i in range(5) for m in ('Matrix','Layer','V')}
plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.linewidth':.6})
fig,(left,b,c) = plt.subplots(1,3,figsize=(6.25,1.88),gridspec_kw={'width_ratios':[1.1,1.45,1.45]})
fig.subplots_adjust(left=.018,right=.996,top=.84,bottom=.17,wspace=.52)
blue = '#21639b'
for x,label in [(0,'Layer'),(4.2,'V-only')]:
    for i in range(12):
        for j in range(3):
            active = i%3==0 if x==0 else j==2
            left.scatter(x+j,i,s=18,marker='s',color=blue if active else '#dee5eb')
    left.text(x+1,-1.75,label,ha='center',va='center')
    for j,h in enumerate('QKV'):
        left.text(x+j,12.6,h,ha='center',va='center')
left.set(xlim=(-.8,7),ylim=(11.6,-2.7))
left.axis('off')
left.set_title('Illustrative',fontsize=10)
for ax,m,color,dark,limits,ticks,expect,wins in [
 (b,'Layer',blue,'#103a60',(-60,800),[0,200,400,600,800],[202.30,391.47,237.85,277.21,100.54],14),
 (c,'V','#c06119','#913c05',(-10,65),[0,20,40,60],[1.63,17.37,4.56,7.86,8.37],9)]:
    ax.axhline(0,ls='--',color='#89959b',lw=.7)
    means=[]
    positive=0
    for s in seeds:
        y=[1e6*(g[s,i,'Matrix']-g[s,i,m]) for i in range(5)]
        assert limits[0]<=min(y)<=max(y)<=limits[1]
        means.append(mean(y))
        positive+=sum(v>0 for v in y)
        ax.scatter([s+.13*i for i in (-3,-2,-1,1,2)],y,s=14,facecolors='none',edgecolors=color,lw=.9,zorder=3)
        ax.scatter(s,mean(y),s=19,marker='D',color=dark,zorder=4)
    stats=[round(v,2) for v in means+[mean(means),stdev(means)]]
    print(m,stats,positive)
    assert stats==expect and positive==wins
    ax.set(xlim=(2023.48,2026.52),ylim=limits,yticks=ticks,xticks=list(seeds))
    ax.set_xticklabels(list(seeds))
    ax.set_title('Matrix − '+('Layer' if m=='Layer' else 'V-only'),fontsize=10)
    ax.set_ylabel('CE reduction difference (×10⁻⁶)',labelpad=1,fontsize=8)
    ax.tick_params(length=2,pad=2)
    ax.spines[['right','top']].set_visible(False)
fig.savefig(root.parent/'placement.pdf')
