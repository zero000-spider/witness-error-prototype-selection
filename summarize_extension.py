"""Check archived scores and compute paired macro F1 differences in percentage points."""

import pandas as pd,numpy as np
from pathlib import Path
p=Path('extension')
a=pd.concat([pd.read_csv(f) for f in sorted(p.glob('*_*.csv'))])
keys=['dataset','seed','budget','method']
old=pd.read_csv('C1_PAA_Final_Validation/results/fixed_per_seed.csv')
stable=a.query('tie==0')
z=old.merge(stable,on=keys,validate='one_to_one')
assert len(z)==200 and len(a)==1890
for k in ['macro_f1','accuracy','swaps','active_slots','final_witness_errors']:
    assert np.allclose(z[k+'_x'],z[k+'_y'],atol=1e-12,rtol=0),k
print('verified',len(z),a.zero.mean(),a.boundary.mean(),(a.B/a.options).agg(['min','max']))
w=a.pivot(index=['dataset','seed','budget','tie'],columns='method',values='macro_f1')
w['random']=w['random'].groupby(level=[0,1,2]).transform('first')
d=w.rsub(w.c1,axis=0).drop(columns='c1')*100
d.to_csv('paired_extension.csv')
rows=[]
for (ds,b),g in d.groupby(level=[0,2]):
    for mode,x in [('stable',g.xs(0,level=3)),('shuffled',g[g.index.get_level_values(3)>0].groupby(level=1).mean())]:
        for k,v in x.dropna(axis=1).items():
            assert len(v)==5
            lo,hi=np.quantile(np.array(v)[np.indices((5,)*5).reshape(5,-1)].mean(0),[.025,.975])
            rows.append([ds,b,mode,k,v.mean(),lo,hi])
r=pd.DataFrame(rows,columns=['dataset','budget','ties','against','pp','low','high'])
r.to_csv('summary_extension.csv',index=False)
print(r.groupby(['budget','ties','against']).pp.mean().unstack().round(3).to_string())
print(r.query("budget==512 and ties=='stable'").pivot(index='dataset',columns='against',values='pp').round(3).to_string())
s=pd.read_csv('C1_Decisive_Validation/results/rank_similarity.csv').query("left=='c1' and right=='error_rate'")
print(s[['rank_spearman_with_tiebreak','active_visit_jaccard','prototype_jaccard']].mean())
