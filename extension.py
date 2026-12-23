"""Compare fixed budgets with index ties and three shared random tie orders."""

from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'C1_PAA_Final_Robustness'))
from run_margin import margin_scores
from budget_and_mechanism import *
from restore_arrays import restore_arrays
out=root/'extension'
out.mkdir(exist_ok=True)
def case(name,seed):
    x,y,wx,wy,test,truth=prepare(name,seed)
    initial,lists,sizes=initial_clusters(x,y,quotas(y,max(2*len(np.unique(y)),round(.1*len(x)))),seed)
    cache=cdist(wx,x[initial],metric='sqeuclidean').astype('float32')
    n,e=initial_statistics(cache,y[initial],wy)
    m=margin_scores(cache,y[initial])
    mean=lambda a:np.divide(a,n,out=np.zeros(len(n)),where=n>0)
    scores=dict(c1=e,error_rate=mean(e),witness_count=n,cluster_size=sizes,margin=m,mean_margin=mean(m))
    ranks=rankings(n,e,sizes,seed)
    options=sum(len(a)-1 for a in lists)
    B=sum(len(lists[j])-1 for j in ranks['c1'][:80])
    with np.load(OLD_RESULTS/('e1' if name in E1 else 'e2')/f'{name}_{seed}.npz') as h:
        assert np.array_equal(initial,h['initial'])
        for k,r in ranks.items():
            assert np.array_equal(r,h[k+'_rank'])
            assert np.array_equal(fixed_search(x,y,wx,wy,initial,lists,cache,r,B)[0],h[k+'_indices'])
    for tie in range(4):
        perm=np.random.default_rng([20261223,seed,tie]).permutation(len(n)) if tie else np.arange(len(n))
        for k,a in dict(**scores,random=None).items():
            if k=='random' and tie:continue
            r=ranks[k] if a is None else perm[stable_descending(a[perm])]
            for b in ([512] if 'margin' in k else [256,512]):
                idx,sw,v,err=fixed_search(x,y,wx,wy,initial,lists,cache,r,b)
                pred=KNeighborsClassifier(n_neighbors=1,algorithm='brute',n_jobs=1).fit(x[idx],y[idx]).predict(test)
                yield dict(dataset=name,seed=seed,budget=b,tie=tie,method=k,macro_f1=f1_score(truth,pred,average='macro',zero_division=0),accuracy=accuracy_score(truth,pred),swaps=sw,active_slots=len(v),final_witness_errors=err,B=B,options=options,zero=np.mean(e==0),boundary=int(e[ranks['c1'][79]]==e[ranks['c1'][80]]))
def listcase(d,s):
    frame=pd.DataFrame(case(d,s))
    frame.to_csv(out/f'{d}_{s}.csv',index=False)
    return d,s
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    restore_arrays(root)
    with ProcessPoolExecutor(3) as pool:
        tasks=[pool.submit(listcase,d,s) for d in E1+E2 for s in SEEDS if not (out/f'{d}_{s}.csv').exists()]
        for task in tasks:print(task.result(),flush=True)
