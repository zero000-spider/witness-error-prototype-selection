"""Compare five witness-selected initializations with the 512-evaluation search."""

from extension import *
from sklearn.metrics import recall_score
def trial(ds,s):
    x,y,w,v,t,u=prepare(ds,s)
    q=quotas(y,max(2*len(np.unique(y)),round(.1*len(x))))
    def init(seed):
        i,l,_=initial_clusters(x,y,q,seed)
        c=cdist(w,x[i],metric='sqeuclidean').astype('float32')
        return i,l,c
    for method in ('c1','restart5'):
        start=perf_counter()
        if method=='c1':
            i,l,c=init(s)
            n,e=initial_statistics(c,y[i],v)
            a=fixed_search(x,y,w,v,i,l,c,stable_descending(e),512)[0]
        else:
            best=np.inf
            for j in range(5):
                i,l,c=init(s+10000*j)
                loss=np.count_nonzero(y[i[c.argmin(1)]]!=v)
                if loss<best:best,a=loss,i
        seconds=perf_counter()-start
        pred=KNeighborsClassifier(n_neighbors=1,algorithm='brute',n_jobs=1).fit(x[a],y[a]).predict(t)
        score=f1_score(u,pred,average='macro')
        if method=='c1':
            old=pd.read_csv(out/f'{ds}_{s}.csv').query("budget==512 and tie==0 and method=='c1'")
            assert abs(score-old.macro_f1.iloc[0])<1e-12
        for label,r in zip(np.unique(u),recall_score(u,pred,average=None)):
            yield [ds,s,method,len(a),seconds,score,label,r]
pd.DataFrame([row for ds in E2 for s in SEEDS for row in trial(ds,s)],columns=['dataset','seed','method','capacity','seconds','f1','label','recall']).to_csv('restart.csv',index=False)
