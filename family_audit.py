"""Retrospective family holdout on archived NF telemetry only. No live network."""
import json, sys
from pathlib import Path
import numpy as np
from experiments.distributed_5g import per_type_replay as p
from experiments.distributed_5g.per_type_detector import PerTypeModel, ProfileModel, shape_panel

omit = sys.argv[1]
assert omit in ('G','S5','full')
train = [90201,90202,90401,90402,90405]
cal = [90203,90406,90407]
test = [90301,90302,90303,90409,90410,91301,91302,91303]
assert len(set(train+cal+test)) == 16
p.SCENARIOS = tuple(s for s in p.SCENARIOS if s != omit)

def load(seed):
    o=p.Observations(Path('data')/str(seed))
    c=o.capture
    labels=o.annotated()
    assert c.seed==seed
    return c,labels,c.local|o.loss

def split(labels):
    ok=~(labels==omit).any(1)
    if omit!='full': assert not ok.all()
    return [slice(i,j) for i,j in zip(np.flatnonzero(ok & ~np.r_[False,ok[:-1]]),
                                        np.flatnonzero(ok & ~np.r_[ok[1:],False])+1)]

xs=[];ys=[];sets=[]
for seed in train:
    c,l,f=load(seed)
    # The whole 32-NF time slice is excluded. Negative sentinels only reset
    # profile matching, never enter the graph model or count as normal.
    q=np.full_like(c.values[:,:,0],-1.,dtype=float)
    a=np.zeros_like(c.allowed)
    z=np.full(l.shape,'MASK',dtype=object)
    for s in split(l):
        q[s]=c.values[s,:,0]; a[s]=c.allowed[s]; z[s]=l[s]
        use=~(f[s]|a[s]) & np.isin(l[s],['N1','G','S5'])
        xs.append(shape_panel(c.values[s])[use])
        ys.append(l[s][use])
    assert not (z==omit).any()
    sets.append((q,a,z))
prof=ProfileModel.fit(sets)
clf=p.HistGradientBoostingClassifier(learning_rate=.075,max_iter=190,max_leaf_nodes=23,
    min_samples_leaf=18,l2_regularization=2.,early_stopping=False,random_state=731)
y=np.concatenate(ys)
assert not (y==omit).any()
clf.fit(np.concatenate(xs),y!='N1',sample_weight=np.where(y=='S5',42.,np.where(y=='G',32.,1.)))
del xs
model=PerTypeModel(clf,prof,1.,1.,tuple(train),tuple(cal))
panels=[]
for seed in cal:
    c,l,f=load(seed)
    parts=split(l)
    keep=np.concatenate([np.arange(len(l))[s] for s in parts])
    raw,single,group,support=[np.concatenate(x) for x in zip(*[model.raw_panel(c.values[s],c.allowed[s]) for s in parts])]
    assert not (l[keep]==omit).any()
    panels.append((raw,single,group,support,c.allowed[keep],f[keep],l[keep]))
rules=[]
for w in (0.,.65,1.):
    model.support_weight=w
    pop=[((np.where(a,-1.,model.corroborated_graph(r,b)),u,v),f,l) for r,u,v,b,a,f,l in panels]
    cuts,quality=p.operating_point(pop)
    rules.append((w,cuts,quality))
print('FIXED',omit,len(prof.paths),len(prof.cohorts),rules,flush=True)
rows=[]
for seed in test:
    c,l,f=load(seed)
    r,u,v,b=model.raw_panel(c.values,c.allowed)
    for w,cuts,quality in rules:
        model.support_weight=w
        model.graph_cut,model.profile_cut,model.cohort_cut=cuts
        g=model.corroborated_graph(r,b)
        pred=model.decide(f,np.zeros_like(f),c.allowed,g,u,v)
        n=l=='N1'
        def count(x):return int(x.sum())
        row=dict(seed=seed,w=w,fp=count(pred&n),normal=count(n),tp=count(pred&~n),positive=count(~n))
        for t in ('G','S5'):
            mask=l==t
            for key,sel in [('n',mask),('hit',mask&pred),('zero',mask&(b==0)),
                            ('fixed',mask&f),('hit_zero',mask&pred&(b==0))]:
                row[t+'_'+key]=count(sel)
        rows.append(row)
for w,_,_ in rules:
    sub=[r for r in rows if r['w']==w]
    total={k:sum(r[k] for r in sub) for k in rows[0] if k not in ('seed','w')}
    print('TOTAL',omit,w,total,'maxFPR',max(r['fp']/r['normal'] for r in sub),flush=True)
Path('audit-'+omit+'.json').write_text(json.dumps(dict(omit=omit,settings=rules,rows=rows),indent=2))
