# Paired scene-bootstrap 95% intervals (2,000 resamples) for nuScenes planning ablations vs the reference run; writes results/present/plan_ablation_ci.json
import numpy as np, pickle, json, sys
A='/home1/irteam/data-vol1/src/HiP-AD/results/present/abl'
infos=pickle.load(open('/home1/irteam/data-vol1/github/PseudoLanguage-WAM/data/infos/nuscenes_infos_val.pkl','rb'))['infos']
def per(v,sel):
    z=np.load(f'{A}/{v}/plan_persample.npz'); s=z['sel_'+sel]; n=np.arange(len(s))
    L=z['L2'][n,s]; C=z['col'][n,s].astype(float)
    l2=np.stack([L[:,:k].mean(1) for k in (2,4,6)],1).mean(1); col=np.stack([C[:,:k].mean(1) for k in (2,4,6)],1).mean(1)
    return z['idx'],l2,col
idx,l2r,cr=per('ref','splat')
print('ref check L2',l2r.mean(),'col%',cr.mean()*100)
sc=np.array([infos[i]['scene_token'] for i in idx]); us,inv=np.unique(sc,return_inverse=True)
rng=np.random.default_rng(20261219); B=2000
W=np.stack([np.bincount(rng.integers(0,len(us),len(us)),minlength=len(us)) for _ in range(B)])  # scene weights
cnt=np.bincount(inv,minlength=len(us))
def ci(d):
    s=np.bincount(inv,weights=d,minlength=len(us)); m=(W@s)/(W@cnt); return d.mean(),np.percentile(m,2.5),np.percentile(m,97.5)
rows={}
for name,(v,sel) in {'B1 none':('ref','none'),'B2 occ':('ref','occ'),'B3 box':('ref','box'),'B6 oracle':('ref','oracle'),
  'A1 off':('off','splat'),'A1p off_all':('off_all','splat'),'A2 shuffle':('shuffle','splat'),'A4 det':('off_det','splat'),'A4 map':('off_map','splat'),'A4 plan':('off_plan','splat'),
  'B-O k_off':('k_off','splat'),'B-F no_future':('no_future','splat'),'B-P no_prior':('no_prior','splat'),'B5 off oracle':('off','oracle')}.items():
    i2,l2,c=per(v,sel); assert (i2==idx).all()
    a=ci(l2-l2r); b=ci((c-cr)*100)
    rows[name]=dict(L2=l2.mean(),col=c.mean()*100,dL2=a,dcol=b)
    print(f'{name:14s} L2 {l2.mean():.3f} dL2 {a[0]:+.3f} [{a[1]:+.3f},{a[2]:+.3f}]  col {c.mean()*100:.3f} dcol {b[0]:+.3f} [{b[1]:+.3f},{b[2]:+.3f}]')
json.dump(rows,open(f'{A}/../plan_ablation_ci.json','w'),indent=1,default=float)
