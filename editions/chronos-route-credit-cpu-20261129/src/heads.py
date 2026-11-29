"""Grouped out-of-fold survival estimates, two-level candidate prior and paid-evidence gates."""
from settings import *
from signals import GRID,HOLDS,PROBES,issue,reweight
from scipy.optimize import minimize
from scipy.special import expit,softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import pickle
import numpy as np

def survival_model(x,life):
    # One model uses horizon as a feature with monotone constraint across horizons.
    h=HOLDS[1:]
    X=np.column_stack([np.repeat(x,len(h),axis=0),np.tile(h,len(x))])
    model=HistGradientBoostingClassifier(max_iter=55,max_leaf_nodes=12,min_samples_leaf=40,
        monotonic_cst=[0]*x.shape[1]+[-1],random_state=7)
    return model.fit(X,(np.asarray(life)[:,None]>=h).ravel())

def s0(model,x):
    x=np.atleast_2d(x);h=HOLDS[1:]
    matrix=np.column_stack([np.repeat(x,len(h),axis=0),np.tile(h,len(x))])
    return np.column_stack([np.ones(len(x)),model.predict_proba(matrix)[:,1].reshape(len(x),-1)])

def fit_prior(items,surv,life,side):
    # Each row contributes equal loss across the positive horizons.
    ids=[i for i,r in enumerate(items) if len(r[side]['lives'])]
    if not ids:raise ValueError('no eligible archive continuations in training')
    sel=[items[i][side] for i in ids]
    k=max(len(v['lives']) for v in sel)
    xs=np.zeros((len(sel),k,7)); ls=np.zeros((len(sel),k)); valid=np.zeros((len(sel),k),bool)
    z=np.column_stack([np.ones(len(sel)),np.array([v['z'] for v in sel])])
    for j,v in enumerate(sel):
        n=len(v['lives']);xs[j,:n]=v['x'];ls[j,:n]=v['lives'];valid[j,:n]=True
    b=(ls[:,:,None]>=HOLDS[None,None,1:]).astype(float)
    base=surv[ids,1:]
    y=(life[ids,None]>=HOLDS[None,1:]).astype(float)
    def objective(params):
        pi=softmax(np.where(valid,xs@params[:7],-np.inf),axis=1)
        a=expit(z@params[7:])
        mix=np.einsum('nk,nkh->nh',pi,b)
        d=(base+a[:,None]*(mix-base)-y)
        grad=2*d/d.size
        gate=z.T@((grad*(mix-base)).sum(axis=1)*a*(1-a))
        logits=(grad[:,None,:]*(b-mix[:,None,:])).sum(axis=2)*(a[:,None]*pi)
        weights=np.einsum('nk,nkf->f',logits,xs)
        return float((d*d).mean()+.0001*(params@params)),np.r_[weights,gate]+.0002*params
    sol=minimize(objective,np.zeros(7+z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':120})
    if not np.isfinite(sol.fun):raise ValueError(sol.message)
    return sol.x

def prior(v,params):
    if len(v['lives'])==0:return np.ones(1)
    pi=softmax(v['x']@params[:7])
    a=np.clip(expit(np.r_[1.,v['z']]@params[7:]),1e-5,1-1e-5)
    return np.r_[1-a,a*pi]

def utility(d,L,lam=9.):
    ages=np.array([2,3,5]);a=np.maximum(d-ages,0.);truth=np.maximum(L-ages,0.)
    return np.mean(np.maximum(truth-a,0)+lam*np.maximum(a-truth,0))

def warning_x(row,side,arm,pre,prop,s):
    v=row[side]
    z=v['z'] if 'E' in arm else np.zeros_like(v['z'])
    credit=np.max(abs(v['credit']),initial=0.) if 'P' in arm else 0.
    return np.r_[row['f'],z,credit,v['support'],pre,pre-prop,s[1:]]

def decision(row,native,side,arm,params,beta,gate,threshold,lam=9.):
    v=row[side];s=np.interp(PROBES,HOLDS,native)
    w=prior(v,params) if 'E' in arm else np.ones(1)
    lives=v['lives'] if 'E' in arm else []
    post=reweight(w,v['credit'],beta) if 'P' in arm else w
    pre=issue(s,lives,post,lam)
    prop=min(pre,v['cap'])
    gx=warning_x(row,side,arm,pre,prop,native)
    probability=0.
    if 'W' in arm and prop<pre and gate is not None:
        probability=float(gate.predict_proba(gx[None])[0,1])
    applied='W' in arm and prop<pre and probability>=threshold
    return dict(hold=prop if applied else pre,pre=pre,proposal=prop,gate_p=probability,applied=applied,prior=w,posterior=post,gate_features=gx)

def load_inputs(keys):
    import gzip
    rows=[];ys=[];groups=[]
    for key in keys:
        with gzip.open(ROOT/'panels'/f'{key}.pkl.gz','rb') as f:r=pickle.load(f)['rows']
        lab=pickle.loads((ROOT/'prefixes'/key/'evaluation.pkl').read_bytes())
        for row,y in zip(r,lab,strict=True):
            if y is None:continue
            # Drop full packets from the compact fitting data.
            sample={k:v for k,v in row.items() if k not in ('time','space')}
            for side in ('time','space'):sample[side]={k:v for k,v in row[side].items() if k!='packet'}
            rows.append(sample);ys.append(y[0]);groups.append(int(key.split('-')[1]))
    return rows,np.array(ys),np.array(groups)

def fit_heads(train_keys,cal_keys):
    tr,y,g=load_inputs(train_keys)
    ca,cy,cg=load_inputs(cal_keys)
    X=np.stack([r['f'] for r in tr]);cx=np.stack([r['f'] for r in ca])
    folds=g%4
    oof=np.zeros((len(tr),8))
    for f in range(4):
        train=folds!=f
        oof[~train]=s0(survival_model(X[train],y[train]),X[~train])
    model=survival_model(X,y); cs=s0(model,cx)
    out=dict(model=model,side={})
    for side in ('time','space'):
        prior_params=fit_prior(tr,oof,y,side)
        # Upstream fusion used to train a gate is also fitted on other seed families.
        oof_params={f:fit_prior([r for i,r in enumerate(tr) if folds[i]!=f],oof[folds!=f],y[folds!=f],side) for f in range(4)}
        # Calibrate P on held-out pairs. Only rows with nonzero credit can distinguish beta.
        active=[i for i,r in enumerate(ca) if np.any(r[side]['credit'])]
        choices=[]
        for b in (0.,.5,1.):
            cost=sum(utility(decision(ca[i],cs[i],side,'EP',prior_params,b,None,1.)['pre'],cy[i]) for i in active)
            choices.append((cost,b))
        beta=min(choices)[1]
        gx=[];gy=[]
        for i,row in enumerate(tr):
            if row[side]['cap']>=10:continue
            for arm in ('A','E','EP'):
                a=decision(row,oof[i],side,arm,oof_params[folds[i]],beta,None,1.)
                if a['proposal']<a['pre']:
                    gx.append(a['gate_features']);gy.append(int(utility(a['proposal'],y[i])<utility(a['pre'],y[i])))
        gate=None;threshold=1.
        if len(set(gy))==2:
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            gate=make_pipeline(StandardScaler(),LogisticRegression(max_iter=250,random_state=7)).fit(gx,gy)
            costs=[]
            for t in (.25,.5,.75,1.):
                total=0.
                for i,row in enumerate(ca):
                    if row[side]['cap']<10:
                        for arm in ('AW','EW','EPW'):
                            a=decision(row,cs[i],side,arm,prior_params,beta,gate,t)
                            total+=utility(a['hold'],cy[i])-utility(a['pre'],cy[i])
                costs.append((total,-t))
            threshold=-min(costs)[1]
        out['side'][side]=dict(params=prior_params,beta=beta,gate=gate,threshold=threshold,training_proposals=len(gy),beneficial=sum(gy),calibration_with_credit=len(active))
    # The warning decision and utility label are identical in both views. If one
    # view has no two-class sample, share the other measured gate as specified.
    for side,other in [('space','time'),('time','space')]:
        a,b=out['side'][side],out['side'][other]
        if a['gate'] is None and b['gate'] is not None:
            a['gate']=b['gate'];a['threshold']=b['threshold'];a['warning_training_source']=other
    return out
