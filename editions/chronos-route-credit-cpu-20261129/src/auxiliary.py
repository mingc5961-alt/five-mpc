from settings import *
from signals import *
from heads import *
from panels import unpack,Library
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.special import expit,softmax
from functools import lru_cache
import pickle,time
import numpy as np

def descriptor_shape(p,t):
    t=(t-t[-1])/(t[-1]-t[0])
    oriented=(p-p[-1])@basis(p[-1]-p[-2]).T
    return interp(np.linspace(-1.,0.,4),t,oriented)[:3].ravel()

def learn_representation():
    X=[]
    for key in [f'fit-{i:02d}-{c}' for i in range(32) for c in ('R16','M8')]:
        h=[[] for _ in range(16)]
        for u,o,*_ in pickle.loads((ROOT/'prefixes'/key/'paid.pkl').read_bytes()):
            h[u].append(o)
            if len(h[u])>=4 and len(h[u])%3==0:
                pts=h[u][-4:];X.append(descriptor_shape(np.stack([v.position for v in pts]),np.asarray([v.t for v in pts])))
    scaler=StandardScaler().fit(X)
    pca=PCA(n_components=5,whiten=True,random_state=7).fit(scaler.transform(X))
    # Distance between projected prefix embeddings only needs the linear part.
    matrix=(pca.components_/scaler.scale_[None,:])/np.sqrt(np.maximum(pca.explained_variance_,1e-7))[:,None]
    import io
    data=io.BytesIO()
    np.save(data,matrix,allow_pickle=False)
    write(ROOT/'models/prefix-projection.npy',data.getvalue())
    return matrix

def fit_controls():
    keys=[f'fit-{i:02d}-{c}' for i in range(32) for c in ('R16','M8')]
    rows,y,g=load_inputs(keys);heads=pickle.loads((ROOT/'models/life.pkl').read_bytes())
    X=np.stack([r['f'] for r in rows]);base=np.zeros((len(X),8))
    for f in range(4):
        use=g%4!=f;base[~use]=s0(survival_model(X[use],y[use]),X[~use])
    ix=[i for i,r in enumerate(rows) if len(r['space']['lives'])]
    rows=[rows[i] for i in ix];target=y[ix,None]>=HOLDS[None,1:];baseline=base[ix,1:]
    k=max(len(r['space']['lives']) for r in rows);n=len(rows)
    x=np.zeros((n,k,7));valid=np.zeros((n,k),bool);hits=np.zeros((n,k,7))
    z=np.column_stack([np.ones(n),np.stack([r['space']['z'] for r in rows])])
    for i,r in enumerate(rows):
        v=r['space'];m=len(v['lives']);valid[i,:m]=True;x[i,:m]=v['x'];hits[i,:m]=(v['lives'][:,None]>=HOLDS[None,1:])
    out={}
    for mode in ('scalar','candidate','joint','blind'):
        def loss(par):
            if mode=='blind':
                f=X[ix,:8];mult=2*expit(f@par[:8]+par[8])
                pred=baseline**mult[:,None]
            else:
                raw=np.where(valid,x@par[:7],-np.inf)
                if mode=='joint':
                    ww=softmax(np.column_stack([np.zeros(n),raw+(z@par[7:])[:,None]]),axis=1)
                    pred=ww[:,:1]*baseline+np.einsum('nk,nkh->nh',ww[:,1:],hits)
                else:
                    pi=softmax(np.where(valid,0.,-np.inf) if mode=='scalar' else raw,axis=1)
                    alpha=expit(par[7]) if mode=='scalar' else .5
                    pred=(1-alpha)*baseline+alpha*np.einsum('nk,nkh->nh',pi,hits)
            return np.mean((pred-target)**2)+1e-4*(par@par)
        dim={'scalar':8,'candidate':7,'joint':16,'blind':9}[mode]
        # Analytic fusion gradients are used by the primary model. Use a fixed
        # family-balanced subsample for the slower sensitivity heads if needed.
        if mode=='joint':
            # Joint softmax derivatives on the same full training set.
            def obj(par):
                raw=x@par[:7]+(z@par[7:])[:,None]
                w=softmax(np.column_stack([np.zeros(n),np.where(valid,raw,-np.inf)]),axis=1)
                p=w[:,:1]*baseline+np.einsum('nk,nkh->nh',w[:,1:],hits)
                d=2*(p-target)/p.size
                grad=w[:,1:]*(d[:,None,:]*(hits-p[:,None,:])).sum(axis=2)
                return np.mean((p-target)**2)+1e-4*(par@par),np.r_[np.einsum('nk,nkf->f',grad,x),z.T@grad.sum(1)]+2e-4*par
            opt=minimize(obj,np.zeros(dim),jac=True,method='L-BFGS-B',options={'maxiter':80})
        else:opt=minimize(loss,np.zeros(dim),method='L-BFGS-B',options={'maxiter':50})
        out[mode]=opt.x
    write(ROOT/'models/control-priors.pkl',pickle.dumps(out))
    return out

@lru_cache
def params():return pickle.loads((ROOT/'models/control-priors.pkl').read_bytes())
def fusion_holds(row,native):
    v=row['space'];model=params();n=len(v['lives'])
    curve=np.interp(PROBES,HOLDS,native)
    out={}
    for mode,label in [('scalar','单一标量门'),('candidate','仅候选自适应'),('joint','联合K+1归一化'),('blind','屏蔽旧后续')]:
        p=model[mode]
        if mode=='blind':
            mult=2*expit(row['f'][:8]@p[:8]+p[8]);out[label]=issue(curve**mult,[],np.ones(1));continue
        if not n:w=np.ones(1)
        elif mode=='joint':w=softmax(np.r_[0.,v['x']@p[:7]+np.r_[1.,v['z']]@p[7:]])
        else:
            a=expit(p[7]) if mode=='scalar' else .5
            pi=np.ones(n)/n if mode=='scalar' else softmax(v['x']@p[:7])
            w=np.r_[1-a,a*pi]
        out[label]=issue(curve,v['lives'],w)
    rep=row.get('representation')
    if rep is not None:
        if rep:
            w=np.r_[.5,.5*softmax(-np.array([a.cost for a in rep]))]
        else:w=np.ones(1)
        out['学习表示普通融合']=issue(curve,[a.life for a in rep],w)
    return out
