"""Two corrections to the issued xyz center. This module takes paid inputs only."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'circleaudit'))
import replay
base = replay.base
H = np.array([4, 6, 10])


def external_inputs(center, tube, library, mask):
    c = center[mask]
    p = library['paths'][mask]
    cost = np.nan_to_num(library['costs'][mask], nan=20.).clip(0, 20)
    valid = np.isfinite(p[:, :, 0, 0])
    d = np.where(valid[:, :, None, None], p-c[:, None], 0.)
    v = np.linalg.norm
    mean = d.sum(axis=1)/np.maximum(valid.sum(1), 1)[:, None, None]
    stretch = np.nan_to_num(library['stretches'][mask], nan=1.)
    deviation = v(d[:, :, H], axis=-1)
    spread = v((d-mean[:, None])[:, :, H], axis=-1)
    f = np.stack([cost, cost**2, np.abs(stretch-1)*4,
                  deviation[:, :, 0]/8, deviation[:, :, 2]/16,
                  spread[:, :, 0]/8, spread[:, :, 2]/16], axis=-1)
    z = np.stack([np.ones(len(c)), cost.min(1), np.median(cost, axis=1),
                  spread[:, :, 2].mean(1)/12, v(mean[:, 10],axis=-1)/16,
                  v(c[:, 10]-c[:, 0],axis=-1)/32,
                  v(c[:, 10]-2*c[:, 5]+c[:, 0],axis=-1)/8,
                  np.rad2deg(tube[mask, 10]).mean(1)/5],axis=1)
    return f.clip(-8, 8), z.clip(-8, 8), valid, d


def combine(theta, inputs):
    f,z,valid,d = inputs
    k = f.shape[-1]
    prob = softmax(np.where(valid, f@theta[:k], -1e3),axis=1)*valid
    alpha = expit(z@theta[k:])*valid.any(1)
    mix = np.einsum('nk,nkhj->nhj',prob,d)
    return alpha[:,None,None]*mix, prob, alpha, mix


def fit_attention(inputs, target):
    f,z,valid,d = inputs
    k = f.shape[-1]
    start = np.zeros(k+z.shape[1])
    start[0],start[k] = -1.,-1.
    def objective(theta):
        correction,prob,alpha,mix = combine(theta, inputs)
        error = correction-target
        meters = np.sqrt(np.sum(error**2,axis=-1)+.01)
        derivative = error/meters[:,:,None]/meters.size
        grad_prob = np.einsum('nhj,nkhj->nk',derivative,d-mix[:,None])
        g1 = np.einsum('nk,nkf->f',grad_prob*prob*alpha[:,None],f)
        g2 = (np.einsum('nhj,nhj->n',derivative,mix)*alpha*(1-alpha))@z
        ridge = .012
        return meters.mean()+ridge*np.sum((theta-start)**2), np.r_[g1,g2]+2*ridge*(theta-start)
    solution = minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':140})
    if not np.isfinite(solution.fun) or not solution.success:
        raise RuntimeError(solution.message)
    return solution.x


def local_inputs(paid, center, evaluate):
    """Store every issued intermediate center. Retrieve only completed paid residuals."""
    users = [[] for _ in range(16)]
    laps = [base.Lap() for _ in users]
    delta = np.zeros((len(paid), 2, 21, 3))
    features = np.zeros((len(paid), 2, 8))
    for i,(uid, obs, *_) in enumerate(paid):
        hist = users[uid]
        base.append_fix(hist, laps[uid], obs, center[i])
        if not evaluate[i]:
            continue
        ts,rs,res,ends = base.memory(hist)
        vs = replay.visit_extension(hist,rs,res,ends)
        if not (ts or vs):
            continue
        q = hist[-1]
        def frame(fix):
            return (fix.center[H]-fix.center[0])@fix.axes.T
        qshape = frame(q)
        similarity = {j:float(np.exp(-.5*min(12.,np.mean(np.linalg.norm(frame(hist[j])-qshape,axis=1))/8.)**2))
                      for j in (ts.keys()|vs.keys())}
        for flavor in range(2):
            def weights(mapping):
                return base.weights({j:s*(similarity[j] if flavor else 1.) for j,s in mapping.items()},ends)
            w = base.both(weights(ts),weights(vs),ends)
            js = list(w)
            r = np.stack([res[j][H] for j in js])
            dis = np.linalg.norm(r-np.median(r,axis=0),axis=-1).mean(1)
            if flavor and len(js)>=3:
                for j,dist in zip(js,dis):
                    w[j] *= min(1.,(2.+np.median(dis))/(2.+dist))
            delta[i,flavor] = base.corrected(center[i],w,res)-center[i]
            features[i,flavor] = [len(js)/4.,sum(w.values()),sum(w[j] for j in js if j in vs),
                np.mean([similarity[j] for j in js]), dis.mean()/8.,
                np.linalg.norm(delta[i,flavor,H],axis=-1).mean()/4.,
                np.linalg.norm(qshape[-1])/32., abs(q.motion[2])/3.]
    return delta,features.clip(0,10)


def fit_utility(x,y):
    x = np.column_stack([np.ones(len(x)),x])
    def objective(theta):
        z = x@theta
        ridge = .02*np.r_[0.,np.ones(len(theta)-1)]
        return np.mean(np.logaddexp(0,z)-y*z)+np.sum(ridge*theta**2), (expit(z)-y)@x/len(y)+2*ridge*theta
    if not len(y):
        raise ValueError('no settled residual training examples')
    fit = minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def local_predict(center, prop, theta, config):
    flavor, strength, threshold = config
    delta,features = prop
    x = features[:,flavor]
    prob = expit(theta[flavor,0]+x@theta[flavor,1:])
    return center+strength*delta[:,flavor]*(prob>=threshold)[:,None,None]
