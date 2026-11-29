"""Causal external continuations, paid endpoint settlement and independent-lap evidence."""
from settings import *
from dataclasses import dataclass
from functools import lru_cache
from scipy.spatial import cKDTree
from routeclock.geometry import angles
from routeclock.radio import array_gain
import numpy as np

GRID=np.arange(21)*.5
PROBES=np.arange(501)*.02
HOLDS=np.array([0,.5,1,2,3,5,8,10])
def interp(t,grid,v):
    return np.stack([np.interp(t,grid,col) for col in v.T],axis=-1)

def lifespan(c,truth):
    p=interp(PROBES,GRID,c)
    loss=10*np.log10(1024/array_gain(angles(p),angles(truth),(32,32)))
    bad=np.flatnonzero(loss>3)
    return float(PROBES[max(0,bad[0]-1)]) if len(bad) else 10.

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)

def basis(v):
    axis=unit(np.r_[v[:2],0.])
    return np.array([axis,[-axis[1],axis[0],0.],[0.,0.,1.]])

def descriptor(p,t):
    vel=np.diff(p,axis=0)/np.diff(t)[:,None]
    return np.array([np.linalg.norm(vel[-1,:2]),vel[-1,2],np.linalg.norm(vel[0,:2]),vel[0,2],
        (unit(vel[-1])-unit(vel[0]))@basis(vel[-1])[1]*3])

@lru_cache(128)
def track(k):
    return np.load(ROOT/f'bank/flights/{k:05d}.npy',mmap_mode='r')

class Library:
    def __init__(self,ids):
        self.ids=np.asarray(ids)
        self.dt=read(ROOT/'bank/manifest.json')['dt']
        self.anchors=np.arange(10.,171.,2.)
        desc=[]
        intervals=np.array([-6.,-4.,-2.,0.])
        for i in ids:
            path=track(i)
            pts=path[np.rint((self.anchors[:,None]+intervals)/self.dt).astype(int)]
            v=np.diff(pts,axis=1)/2
            end=v[:,-1]; first=v[:,0]
            n=unit(end[:,:2])
            perp=np.column_stack([-n[:,1],n[:,0],np.zeros(len(n))])
            desc.append(np.column_stack([np.linalg.norm(end[:,:2],axis=1),end[:,2],np.linalg.norm(first[:,:2],axis=1),first[:,2],
                np.sum((unit(end)-unit(first))*perp,axis=1)*3]))
        self.tree=cKDTree(np.concatenate(desc))

    def query(self,history,c,temporal=False,k=8,exhaustive=False,projection=None):
        if len(history)<3:return ()
        h=history[-4:]
        ts=np.array([o.t for o in h])-h[-1].t
        pos=np.stack([o.position for o in h])
        if ts[0]<-10 and len(h)==4:
            ts,pos=ts[1:],pos[1:]
        if ts[0]<-10 or np.min(np.diff(ts))<=0:return ()
        vel=np.diff(pos,axis=0)/np.diff(ts)[:,None]
        if np.linalg.norm(vel[-1,:2])<.5:return ()
        axes=basis(vel[-1])
        if exhaustive:
            pool=range(self.tree.n)
        else:
            _,pool=self.tree.query(descriptor(pos,ts),k=min(64,self.tree.n))
        found=[]
        for idx in np.atleast_1d(pool):
            j,ix=divmod(int(idx),len(self.anchors))
            fid=int(self.ids[j]); anchor=self.anchors[ix]
            curve=track(fid)
            def sample(t):
                v=np.asarray(t)/self.dt
                lo=np.floor(v).astype(int)
                hi=np.minimum(lo+1,len(curve)-1)
                return curve[lo]+(v-lo)[...,None]*(curve[hi]-curve[lo])
            old=sample(anchor+ts)
            ov=np.diff(old,axis=0)/np.diff(ts)[:,None]
            speed=np.linalg.norm(ov[-1,:2])
            if speed<.5:continue
            stretch=np.clip(np.linalg.norm(vel[-1,:2])/speed,.7,1.3)
            if anchor+10*stretch>180 or anchor+ts[0]*stretch<0:continue
            ref=sample(anchor+ts*stretch)
            rb=basis(ref[-1]-ref[-2])
            shape=(ref-ref[-1])@rb.T
            diff=(pos-pos[-1])@axes.T-shape
            speed_error=np.linalg.norm(np.linalg.norm(vel,axis=1)-np.linalg.norm(np.diff(ref,axis=0)/np.diff(ts)[:,None],axis=1))
            cost=speed_error/5 if temporal else speed_error/5+np.sqrt(np.mean(diff**2))/8
            if projection is not None:
                times=ts/(-ts[0]);q=interp(np.linspace(-1.,0.,4),times,diff)[:3].ravel()
                cost+=np.linalg.norm(projection@q)/np.sqrt(len(projection))
            found.append((float(cost),fid,float(anchor),float(stretch),rb))
        candidates=[]; seen=set()
        for cost,fid,anchor,stretch,rb in sorted(found,key=lambda x:x[:3]):
            if fid in seen:continue
            past=track(fid); t=(anchor+PROBES*stretch)/self.dt
            ix=np.floor(t).astype(int)
            nxt=np.minimum(ix+1,len(past)-1)
            future=past[ix]+(t-ix)[:,None]*(past[nxt]-past[ix])
            aligned=(future-future[0])@rb.T@axes+pos[-1]
            path=aligned[::25].copy()
            path.setflags(write=False)
            candidates.append(Candidate((fid,anchor),cost,stretch,path,lifespan(c,aligned),tuple((rb.T@axes).ravel())))
            seen.add(fid)
            if len(candidates)>=k:break
        return tuple(candidates)

@dataclass(frozen=True)
class Candidate:
    key:tuple
    cost:float
    stretch:float
    path:np.ndarray
    life:float
    rotation:tuple

def readonly(v):
    a=np.array(v,copy=True)
    a.setflags(write=False)
    return a

@dataclass(frozen=True)
class Packet:
    t:float
    start:float
    key:str
    center:np.ndarray
    width:np.ndarray
    point:np.ndarray
    heading:np.ndarray
    lap:int
    candidates:tuple

class Lap:
    def __init__(self):
        self.count=0
        self.anchors=[]
        self.next=0
        self.outside=False
    def arrive(self,p,h):
        if not np.any(h):return
        if len(self.anchors)<3:
            if all(np.linalg.norm(p-a)>18 for a,_ in self.anchors):
                self.anchors.append((p.copy(),h.copy()))
                self.outside=len(self.anchors)==3
            return
        a,d=self.anchors[self.next]
        dist=np.linalg.norm(p-a)
        if dist>12:self.outside=True
        if self.outside and dist<=6 and h@d>=np.cos(np.pi/6):
            if self.next==0:self.count+=1
            self.next=(self.next+1)%3
            self.outside=False

def certified(center,obs):
    # 95% Cartesian ellipsoid lies inside a ball; its tangent cone encloses
    # every possible direction even where a linearized direction ellipse fails.
    p=obs.position
    cov=obs.covariance
    if not np.isfinite(cov).all() or not np.allclose(cov,cov.T):return False
    eig=np.linalg.eigvalsh(cov)
    if eig.min()<0:return False
    r=np.sqrt(7.814727904*eig.max())
    length=np.linalg.norm(p)
    if r>=length or length<1:return False
    d=2*np.sin(np.arcsin(r/length)/2)
    delta=(unit(p)-unit(center))[1:]
    # |sin(Nx)|<=1 gives an analytic upper bound on the whole rectangular enclosure.
    bound=1.
    for v in delta:
        lo,hi=sorted((v-d,v+d))
        if np.ceil(lo/2)<=np.floor(hi/2):continue
        den=min(abs(np.sin(np.pi*lo/2)),abs(np.sin(np.pi*hi/2)))
        bound*=min(1.,1/max(32*den,1e-15)**2)
    return bound<10**(-.3)

def settle(packet,obs):
    age=obs.t-packet.t
    if not 0<age<=10:return None
    p=obs.position
    if not np.isfinite(p).all() or np.linalg.norm(p)<1 or not np.isfinite(obs.covariance).all():return None
    cov=obs.covariance
    if not np.allclose(cov,cov.T) or np.linalg.eigvalsh(cov).min()<0:return None
    u=unit(p); jac=(np.eye(3)-np.outer(u,u))[1:]/np.linalg.norm(p)
    W=np.linalg.inv(jac@cov@jac.T+np.eye(2)*1e-6)
    c=interp(age,GRID,packet.center)
    pred=unit(c)[1:]
    y=u[1:]
    lv=(y-pred)@W@(y-pred)
    values=[]
    for a in packet.candidates:
        b=unit(interp(age,GRID,a.path))[1:]
        delta=b-pred
        s=np.clip(lv-(y-b)@W@(y-b),-8.,8.) if delta@W@delta>=1 else 0.
        values.append((a.key,delta,s))
    # Within an indistinguishable connected component share a single credit score.
    links=[{i} for i in range(len(values))]
    for i,(_,v,_) in enumerate(values):
        for j,(_,w,_) in enumerate(values[:i]):
            if (v-w)@W@(v-w)<1:
                group=links[i]|links[j]
                for z in group:links[z]=group
    scores=[(v[0],v[1],float(np.mean([values[j][2] for j in links[i]]))) for i,v in enumerate(values)]
    return dict(end=obs.t,issued=packet.t,endpoint=packet.key+'@'+float(obs.t).hex(),age=age,lap=packet.lap,
        point=packet.point,heading=packet.heading,shape=(unit(c)-unit(packet.center[0]))[1:],
        credit=scores,warning=certified(c,obs),noise=float(np.trace(jac@cov@jac.T)))

def evidence(packet,pool,temporal=False,min_laps=2,kappa=1.,use_age=True,use_shape=True,local=False,phase=False):
    by_lap={}
    for r in pool:
        if r['end']>=packet.start or r['issued']>=packet.start:continue
        if not temporal and ((not local and r['lap']>=packet.lap) or np.linalg.norm(r['point']-packet.point)>20 or r['heading']@packet.heading<np.cos(np.pi/6)):continue
        age=r['age']; c=interp(age,GRID,packet.center)
        shape=(unit(c)-unit(packet.center[0]))[1:]
        if use_shape and np.linalg.norm(shape-r['shape'])>.12:continue
        if phase and abs((packet.t-packet.start)-(r['end']-r['issued']))>2:continue
        age_weight=np.mean(np.exp(-abs(age-np.array([2,3,5])))) if use_age else 1.
        shape_weight=np.exp(-np.linalg.norm(shape-r['shape'])/.04) if use_shape else 1.
        weight=age_weight*shape_weight/(1+100*r['noise'])
        credit=[]
        for a in packet.candidates:
            delta=(unit(interp(age,GRID,a.path))-unit(c))[1:]
            dist=np.array([np.linalg.norm(delta-v) for _,v,_ in r['credit']])
            if len(dist)==0 or dist.min()>.04:credit.append((0.,0.));continue
            sim=np.exp(-dist/.015)*(dist<=.04)
            sc=np.asarray([s for _,_,s in r['credit']])
            credit.append((float(sim@sc/sim.sum()),float(sim.max())))
        key=int(r['issued']//10) if temporal else r['lap']
        by_lap.setdefault(key,{})[r['endpoint']]=(weight,credit,r)
    s=np.zeros(len(packet.candidates))
    for i in range(len(s)):
        vals=[]; weights=[]
        for endpoints in by_lap.values():
            w=np.asarray([v[0]*v[1][i][1] for v in endpoints.values()])
            if w.sum()<=1e-12:continue
            vals.append(np.average([v[1][i][0] for v in endpoints.values()],weights=w))
            weights.append(w.max())
        if len(vals)>=min_laps:
            weights=np.asarray(weights)
            eff=weights.sum()**2/(weights@weights)
            s[i]=np.clip(np.average(vals,weights=weights)*eff/(eff+kappa),-2,2)
    bins={}
    for lap,records in by_lap.items():
        for w,_,r in records.values():
            if r['warning'] and w>=.015:
                h=int(np.searchsorted(HOLDS,r['age']))
                bins.setdefault(h,set()).add(lap)
    caps=[HOLDS[max(0,h-1)] for h,support in bins.items() if len(support)>=min_laps]
    return s,min(caps,default=10.),len(by_lap)

def reweight(prior,s,beta=1.):
    if not beta or not np.any(s):return prior
    p=prior*np.exp(np.r_[0.,beta*np.clip(s,-2,2)])
    return p/p.sum()

def issue(s0,lives,weights,lam=9.):
    survival=weights[0]*s0
    if len(lives):survival=survival+weights[1:]@(np.asarray(lives)[:,None]>=PROBES[None,:])
    # Relative loss from extending an issued duration by one 20 ms cell.
    costs=np.r_[0,np.cumsum(lam*(1-survival[1:])-survival[1:])*.02]
    return float(HOLDS[np.argmin(costs[np.rint(HOLDS/.02).astype(int)])])
