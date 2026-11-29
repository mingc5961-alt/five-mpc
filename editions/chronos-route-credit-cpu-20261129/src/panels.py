"""Materialize only deployable features before joining offline truth in scoring or fitting."""
from settings import *
from signals import *
from scenes import PairedWorld
from native_regression import pin_worker
from progress import update
from collections import Counter
import gzip
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
import pickle
import time

def features(width,c,n,gap,obs):
    return np.r_[np.log(np.maximum(width,1e-9)).ravel()[::3],np.linalg.norm(c[[2,6,10,20]]-c[0],axis=1),
                 np.log1p(n),gap,np.log1p(np.trace(obs.covariance)),np.linalg.norm(obs.position)]

def candidate_features(cs,c,obs):
    lives=np.array([a.life for a in cs])
    if not cs:return np.empty((0,7)),np.zeros(8)
    dis=np.array([np.linalg.norm((unit(a.path)-unit(c))[10,1:]) for a in cs])
    costs=np.array([v.cost for v in cs])
    scale=np.array([v.stretch for v in cs])
    turn=np.array([np.linalg.norm(unit(a.path[-1]-a.path[10])-unit(a.path[10]-a.path[0])) for a in cs])
    x=np.column_stack([-costs,abs(scale-1),lives/10,dis,turn,dis*turn,lives/10*np.linalg.norm(c[-1]-c[0])/100])
    z=np.array([costs.min(),costs.mean(),len(cs)/8,np.mean(dis),np.std(dis),np.std(lives)/10,np.log1p(np.trace(obs.covariance)),turn.mean()])
    return x,z

class Memory:
    def __init__(self):
        self.history=[]
        self.lap=Lap()
        self.pending={}
        self.evidence={'time':[],'space':[]}
    def arrive(self,o):
        if self.history and o.t<=self.history[-1].t:raise ValueError('paid clock')
        for side,packet in self.pending.items():
            receipt=settle(packet,o)
            if receipt is not None:self.evidence[side].append(receipt)
        self.pending.clear()
        self.history.append(o)
        heading=np.zeros(3)
        if len(self.history)>1:
            prev=self.history[-2]
            v=(o.position-prev.position)/(o.t-prev.t)
            if np.linalg.norm(v)>=.5:heading=unit(v)
        self.lap.arrive(o.position,heading)
        return heading
    def issue(self,o,c,width,key,lib,heading,rich=True):
        h=self.history
        n=len(h);gap=o.t-h[-2].t if n>1 else 0
        start=h[-min(n,4)].t
        row=dict(t=o.t,n=n,key=key,center=signature(c),width=signature(width),f=features(width,c,n,gap,o),lap=self.lap.count)
        for side in ('time','space'):
            temporal=side=='time'
            cs=lib.query(h,c,temporal)
            packet=Packet(o.t,start,key,readonly(c),readonly(width),readonly(o.position),readonly(heading),self.lap.count,cs)
            self.pending[side]=packet
            score,cap,support=evidence(packet,self.evidence[side],temporal)
            x,z=candidate_features(cs,c,o)
            row[side]=dict(x=x,z=z,lives=np.array([a.life for a in cs]),credit=score,cap=cap,support=support)
            if rich:row[side]['packet']=packet
        return row

def unpack(key):
    with gzip.open(ROOT/'panels'/f'{key}.pkl.gz','rb') as f:return pickle.load(f)

def analyze(key,lib):
    dst=ROOT/'panels'/f'{key}.pkl.gz'
    p=ROOT/'prefixes'/key
    pr=read(p/'receipt.json')
    paid=pickle.loads((p/'paid.pkl').read_bytes())
    mem=[Memory() for _ in range(16)]
    rows=[]
    for i,(uid,o,key_sha,c,width) in enumerate(paid):
        h=mem[uid].arrive(o)
        row=mem[uid].issue(o,c,width,key_sha,lib,h)
        if row['n'] in (1,2,3,4,6,8,12,24,40) and hasattr(lib,'projection'):
            row['representation']=lib.query(mem[uid].history,c,projection=lib.projection)
        row['uid']=uid
        rows.append(row)
    out=dict(rows=rows,paid_endpoint_evidence=[m.evidence for m in mem],prefix_spec=pr['spec'])
    write(dst,gzip.compress(pickle.dumps(out,protocol=5),compresslevel=2,mtime=0))
    ret=dict(key=key,sha256=digest(dst),prefixes=len(rows),natural_laps=[m.lap.count for m in mem],
             usable={s:sum(bool(len(r[s]['lives'])) for r in rows) for s in ('time','space')})
    put(dst.with_suffix('.json'),ret)
    return ret

def regression_inputs():
    from scenes import legacy_world
    from native_regression import schedule
    from prefix_batch import history_digest
    from routeclock.geometry import angles
    from routeclock.radio import array_gain
    w=legacy_world()
    observed=pickle.loads((ROOT/'receipts/native-1400.pkl').read_bytes())
    keys=[hashlib.sha256(b'').hexdigest()]*16
    rows=[];labels=[]
    for i,(u,t) in enumerate(schedule()):
        o=w.observe(u,t)
        c,width=observed['E1',i]
        keys[u]=history_digest(keys[u],o)
        rows.append((u,o,keys[u],c,width))
        truth=np.stack([np.interp(t+PROBES,w.times,col) for col in w.positions[u].T],-1)
        labels.append((lifespan(c,truth),{},w.groups[u]) if t+10<=180 else None)
    dst=ROOT/'prefixes/legacy-1400'
    for f,data in [('paid.pkl',rows),('evaluation.pkl',labels)]:write(dst/f,pickle.dumps(data,protocol=5))
    put(dst/'receipt.json',dict(spec=digest(ROOT/'receipts/native-1400.pkl'),source='independently regenerated'))
    return analyze('legacy-1400',Library(range(1024)))

if __name__=='__main__':
    t=time.monotonic()
    result=regression_inputs()
    result['seconds']=time.monotonic()-t
    put(ROOT/'receipts/initial-panel.json',result)
