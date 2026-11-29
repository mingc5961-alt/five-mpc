"""Fixed-calendar communication simulator. Labels and the offline truth evaluator stay outside the policy."""
from settings import *
from signals import *
from panels import Memory
from heads import s0,decision
from prefix_batch import history_digest
from types import SimpleNamespace
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ast,copy,gzip,pickle,sqlite3,time
import numpy as np
import native_regression as native
from routeclock.scheduler import choose_actions,TokenBucket
from routeclock.radio import Radio
from routeclock.filters import PositionIMM
from routeclock.geometry import angles,angular_jacobian,position_covariance
sys.path.append(str(LEGACY))
sys.path.insert(0,str(G1/'source/g1-server-handoff/tools'))
from aoi_reference import QuotaGrid
from parallel_frontier import frontier
from runtime.fast_ledger import DeferredLedger
import torch
from torch import nn
from progress import update

GRID_TIME=QuotaGrid(service_us=180000000,budget_us=3000000,fix_us=3100,users=16,quota=849)
TICKS=list(GRID_TIME.fixed_indices())
CLOCK=read(ED/'E2/calendar_849.json')
COST=.0031
RHO=3/180
ARMS=['A','AW','E','EP','EW','EPW','T-EW','T-EPW']
FACTORS=pickle.loads((LEGACY/'tubes/Chronos-2/7/bundle.pkl').read_bytes())['factors']['native']
EMPTY=hashlib.sha256(b'').hexdigest()

def published_defs(path,names):
    # Load the unchanged pure definitions without running the archived module's
    # top-level setup, which binds its original server output directories.
    tree=ast.parse(path.read_bytes(),filename=str(path))
    tree.body=[v for v in tree.body if getattr(v,'name',None) in names]
    if len(tree.body)!=len(names):raise ValueError(names)
    exec(compile(tree,str(path),'exec'),globals())
published_defs(G1/'source/g1-server-handoff/science/aoi_policy.py',('Policy','PaidState'))
published_defs(G1/'source/g1-original-20261127/independent/policy_env.py',('trace',))
@lru_cache
def dqn(seed):
    state=torch.load(G1/f'results/paired_linux_v2/learning/formal/fixed_s{seed}_l3_q0/model_20000.pt',map_location='cpu',weights_only=True)
    net=Policy()
    net.load_state_dict(state['state_dict'] if 'state_dict' in state else state)
    return net.eval()

class Cache:
    def __init__(self,w):
        identity=hashlib.sha256(json.dumps([read(ROOT/'manifest.json')['assets'],w.namespace,w.mission,signature(w.positions),digest(Path(native.__file__))],sort_keys=True).encode()).hexdigest()
        folder=ROOT/'cache';folder.mkdir(exist_ok=True)
        self.db=sqlite3.connect(folder/(identity+'.sqlite'),timeout=90,isolation_level=None)
        self.db.execute('pragma busy_timeout=90000')
        self.db.execute('pragma journal_mode=WAL')
        self.db.execute('create table if not exists predictions(k text primary key, sig blob, v blob)')
        self.hits=self.misses=0
    def __call__(self,u,key,h):
        key=str(u)+'-'+key
        row=self.db.execute('select sig,v from predictions where k=?',(key,)).fetchone()
        if row:
            hsh,data=row
            assert hashlib.sha256(data).digest()==hsh
            self.hits+=1
            return pickle.loads(data)
        c,w=native.forward(h)
        data=pickle.dumps((c,w),protocol=5)
        sig=hashlib.sha256(data).digest()
        self.db.execute('insert or ignore into predictions values(?,?,?)',(key,sig,data))
        assert self.db.execute('select sig from predictions where k=?',(key,)).fetchone()[0]==sig
        self.misses+=1
        return c,w

def variance(f,age):
    if f.t is None:return 0.
    c,v=f.forecast([round(float(age),6)])
    j=angular_jacobian(c[0]);p=v[0]
    noise=position_covariance(np.r_[np.linalg.norm(c[0]),angles(c[0]),0],f.std)
    return float(np.trace(j@p@np.linalg.solve(p+noise,p)@j.T))

class Engine:
    def __init__(self,w,lib,models,rule,cache,scale=.75,seed=0,values=None):
        self.w=w;self.lib=lib;self.models=models;self.values=values or {}
        self.rule=rule;self.cache=cache;self.scale=scale
        self.radio=Radio(w.cfg);self.radio.threshold-=5
        self.ledger=DeferredLedger(w.cfg,w,self.radio,0,180.)
        self.bucket=TokenBucket(COST,RHO)
        self.mem=[Memory() for _ in range(16)]
        self.keys=[EMPTY]*16
        self.slots=[SimpleNamespace(origin=0.,center=None,action=None,front=[]) for _ in self.mem]
        self.f=[PositionIMM() for _ in self.mem] if rule=='VAR' else []
        m=w.cfg['simulation']['measurement_std']
        for f in self.f:f.std=np.array([m['range_m'],np.deg2rad(m['azimuth_deg']),np.deg2rad(m['elevation_deg']),m['radial_velocity_m_s']])
        self.ds=PaidState(GRID_TIME,'fixed') if rule=='AoI-DQN-fixed' else None
        self.dnet=dqn(seed) if self.ds else None
        self.risk={a:np.zeros((16,6)) for a in ARMS}
        self.now=0.;self.i=0;self.events=[];self.audit=[]
    def clone(self,start,stop):
        b=copy.copy(self);b.bucket=copy.copy(self.bucket)
        b.slots=[copy.copy(s) for s in self.slots]
        b.keys=self.keys.copy();b.mem=[]
        for m in self.mem:
            v=copy.copy(m)
            v.lap=copy.deepcopy(m.lap);v.history=m.history.copy();v.pending=m.pending.copy()
            v.evidence={a:r.copy() for a,r in m.evidence.items()};b.mem.append(v)
        b.risk={a:r.copy() for a,r in self.risk.items()}
        b.f=copy.deepcopy(self.f);b.ds=copy.deepcopy(self.ds)
        b.events=[];b.audit=[]
        b.ledger=DeferredLedger(self.w.cfg,self.w,self.radio,start,stop-start)
        b.ledger.probes=self.ledger.probes[(self.ledger.probes>=start)&(self.ledger.probes<stop)]
        b.ledger.rr=self.ledger.rr
        return b
    def preservice(self,i):
        t=CLOCK[i][0]/1e6
        self.ledger.advance(self.now,t,self.slots,False);self.now=t
    def deadlines(self):
        return np.array([s.origin+(s.action.interval-COST if s.action else 0.) for s in self.slots])
    def x(self,arm):
        origin=np.array([s.origin for s in self.slots]);age=self.now-origin
        r=self.risk[arm];rem=origin+r[:,0]-self.now
        dur=[s.action.interval if s.action else 0. for s in self.slots]
        sizes=[np.prod(s.action.pair) if s.action else 0. for s in self.slots]
        return np.column_stack([age,self.deadlines()-self.now,dur,sizes,[len(m.history) for m in self.mem],rem,r,np.tile([self.i/849,age.mean(),age.max(),rem.mean(),(rem<0).mean()],(16,1))])
    def select(self):
        i=self.i
        if self.ds:
            while self.ds.tick<TICKS[i]:
                self.ds.step(16,None,self.ds.view()[2])
        if i<16:return i
        origin=np.array([s.origin for s in self.slots])
        rule=self.rule
        if rule=='MAXAGE':return int(np.argmin(origin))
        if rule=='EDF-native':return int(np.argmin(self.deadlines()))
        if rule=='AoI-DQN-fixed':
            x,y,_=self.ds.view()
            with torch.inference_mode():return int(self.dnet(torch.from_numpy(x)[None],torch.from_numpy(y)[None])[0,:16].argmax())
        if rule=='VAR':scores=np.array([variance(f,self.now-o) for f,o in zip(self.f,origin)])
        else:
            kind,arm=rule.split('-',1)
            scores=-(origin+self.risk[arm][:,0]) if kind=='EDF' else self.values[arm].predict(self.x(arm),num_threads=1)
        return min(np.flatnonzero(scores==scores.max()),key=lambda u:(origin[u],u)).item()
    def buy(self,i,u,arms=()):
        start,end_us=CLOCK[i];t=start/1e6;end=t+COST
        assert self.now==t and round(end*1e6)==end_us and t+1e-10>=self.bucket.ready(t)
        self.ledger.advance(t,end,self.slots,True);self.bucket.consume(t)
        o=self.w.observe(u,end);m=self.mem[u]
        h=m.arrive(o);self.keys[u]=history_digest(self.keys[u],o)
        c,width=self.cache(u,self.keys[u],m.history)
        if self.f:self.f[u].observe(o)
        decisions={}
        if arms:
            row=m.issue(o,c,width,self.keys[u],self.lib,h,rich=False)
            native_s=s0(self.models['model'],row['f'])[0]
            for a in arms:
                side='time' if a.startswith('T-') else 'space'
                opts=self.models['side'][side]
                arm=a.removeprefix('T-')
                d=decision(row,native_s,side,arm,opts['params'],opts['beta'],opts['gate'],opts['threshold'])
                v=row[side];weights=d['posterior']
                surv=weights[0]*native_s
                if len(weights)>1:surv+=weights[1:]@(v['lives'][:,None]>=HOLDS)
                support=v['support'] if ('P' in arm or 'W' in arm) else 0
                self.risk[a][u]=[d['hold'],*surv[[3,4,5]],support,1-weights[0]]
                decisions[a]={k:d[k] for k in ('pre','proposal','hold','gate_p')}
        s=self.slots[u];s.origin=end;s.center=c;s.front=frontier(self.radio,c,width,self.scale*FACTORS)
        fronts=[[] if v is not s and (v.action is None or v.origin+v.action.interval<=end) else [a for a in v.front if v.origin+a.interval>end] for v in self.slots]
        for v,a in zip(self.slots,choose_actions(fronts,COST,RHO),strict=True):v.action=a
        if self.ds:self.ds.step(int(u),lambda *_:o,self.ds.view()[2])
        self.events.append([int(u),start,end_us])
        self.audit.append(dict(uid=int(u),key=self.keys[u],center=signature(c),width=signature(width),decisions=decisions,actions=[(z.action.pair,z.action.interval) if z.action else None for z in self.slots]))
        self.i=i+1;self.now=end
    def result(self):
        self.ledger.advance(self.now,180.,self.slots,False)
        result=self.ledger.result(COST,RHO)
        assert [v[1:] for v in self.events]==CLOCK and [v[0] for v in self.events[:16]]==list(range(16))
        assert len(self.events)==849 and result['probes_per_user']==9000 and abs(sum(result['ledger_s'])-180)<1e-6 and abs(result['ledger_s'][0]-2.6319)<1e-8
        return result

def branch(state,i,uid):
    tick=TICKS[i];last=tick+24;end_idx=int(np.searchsorted(TICKS,last))
    stop=CLOCK[end_idx][0]/1e6 if end_idx<849 else 180.
    b=state.clone(state.now,stop)
    for j in range(i,end_idx):
        if j!=i:b.preservice(j)
        b.buy(j,uid if j==i else int(np.argmin(b.deadlines())))
    b.ledger.advance(b.now,stop,b.slots,False)
    b.ledger.result(COST,RHO)
    bits,fail=trace(b.ledger,GRID_TIME)
    return dict(bits=float(sum(bits[tick:last])),fault=int(sum(fail[tick:last])),events=b.events)
