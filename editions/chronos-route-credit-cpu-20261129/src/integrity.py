from settings import *
from service import *
from confirmation import frozen_heads,values,world
from panels import Memory,Library
from heads import decision,s0
import numpy as np

def state_signature(e):
    return hashlib.sha256(pickle.dumps((e.keys,e.risk,e.i,e.now,e.events,[(m.history,m.lap.__dict__,m.pending,m.evidence) for m in e.mem],[(s.origin,s.center,s.action,s.front) for s in e.slots]),protocol=5)).hexdigest()

def verify(lib):
    w=world('legacy',0,'legacy');cache=Cache(w);heads=frozen_heads()
    base=Engine(w,lib,heads,'VALUE-EPW',cache,values=values())
    for i in range(64):
        base.preservice(i);base.buy(i,base.select(),['EPW','T-EPW'])
    i=base.i;base.preservice(i);before=state_signature(base)
    direct={u:branch(base,i,u) for u in range(16)}
    assert all(branch(base,i,u)==direct[u] for u in reversed(range(16))) and state_signature(base)==before
    check=base.clone(base.now,base.now+2)
    check.mem[0].lap.count+=9;check.mem[0].history.clear();check.mem[0].evidence['space'].clear()
    assert state_signature(base)==before
    tick=TICKS[i];stop=min(180.,CLOCK[int(np.searchsorted(TICKS,tick+24))][0]/1e6)
    slow={}
    for u in [0,7]:
        e=Engine(w,lib,heads,'EDF-native',cache)
        events=base.events+direct[u]['events']
        for j,(who,st,end) in enumerate(events):
            e.preservice(j);e.buy(j,who)
        e.ledger.advance(e.now,stop,e.slots,False)
        e.ledger.probes=e.ledger.probes[e.ledger.probes<stop]
        e.ledger.duration=stop
        e.ledger.result(COST,RHO)
        bits,f=trace(e.ledger,GRID_TIME)
        delta=float(abs(bits[tick:tick+24].sum()-direct[u]['bits']))
        assert delta<=1 and f[tick:tick+24].sum()==direct[u]['fault']
        slow[u]=delta
    # Tampering with unpaid future positions cannot affect a decision on an already issued state.
    a=base.select();x=base.x('EPW').copy()
    saved=w.positions[:,w.times>base.now,:].copy()
    try:
        w.positions[:,w.times>base.now,:]+=1e3
        assert base.select()==a and np.array_equal(x,base.x('EPW')) and state_signature(base)==before
    finally:w.positions[:,w.times>base.now,:]=saved
    cache.db.close()
    return dict(candidates_reversed=16,slow_bits_delta=slow,parent_sha=before,copied_memory_isolated=True,future_perturbation_unchanged=True,rollouts=direct)
