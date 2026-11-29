import sys
sys.path.insert(0,'/data/chen/chronos_dual/src')
from service import *
from legacy_panel import Baselines
from scenes import legacy_world
w=legacy_world(); c=Cache(w)
for seed in (17,29,41):dqn(seed)
x=Engine(w,None,None,'MAXAGE',c)
outputs=pickle.loads((ROOT/'receipts/native-1400.pkl').read_bytes())
n=0
def cache(u,key,h):
 global n
 k='E2',n;n+=1
 return outputs[k]
x.cache=cache
for i in range(849):
 x.preservice(i);x.buy(i,x.select())
r=x.result()
orig=read(ROOT/'receipts/native-E2.json')
assert x.events==orig['events'] and r==orig['result']
print('MAXAGE, original post-purchase ledger, DQN checkpoint loading passed',flush=True)
base=Baselines()
data=pickle.loads((ROOT/'prefixes/legacy-1400/paid.pkl').read_bytes())
for u,o,_,c,wd in data[:125]:res=base.arrive(u,o,c,wd)
print(res)
put(ROOT/'receipts/service-adapter.json',dict(same_events=True,same_result=True,paid=len(x.events),DQN=[17,29,41],ledger=r['ledger_s'],atomic_actions_sha=hashlib.sha256(pickle.dumps([v['actions'] for v in x.audit])).hexdigest()))
