from settings import *
from panels import *
from heads import *
from progress import update
from collections import defaultdict
from scipy.stats import spearmanr
import csv,io,resource

def cases():
    out=[]
    for ix in range(4):
        for co in ('R16','M8'):
            key=f'dev-{ix:02d}-{co}';p=ROOT/'prefixes'/key
            rows=pickle.loads((p/'paid.pkl').read_bytes());truth=pickle.loads((p/'evaluation.pkl').read_bytes())
            mem=[[] for _ in range(16)]
            seen=set()
            for i,(u,o,_,c,w) in enumerate(rows):
                mem[u].append(o)
                b=(u,len(mem[u]))
                if u in (0,7) and b[1] in (6,12,24) and truth[i] and b not in seen:
                    out.append((key,u,b[1],tuple(mem[u]),c,truth[i][0]));seen.add(b)
    return out

def bank_audit():
    draws=read(ROOT/'bank/draws.json');rows=[];qs=cases()
    # All three nested draws share flight stores and have distinct subsamples at smaller sizes.
    for di,levels in draws.items():
        for size,ids in levels.items():
            if size=='16384' and di!='0':continue
            lib=Library(sorted(ids))
            for key,u,n,h,c,truth in qs:
                for k in ([4,8,16] if size=='16384' else [8]):
                    t=time.monotonic();cs=lib.query(h,c,k=k)
                    lives=[a.life for a in cs]
                    actions=[0,*[float(d) for d in HOLDS[1:] if any(l>=d for l in lives)]]
                    rows.append(dict(draw=di,size=int(size),key=key,uid=u,n=n,k=k,count=len(cs),flights=[a.key for a in cs],
                        seconds=time.monotonic()-t,life=truth,oracle_J=min(utility(a,truth) for a in actions),oracle_life_error=min((abs(l-truth) for l in lives),default=None)))
    # Composition comparison uses equal totals, regular/random quota and candidate supervision.
    flights=read(ROOT/'bank/manifest-16384.json')['flights'];by=defaultdict(list)
    for f in flights:
        if f['group']!='no_reusable_path':by[f['template']].append(f['sortie'])
    random_ids=[r['sortie'] for r in flights if r['group']=='no_reusable_path'][:256]
    for name,fids in [('24模板×32',sum([by[t][:32] for t in range(24)],[])),('384模板×2',sum([by[t][:2] for t in range(384)],[])),('受限扫描几何库',sum([by[t][:8] for t in range(2,384,4)],[]))]:
        lib=Library(fids+random_ids)
        for key,u,n,h,c,truth in qs:
            cs=lib.query(h,c)
            rows.append(dict(composition=name,key=key,uid=u,n=n,count=len(cs),life=truth,oracle_life_error=min((abs(a.life-truth) for a in cs),default=None)))
    # Exhaustive rerank on a presampled, documented sublibrary. Measure recall conditional on support.
    ids=np.random.default_rng(911).choice(16384,128,replace=False)
    lib=Library(sorted(ids))
    for key,u,n,h,c,_ in qs[::6]:
        exact={a.key for a in lib.query(h,c,exhaustive=True)}
        approx={a.key for a in lib.query(h,c)}
        rows.append(dict(audit='exact-128-flight-sublibrary',key=key,uid=u,n=n,recall=len(approx&exact)/len(exact) if exact else None))
    put(ROOT/'receipts/bank-audit.json',dict(queries=len(qs),draws=3,full_set_shared_across_draws=True,records=rows))
