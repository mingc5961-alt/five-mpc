"""Long-running CPU jobs for shared short-window labels and matched-cost physical episodes."""
from settings import *
from service import *
from prefix_batch import SEEDS,splitmap
from scenes import PairedWorld,legacy_world
from heads import fit_heads
from progress import db,update
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
from filelock import FileLock
from native_regression import pin_worker
import multiprocessing as mp
import resource

@lru_cache(1)
def frozen_heads():
    return pickle.loads((ROOT/'models/life.pkl').read_bytes())

@lru_cache(1)
def values(coarse=False):
    from lightgbm import Booster
    prefix='coarse' if coarse else 'value'
    return {a:Booster(model_file=str(ROOT/f'models/{prefix}-{a}.txt')) for a in ARMS}

@lru_cache(1)
def world(split,ix,cohort):
    return legacy_world() if split=='legacy' else PairedWorld(SEEDS[split][0]+ix,cohort,splitmap[split])

def batch_map(fn,jobs,limit=48):
    jobs=list(jobs)
    if not jobs:return
    errors=[]
    with ProcessPoolExecutor(min(limit,len(jobs)),mp_context=mp.get_context('fork'),initializer=pin_worker) as pool:
        fs={pool.submit(fn,item):item for item in jobs}
        for f in as_completed(fs):
            try:f.result()
            except Exception as exc:errors.append((fs[f],repr(exc)))
    if errors:raise RuntimeError(errors[:12])

def initialize():
    global library
    native.net=native.model()
    library=Library(range(16384))
    if (ROOT/'models/prefix-projection.npy').exists():library.projection=np.load(ROOT/'models/prefix-projection.npy')

def labels(job):
    split,ix,cohort=job
    w=world(split,ix,cohort); cache=Cache(w);models=frozen_heads()
    rng=np.random.default_rng(201127+w.mission)
    elig=np.array([j for j,tick in enumerate(TICKS) if j>=16 and tick+24<GRID_TIME.opportunities])
    chosen=[int(rng.choice(a)) for a in np.array_split(elig,8)]
    e=Engine(w,library,models,'EDF-native',cache)
    for i in range(max(chosen)+1):
        e.preservice(i)
        if i in chosen:
            slot=chosen.index(i)
            root=ROOT/'labels'/f'{split}-{ix:02d}-{cohort}'/str(slot)
            x={a:e.x(a) for a in ARMS}
            prefix=list(e.keys);take=[]
            for u in range(16):
                id=f'label-{ix:02d}-{cohort}-{slot}-{u}'
                dest=root/f'{u}.json'
                if not dest.is_file():
                    update(id,'running',f'快照 {i}，首购 {u} 后续 EDF-native',pid=os.getpid())
                    rollout=branch(e,i,u)
                    put(dest,dict(appointment=i,prefix=prefix,uid=u,rollout=rollout))
                r=read(dest)
                assert e.keys==r['prefix']==prefix and r['uid']==u and r['appointment']==i
                update(id,'completed','24 格反事实已落盘',dest)
                take.append(r['rollout']['bits'])
            write(root/'state.pkl',pickle.dumps(dict(x=x,y=np.asarray(take)-np.mean(take),bits=take,i=i,prefix=prefix)))
        uid=i if i<16 else int(rng.integers(16)) if rng.random()<.35 else int(np.argmin(e.deadlines()))
        e.buy(i,uid,ARMS)
    cache.db.close()

def train_values():
    from lightgbm import LGBMRegressor
    records=[pickle.loads(f.read_bytes()) for f in sorted((ROOT/'labels').glob('fit-*/*/state.pkl'))]
    assert len(records)==512 and all(len(r['y'])==16 for r in records)
    ys=np.concatenate([r['y'] for r in records])/1e6
    for a in ARMS:
        x=np.concatenate([r['x'][a] for r in records])
        net=LGBMRegressor(objective='regression',random_state=7,n_estimators=110,num_leaves=12,min_child_samples=30,learning_rate=.055,verbosity=-1,n_jobs=1)
        net.fit(x,ys)
        write(ROOT/f'models/value-{a}.txt',net.booster_.model_to_string().encode())
        masked=x.copy();masked[:,7:12]=0.
        net.fit(masked,ys)
        write(ROOT/f'models/coarse-{a}.txt',net.booster_.model_to_string().encode())
    put(ROOT/'receipts/values.json',dict(worlds=64,states=512,branches=len(ys),arms=ARMS))

def run_episode(job):
    id,split,ix,cohort,rule,seed,scale=job
    dest=ROOT/'episodes'/f'{id}.json'
    detail=ROOT/'episodes'/f'{id}.json.gz'
    w=world(split,ix,cohort)
    cache=Cache(w)
    try:
        if dest.exists():
            r=read(dest)
            if r['detail_sha']==digest(detail) and r['scale']==scale and r['rule']==rule:
                update(id,'completed','复用同配置已验回执',dest)
                return
        update(id,'running','已启动物理闭环',pid=os.getpid())
        e=Engine(w,library,frozen_heads(),rule,cache,scale,seed,values(id.startswith('coarse-')) if rule.startswith('VALUE-') else {})
        arm=rule.split('-',1)[1] if rule.startswith('VALUE-') or rule in ('EDF-EW','EDF-EPW') else None
        t=time.monotonic()
        for i in range(849):
            e.preservice(i);u=e.select();e.buy(i,u,[arm] if arm else ())
            if i%32==0:update(id,'running',f'已定位 {i+1}/849',pid=os.getpid())
        result=e.result()
        write(detail,gzip.compress(json.dumps(e.audit,separators=(',',':'),allow_nan=False).encode(),compresslevel=2,mtime=0))
        put(dest,dict(id=id,split=split,world=w.mission,cohort=cohort,physics=signature(w.positions),rule=rule,seed=seed,scale=scale,events=e.events,result=result,detail_sha=digest(detail),seconds=time.monotonic()-t,cache_hits=cache.hits,cache_misses=cache.misses))
        update(id,'completed','849 笔及 180 秒账本已验',dest)
    except Exception as exc:
        update(id,'blocked',repr(exc))
        raise
    finally:cache.db.close()

def e2_jobs(split,count):
    p=read(ROOT/'handoff/protocol.json')
    for ix in range(count):
        for cohort in ('R16','M8'):
            tag=f'{ix:02d}-{cohort}'
            for a in p['e2']['arms']:
                for s in a['seeds']:
                    arm=a['id']
                    kind='main' if split=='confirm' else split
                    yield (f'{kind}-{tag}-{arm}-{s}',split,ix,cohort,arm,s,.75)
            for arm in ('VALUE-EPW','VALUE-T-EPW'):
                for m in (.45,.6):
                    kind='risk' if split=='confirm' else 'risk-'+split
                    yield (f'{kind}-{tag}-{arm}-{m}',split,ix,cohort,arm,0,m)

def ensure_new_jobs(jobs,category):
    with db() as c:
        for id,split,ix,cohort,arm,s,m in jobs:
            c.execute('insert or ignore into tasks(id,category,catalog,title,reason) values(?,?,?,?,?)',(id,category,'Q01 Q06',f'{split} {ix:02d} {cohort} {arm} 策略种子 {s} ×{m}','等待上游校准、VALUE 或验收'))
