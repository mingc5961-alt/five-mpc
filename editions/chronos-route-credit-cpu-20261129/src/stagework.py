from settings import *
from progress import update,db
from confirmation import batch_map,initialize,ensure_new_jobs,run_episode,e2_jobs,labels,train_values,frozen_heads,Cache,Engine,branch,TICKS,ARMS,values,world
from panels import Library,analyze,unpack
from prefix_batch import SEEDS,make,init_parent
from controlled import prepare
from heads import fit_heads,decision,s0
from score import scores
import confirmation
import native_regression as native
import numpy as np
import pickle,gzip,time,copy
from collections import defaultdict
from scipy.stats import spearmanr
from filelock import FileLock

def ids(split,n):
    return [f'{split}-{i:02d}-{c}' for i in range(n) for c in ('R16','M8')]

def done(task,path,reason):
    update(task,'completed',reason,path)

def row(id,category,catalog,title):
    with db() as c:c.execute('insert or ignore into tasks(id,category,catalog,title,reason) values(?,?,?,?,?)',(id,category,catalog,title,'等待上游回执'))

def replay(key):
    id='memory-'+key
    row(id,'外库与本机回放','L01 L07',key+' 原生前缀与外库回放')
    update(id,'running','读取独立档案并逐包结算',pid=os.getpid())
    file=ROOT/'panels'/f'{key}.pkl.gz'
    rec=file.with_suffix('.json')
    if not (rec.exists() and read(rec)['sha256']==digest(file) and read(rec).get('full_bank')==16384):
        info=analyze(key,confirmation.library)
        info.update(full_bank=16384,bank_sha=digest(ROOT/'bank/manifest-16384.json'))
        put(rec,info)
    done(id,rec,'完整档案与本机付费回放已保存')

def fit():
    sys.path.insert(0,str(G1/'source/g1-original-20261127/independent'))
    from dev_audits import bank_audit
    initialize()
    from auxiliary import learn_representation,fit_controls
    confirmation.library.projection=learn_representation()
    keys=ids('fit',32)+ids('cal',16)+ids('dev',16)
    batch_map(replay,keys)
    update('bank-audit','running','三次抽样与检索召回审计',pid=os.getpid())
    if not (ROOT/'receipts/bank-audit.json').exists():bank_audit()
    done('bank-audit',ROOT/'receipts/bank-audit.json','库级、组成、召回及合法动作上限')
    tr=ids('fit',32);cal=ids('cal',16)
    update('life-fit','running','分组折外 S0、先验、信用与告警效用门',pid=os.getpid())
    heads=fit_heads(tr,cal)
    if not all(v['gate'] is not None and 'warning_training_source' not in v for v in heads['side'].values()):
        # Supplemental short, physically bounded circuits, with genuine paid histories.
        for start in (0,8):
            extra=[]
            for j in range(start,start+8):
                for tempo in ('constant','variable'):
                    tag=f'aux-{32+j:02d}-{tempo}'
                    extra.append((810000+j,tempo,'augmented-training',tag))
            batch_map(prepare,extra);batch_map(replay,[e[-1] for e in extra]);tr.extend(e[-1] for e in extra)
            heads=fit_heads(tr,cal)
            if all(v['gate'] is not None and 'warning_training_source' not in v for v in heads['side'].values()):break
    write(ROOT/'models/life.pkl',pickle.dumps(heads,protocol=5))
    fit_controls()
    info={s:{k:v for k,v in d.items() if k not in ('params','gate')}|{'learned_warning':d['gate'] is not None} for s,d in heads['side'].items()}
    put(ROOT/'receipts/life-fit.json',dict(worlds=tr,calibration=cal,heads_sha=digest(ROOT/'models/life.pkl'),sides=info))
    done('life-fit',ROOT/'receipts/life-fit.json','已保存实际监督、各门支持和校准阈值')

def value_stage():
    initialize()
    jobs=[('fit',i,c) for i in range(32) for c in ('R16','M8')]
    batch_map(labels,jobs)
    update('value-fit','running','8192 个共享标签拟合 8 个同结构排序器',pid=os.getpid())
    train_values()
    done('value-fit',ROOT/'receipts/values.json','8192 个短分支监督')
def score_one(tag):
    rec=ROOT/'scores'/tag/'receipt.json'
    if not rec.is_file():scores(tag,frozen_heads())
    return rec

def diagnose(job):
    ix,c=job; w=world('dev',ix,c);cache=Cache(w)
    rng=np.random.default_rng(50234+ix)
    selections=[int(rng.choice(np.arange(16,350))),int(rng.choice(np.arange(350,730)))]
    result=[]
    for j,rule in enumerate(('VALUE-EPW','VALUE-T-EPW')):
        did=f'diag-{ix:02d}-{c}-{rule}'
        update(did,'running','策略状态回放、同快照分支',pid=os.getpid())
        eng=Engine(w,confirmation.library,frozen_heads(),rule,cache,values=values())
        for i in range(selections[j]+1):
            eng.preservice(i)
            if i==selections[j]:
                options=[]
                for a in ('EPW','T-EPW'):
                    x=eng.x(a);s=values()[a].predict(x,num_threads=1)
                    u=min(np.flatnonzero(s==s.max()),key=lambda u:(eng.slots[u].origin,u))
                    options.append(int(u))
                cf={u:branch(eng,i,u) for u in set(options)} if options[0]!=options[1] else {}
                result.append(dict(source=rule,i=i,choices=options,prefix=eng.keys.copy(),branches=cf))
            eng.buy(i,eng.select(),['EPW','T-EPW'])
    put(ROOT/f'diagnostics/{ix:02d}-{c}.json',result)
    for rule in ('VALUE-EPW','VALUE-T-EPW'):
        done(f'diag-{ix:02d}-{c}-{rule}',ROOT/f'diagnostics/{ix:02d}-{c}.json','双方状态抽样、分歧及真实短窗效用')
    cache.db.close()

def development():
    initialize()
    batch_map(score_one,ids('dev',16))
    jobs=list(e2_jobs('dev',16));ensure_new_jobs(jobs,'E2 开发闭环');batch_map(run_episode,jobs)
    coarse=[('coarse-'+id,sp,ix,co,arm,sd,m) for id,sp,ix,co,arm,sd,m in jobs if m==.75 and arm in ('VALUE-EPW','VALUE-T-EPW')]
    ensure_new_jobs(coarse,'E2 表示消融闭环');batch_map(run_episode,coarse)
    put(ROOT/'receipts/feature-contrast.json',dict(episodes=len(coarse),results=[{'id':j[0],'R':read(ROOT/'episodes'/f'{j[0]}.json')['result']['R'],'G':read(ROOT/'episodes'/f'{j[0]}.json')['result']['G_mbps']} for j in coarse]))
    batch_map(diagnose,[(i,c) for i in range(16) for c in ('R16','M8')])
    diags=[r for p in (ROOT/'diagnostics').glob('*.json') for r in read(p)]
    assert len(diags)==64
    put(ROOT/'receipts/development.json',dict(episodes=len(jobs),panels=32,sampled_paired_states=len(diags),disagreements=sum(r['choices'][0]!=r['choices'][1] for r in diags)))
    done('dev-audit',ROOT/'receipts/development.json','32 面板、640 闭环、双方 64 个预抽状态')

def world_identity(job):
    ix,c=job;w=world('confirm',ix,c)
    def family(curve):
        q=curve-curve[0];dist=np.sqrt(np.sum((q[::60,None]-q[None,::60])**2,axis=-1))
        return signature(np.round(dist/max(dist.max(),1e-10),7))
    return dict(seed=w.mission,cohort=c,track=signature(w.positions),wind=signature(w.wind),noise=signature(w.noise),shadow=signature(w.shadows),shared=w.shared,common=[signature(w.positions[u]) for u in w.shared],families=[signature(v) for v in w.references],normalized_families=[family(v) for v in w.references])

def freeze():
    from concurrent.futures import ProcessPoolExecutor
    from experiment_stats import collect
    one,two=collect('dev')
    split=read(ROOT/'queue/splits.json')
    prior=[read(p) for p in (ED/'design/worlds').glob('*.json')]
    past_ids={r['world'] for r in prior}|set(range(1000,1410))|set(range(2000,2048))|set(range(4000,4024))
    existing={r['components']['positions'] for r in prior}
    for p in (ROOT/'prefixes').glob('*/receipt.json'):
        r=read(p)
        if 'physics' in r and not p.parent.name.startswith('confirm'):existing.add(r['physics'])
    bank_families={f['family'] for f in read(ROOT/'bank/manifest-16384.json')['flights']}
    for p in (ROOT/'prefixes').glob('*/receipt.json'):
        if not p.parent.name.startswith('confirm'):bank_families.update(read(p).get('families',[]))
    with ProcessPoolExecutor(48) as pool:all_worlds=list(pool.map(world_identity,[(i,c) for i in range(48) for c in ('R16','M8')]))
    seen={}
    for w in all_worlds:
        assert w['seed'] not in past_ids and w['track'] not in existing and not bank_families.intersection(w['families'])
        existing.add(w['track'])
        for f in w['normalized_families']:
            assert seen.setdefault(f,w['seed'])==w['seed']
    for a,b in zip(all_worlds[::2],all_worlds[1::2]):
        assert a['seed']==b['seed'] and all(a[key]==b[key] for key in ('common','wind','shadow','noise'))
    pts=defaultdict(list)
    for p in (ROOT/'episodes').glob('*dev-*.json'):
        if not p.name.startswith(('dev-','risk-dev-')):continue
        r=read(p)
        if r['rule'] in ('VALUE-EPW','VALUE-T-EPW'):pts[r['rule'],r['scale']].append(r['result'])
    points={}
    for arm in ('VALUE-EPW','VALUE-T-EPW'):
        v=[(m,float(np.mean([r['R'] for r in records])),float(np.mean([r['G_mbps'] for r in records]))) for (a,m),records in pts.items() if a==arm]
        assert len(v)==3
        assert all(len(pts[arm,m])==32 for m,_,_ in v)
        eligible=[row for row in v if row[1]<=.07]
        points[arm]=max(eligible,key=lambda r:r[2])[0] if eligible else min(v,key=lambda r:r[1])[0]
    d=dict(worlds=all_worlds,plan=split,calendar=read(ROOT/'manifest.json')['calendar_count'],assets={p.name:digest(p) for p in (ROOT/'models').glob('*')},main_multiplier=.75,other_scales=[.45,.60],development_selected=points,lambda_main=9,band_equivalence=None,noninferiority_E1_s=.02,noninferiority_E2_pp=.5,independent_unit='base seed pair',bootstrap=20000,
        note='N01 G1 optional; technical release requires independent production smoke',software={p.name:digest(p) for p in (ROOT/'src').glob('*.py')})
    put(ROOT/'freeze.json',d);done('freeze',ROOT/'freeze.json','世界、训练件与主比较已冻结')

def smoke():
    initialize();replay('legacy-1400');scores('legacy-1400',frozen_heads())
    inputs=list(e2_jobs('dev',1))[:16]
    jobs=[('final-1400-'+arm+'-'+str(seed),'legacy',0,'legacy',arm,seed,scale) for _,_,_,_,arm,seed,scale in inputs]
    ensure_new_jobs(jobs,'生产验收闭环')
    batch_map(run_episode,jobs)
    maxage=read(ROOT/'episodes/final-1400-MAXAGE-0.json');orig=read(ROOT/'receipts/native-E2.json')
    assert maxage['events']==orig['events'] and maxage['result']==orig['result']
    from accept import tests
    fixture=tests()
    from integrity import verify
    put(ROOT/'receipts/clone-and-causal.json',verify(confirmation.library))
    coverage=read(ROOT/'receipts/life-fit.json')['sides']
    if not all(v['learned_warning'] for v in coverage.values()):
        raise RuntimeError('扩充独立训练后仍缺具有双类监督的真实告警门；不得用占位评分启动正式队列。详见 life-fit.json')
    put(ROOT/'smoke_acceptance.json',dict(passed=True,freeze_sha=digest(ROOT/'freeze.json'),real_value_models=True,proposals=coverage,prefix_sha=digest(ROOT/'scores/legacy-1400/receipt.json'),episodes=len(jobs),ledger=maxage['result']['ledger_s'],fixtures=fixture))
    done('final-smoke',ROOT/'smoke_acceptance.json','生产件和 16 个端点回归通过')

def confirmation_e1():
    assert read(ROOT/'smoke_acceptance.json')['freeze_sha']==digest(ROOT/'freeze.json')
    import prefix_batch
    init_parent();initialize()
    jobs=[('confirm',i,c) for i in range(48) for c in ('R16','M8')]
    batch_map(make,jobs);batch_map(replay,ids('confirm',48));batch_map(formal_score,ids('confirm',48))
    controlled=[(800000+i,t,'controlled',f'lap-{i:02d}-{t}') for i in range(12) for t in ('constant','variable')]
    batch_map(prepare,controlled);batch_map(replay,[j[-1] for j in controlled]);batch_map(lap_score,[j[-1] for j in controlled])
    put(ROOT/'receipts/confirmation-e1.json',dict(shared_panels=96,controlled=24))
def formal_score(k):
    score_one(k)
    done('panel-'+k.removeprefix('confirm-'),ROOT/'scores'/k/'receipt.json','各臂共有前缀和真值评分')
def lap_score(k):
    score_one(k)
    done(k.replace('constant','等速').replace('variable','变速'),ROOT/'scores'/k/'receipt.json','独立受控周期面板评分')
def confirmation_e2():
    assert read(ROOT/'smoke_acceptance.json')['freeze_sha']==digest(ROOT/'freeze.json')
    initialize()
    jobs=list(e2_jobs('confirm',48))
    batch_map(run_episode,jobs)
    assert len(jobs)==1920
    put(ROOT/'receipts/confirmation-e2.json',dict(main=1536,sensitivity=384))
