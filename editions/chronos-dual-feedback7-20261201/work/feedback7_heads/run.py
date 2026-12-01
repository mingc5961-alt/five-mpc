"""Fixed-paid replay of four deadline heads downstream of the current center router."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import sys

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK/'unified_dual'))
import budget_eval as be
from sim_full import np, pd, score, ext_features, ledger
from route_variants import select_dual
import local_features

sim = be.sim
OUT = WORK.parent/'outputs'/'新版反馈门控与40秒时限'
HEAD = {'G':'G','E40':'E','L':'L','EL40':'EL'}


def evaluate(paid, path, choices, width, b, bank, truth, ev, world=None):
    n = len(paid)
    ix = np.arange(n)
    t = np.array([o.t for _,o,*_ in paid])
    uid = np.array([r[0] for r in paid])
    xyz = np.stack([o.position for _,o,*_ in paid])
    users = [ix[uid == u] for u in np.unique(uid)]
    _, fixed = sim.features(t, xyz, users)
    _, g, _ = sim.geometric_holds({'dual':path}, width, fixed, b)
    e = (ext_features.extract(path, bank, ix) if bank is not None
         else np.zeros((n,len(ext_features.FIELDS))))
    l = local_features.extract(paid,path,ix)
    tr = score.compare.train(b)
    q, _ = score.compare.predict(tr,dict(g=g,e=e,l=l))
    factor = score.deadline_head(b)[2]
    h = {name:sim.hold(q[key],factor) for name,key in HEAD.items()}
    for mask,a,ref in ((e[:,0]==0,'E40','G'), (l[:,0]==0,'L','G'),
                       (e[:,0]==0,'EL40','L'), (l[:,0]==0,'EL40','E40')):
        np.testing.assert_array_equal(h[a][mask],h[ref][mask])
    net = ledger.evaluate('confirm',*world,paid,path,h) if world else {}
    geom = score.score180.geometry(path[ev],truth)
    rows = []
    for name,hold in h.items():
        metrics=score.score180._decision(geom['life_s'],hold[ev])
        rec=dict(backbone=b,head=name,n=len(ev),paid=n,external_support=sum(e[:,0]>0),
                 local_support=sum(l[:,0]>0),joint_support=sum((e[:,0]>0)&(l[:,0]>0)),
                 center_local=sum(choices=='local'),center_external=sum(choices=='external'),
                 changed_vs_G=sum(hold!=h['G']),changed_vs_E=sum(hold!=h['E40']),
                 life_s=geom['life_s'].mean(), **{k:v.mean() for k,v in metrics.items()})
        if world:
            r=net[name]
            assert r['fixes']==n and abs(sum(r[k] for k in ('data_s','switch_s','sensing_s','idle_s'))-180)<1e-6
            rec.update(r)
        rows.append(rec)
    return rows


def simulation(task):
    pair,scene=task
    name=f'{pair}-{scene}'
    original=sim.load_paid('confirm',pair,scene)
    truth,_=be.load_truth('confirm',pair,scene,original)
    t=np.array([o.t for _,o,*_ in original])
    xyz=np.stack([o.position for _,o,*_ in original])
    uid=np.array([r[0] for r in original])
    users=[np.flatnonzero(uid==u) for u in np.unique(uid)]
    with np.load(WORK/'raw180/external_cache'/f'confirm-{name}.npz') as f:
        plain={k:f[k] for k in (*sim.source.FIELDS,'count')}
    libs,_=sim.libraries(t,xyz,users,plain)
    rows=[]
    for b in ('raw','tuned'):
        with np.load(sim.CENTERS/f'{b}-{name}.npz') as z:
            np.testing.assert_array_equal(z['prefix'],[r[2] for r in original])
            np.testing.assert_array_equal(libs['long']['count'],z['candidate_count'])
            paths=[z[k] for k in ('native','external7','external40','local')]
            center=np.empty_like(paths[0])
            choices=np.empty(len(t),dtype='U8')
            for u in users:
                center[u],choices[u]=select_dual(t[u],xyz[u],*[p[u] for p in paths])
            changed=np.any(center!=z['dual'],axis=(1,2)).sum()
            ev=z['scored']
            result=evaluate(original,center,choices,z['native_tube'],b,libs['long'],
                            truth[ev],ev,(pair,scene))
            rows.extend(dict(unit=name,scene=scene,schedule='original',changed_centers=changed,**r) for r in result)
    return rows


def field(w):
    fid=w['flight_id']
    _,paid,truth=be.bn.fr.load_flight(w)
    times=np.array([o.t for _,o,*_ in paid])
    xyz=np.stack([o.position for _,o,*_ in paid])
    ix=be.bn.thin(paid,2)
    sparse=be.restricted(paid,ix)
    rows=[]
    with (np.load(WORK/'history_three_role/centers'/f'{fid}.npz') as ctr,
          np.load(WORK/'real_transfer/events'/f'{fid}.npz') as arc,
          np.load(WORK/'site_transfer/widths'/f'{fid}.npz') as spread,
          np.load(WORK/'three_role_history/candidates/w40'/f'{fid}.npz') as bank,
          np.load(be.bn.CACHE/f'{fid}-2.npz') as cache):
        for d in (ctr,arc,bank):
            np.testing.assert_array_equal(d['prefix'],[r[2] for r in paid])
        np.testing.assert_array_equal(cache['t'],times[ix])
        for b in ('raw','tuned'):
            native=arc[b+'_native_center']
            width=score.prior.tube_at(native,spread[b])
            center,choice=select_dual(times,xyz,native,ctr[b+'_w7_external'],ctr[b+'_w40_external'],arc[b+'_local_center'])
            result=evaluate(paid,center,choice,width,b,bank,truth,np.arange(len(paid)))
            changed=np.any(center!=ctr[b+'_dual7to40'],axis=(1,2)).sum()
            rows.extend(dict(unit=fid,scene='AMOVFLY',schedule='3.5s',changed_centers=changed,**r) for r in result)
            native,width=cache[b+'_c'],cache[b+'_w']
            center,choice,_,libs,_=be.predict_dual(sparse,native,width,b)
            assert all(not v['count'].any() for v in libs)
            result=evaluate(sparse,center,choice,width,b,None,truth[ix],np.arange(len(ix)))
            rows.extend(dict(unit=fid,scene='AMOVFLY',schedule='7s',
                             changed_centers=np.any(center!=native,axis=(1,2)).sum(),**r) for r in result)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('domain',choices=['sim','field'])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    fn,tasks=(simulation,[(i,s) for i in range(24,28) for s in ('R16','M8')]) if args.domain=='sim' else (field,be.bn.fr.windows())
    rows=[]
    with ProcessPoolExecutor(2) as pool:
        for i,result in enumerate(pool.map(fn,tasks),1):
            rows.extend(result)
            if i==1 or i%4==0: print(i,len(tasks),flush=True)
    units=pd.DataFrame(rows)
    keys=['scene','schedule','backbone','head']
    assert not units.duplicated(['unit',*keys]).any()
    units.to_csv(OUT/f'{args.domain}_units.csv',index=False)
    units.groupby(keys).mean(numeric_only=True).to_csv(OUT/f'{args.domain}_means.csv')


if __name__=='__main__':
    main()
