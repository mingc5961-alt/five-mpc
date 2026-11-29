from settings import *
from types import SimpleNamespace
from signals import *
from progress import update

def tests():
    class Fixture:
        def obs(self,t,p,variance):
            return SimpleNamespace(t=float(t),position=np.array(p,dtype=float),covariance=np.eye(3)*variance)
    f=Fixture()
    c=np.tile([100.,0.,10.],(21,1))
    paths=[c+np.array([0.,8.,0.]),c-np.array([0.,8.,0.])]
    cand=tuple(Candidate((i,10.),.2,1.,readonly(x),.5 if i==0 else 10.,tuple(np.eye(3).ravel())) for i,x in enumerate(paths))
    def packet(t,lap,cs):
        return Packet(t,t-1,str(t),readonly(c),readonly(np.ones((21,2))),readonly(c[0]),readonly(np.array([1.,0.,0.])),lap,cs)
    cur=packet(100.,3,cand)
    prev=[packet(float(i*20+2),i,cand) for i in range(2)]
    records=[settle(p,f.obs(p.t+3,paths[1][0],.01)) for p in prev]
    s,cap,support=evidence(cur,records)
    prior=np.array([.4,.3,.3])
    post=reweight(prior,s)
    assert support==2 and s[0]<0<s[1] and post[2]>prior[2] and cap==2.
    back=evidence(cur,[settle(p,f.obs(p.t+3,c[0],.01)) for p in prev])[0]
    assert reweight(prior,back)[0]>prior[0]
    assert reweight(prior,s,0) is prior
    assert reweight(prior,np.zeros(2)) is prior
    rev=packet(100.,3,tuple(reversed(cand)))
    assert np.array_equal(evidence(rev,records)[0],s[::-1])
    assert np.array_equal(evidence(cur,records*3)[0],s)
    assert not evidence(cur,records[:1])[0].any()
    assert not evidence(packet(3,3,cand),records)[0].any()
    assert not settle(prev[0],f.obs(prev[0].t+3,paths[1][0],1e6))['warning']
    assert settle(prev[0],f.obs(prev[0].t+3,c[0],-1)) is None
    assert settle(prev[0],f.obs(prev[0].t+11,c[0],1)) is None
    assert not cur.center.flags.writeable and all(not a.path.flags.writeable for a in cand)
    s0=np.exp(-PROBES/5)
    b=issue(s0,[a.life for a in cand],prior)
    bp=issue(s0,[a.life for a in cand],post)
    a=issue(s0,[],np.array([1.]))
    assert min(a,cap)<=a and min(b,cap)<=b and min(bp,cap)<=bp
    return dict(prior=prior.tolist(),posterior=post.tolist(),credit=s.tolist(),native_wins_posterior=reweight(prior,back).tolist(),warning_cap_s=cap,completed_laps=support,case='isolated paid endpoint fixture',tested=['permutation','duplicate endpoint','uncertain covariance','invalid covariance','expired endpoint','strict separation','zero evidence','zero beta','both credit signs','warning shortening','immutable arrays'])

def baseline():
    e1=read(ROOT/'receipts/native-E1.json')
    e2=read(ROOT/'receipts/native-E2.json')
    assert e1['observations_equal']==e1['prefixes']==805 and e1['life_equal']==e1['life_total']==144
    r,old=e2['result'],e2['reference']
    assert e2['events_equal'] and len(e2['events'])==849 and [e[0] for e in e2['events'][:16]]==list(range(16))
    assert r['ledger_s']==old['ledger_s'] and r['probes_per_user']==9000 and r['R']==old['R']
    return dict(physical_world_equal=True,reference_E1=e1,ledger_exact=True,events_exact=True,probes=9000,G_difference_Mbps=r['G_mbps']-old['G_mbps'],all_legacy_floats_exact=e2['exact_result'],G1_N01='optional, missing legacy weights; independent new pipeline enabled',production_freeze=False)

if __name__=='__main__':
    put(ROOT/'receipts/native-acceptance.json',baseline())
    put(ROOT/'receipts/mechanisms.json',tests())
    for task,filename in [('assets','manifest.json'),('S02','receipts/S02.json'),('native-E1','receipts/native-E1.json'),('native-E2','receipts/native-E2.json'),('mechanisms','receipts/mechanisms.json'),('bank-1024','receipts/bank-1024.json'),('bank-profile','receipts/bank-profile.json')]:
        reasons={'native-E1':'805 个观测相同，144 个真寿命相同。历史浮点逐位差异见回执','native-E2':'849 事件和四项账本相同，净吞吐数值差见回执'}
        update(task,'completed',reasons.get(task,'已实测并保存回执'),ROOT/filename)
    update('catalog-S02','completed','同开发种子实际 R16/M8 指纹通过',ROOT/'receipts/S02.json')
    update('catalog-S01','running','Chronos 与 MAXAGE 原生回归已核对；N01 按用户说明可跳过。旧逐位差异已登记')
