from settings import *
import importlib.metadata as im
import platform
import subprocess

def preflight():
    protocol=read(ROOT/'handoff/protocol.json')
    base=protocol['base']
    repo=ROOT/'release'
    def git(*args):return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
    assert git('rev-parse','HEAD')==base['published_commit']
    assert git('rev-parse',base['runtime_commit']+'^{commit}')==base['runtime_commit']
    assert git('diff','--name-only',base['runtime_commit'],'HEAD','--','editions/g1-icc-server-20261128/source')==''
    ref=read(ED/'manifest.json')
    known=ref['files']|ref['modules']
    actual={}
    def check(p,suffix):
        hashes={v for k,v in known.items() if k.endswith(suffix)}
        assert len(hashes)==1 and digest(p) in hashes,(p,hashes)
        actual[str(p)]=hashes.pop()
    check(BACKBONE/'model.safetensors','/chronos_snapshot/model.safetensors')
    check(LEGACY/'training/Chronos-2/7/best.pt','/7/best.pt')
    check(LEGACY/'tubes/Chronos-2/7/bundle.pkl','/7/bundle.pkl')
    for filename in ('runtime/fast_ledger.py','routeclock/scheduler.py','routeclock/radio.py','routeclock/world.py','refine/network.py'):
        check(ENGINE/filename,'/'+filename)
    for seed in (17,29,41):
        suffix=f'fixed_s{seed}_l3_q0/model_20000.pt'
        check(G1/'results/paired_linux_v2/learning/formal'/suffix,suffix)
    sys.path.insert(0,str(G1/'source/g1-server-handoff/tools'))
    from aoi_reference import QuotaGrid
    grid=QuotaGrid(service_us=180000000,budget_us=3000000,fix_us=3100,users=16,quota=849)
    calendar=[[grid.start_us(i),grid.start_us(i)+3100] for i in grid.fixed_indices()]
    p=ED/'E2/calendar_849.json'
    assert digest(p)==base['calendar_sha256'] and read(p)==calendar and sum(b-a for a,b in calendar)==2631900
    actual[str(p)]=digest(p)
    cfg=read(ED/'design/runtime.json')
    packages={k:im.version(k) for k in cfg['packages']}
    res=dict(published_commit=base['published_commit'],runtime_commit=base['runtime_commit'],platform=platform.platform(),python=sys.executable,packages=packages,assets=actual,calendar_count=len(calendar),paid_us=2631900,device='cpu',precision='float32',cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),memory_max=int(Path('/sys/fs/cgroup/memory.max').read_text()),input_root=str(HOME_DATA),new_output_root=str(ROOT),new_cache_root=str(ROOT/'cache'),snapshot=str(BACKBONE),G1_regression='optional per user; old G1 checkpoint and error tube absent',state='verified')
    put(ROOT/'manifest.json',res)
    return res
if __name__=='__main__':preflight()
