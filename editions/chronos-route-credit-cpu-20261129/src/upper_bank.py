from bank import FOLDER,parallel,VERSION
from settings import *
from progress import update
import numpy as np

def expand():
    evidence=read(ROOT/'receipts/bank-1024.json')
    rows=read(FOLDER/'manifest.json')['flights']
    for end in (4096,16384):
        index=FOLDER/f'manifest-{end}.json'
        key=f'bank-{end}'
        if index.exists():
            rows=read(index)['flights']
            continue
        update(key,'running',f'嵌套扩容 {len(rows)} → {end}',pid=os.getpid())
        added,s=parallel(range(len(rows),end),48,True,f'{end} 航次扩容')
        rows+=added
        assert len({r['sha256'] for r in rows})==end
        put(index,dict(version=VERSION,flights=rows,performance=s,previous=1024 if end==4096 else 4096))
        update(key,'completed',f'累计 {end} 独立航次',index)
    reg=[r for r in rows if r['group']!='no_reusable_path']
    from collections import Counter
    assert set(Counter(r['template'] for r in reg).values())=={32} and len(reg)==12288
    draws={}
    for draw in range(3):
        rng=np.random.default_rng(9122026+draw)
        by_family={}
        for r in reg:by_family.setdefault(r['template'],[]).append(r['sortie'])
        order=[rng.permutation(v) for v in by_family.values()]
        rand=rng.permutation([r['sortie'] for r in rows if r['group']=='no_reusable_path'])
        draws[draw]={}
        for count in (1024,4096,16384):
            ids=[int(x) for v in order for x in v[:count//512]]+rand[:count//4].tolist()
            assert len(set(ids))==count
            draws[draw][count]=ids
    put(FOLDER/'draws.json',draws)
if __name__=='__main__':expand()
