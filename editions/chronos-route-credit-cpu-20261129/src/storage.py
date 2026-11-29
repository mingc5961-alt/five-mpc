"""Delete verified release upload copies, verified migration staging and covered runtime cache."""
from settings import HOME_DATA, ROOT, put, digest, read
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import json
import os
import re
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

class Digests(HTMLParser):
    def __init__(self):
        super().__init__()
        self.found={}
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='clipboard-copy' and re.fullmatch('sha256:[a-f0-9]{64}',a.get('value','')):
            name=a.get('aria-label','').removeprefix('Copy to clipboard digest for ')
            self.found[name]=a['value'][7:]

def release_index(tag):
    url='https://github.com/mingc5961-alt/five-mpc/releases/expanded_assets/'+tag
    parser=Digests()
    with urllib.request.urlopen(url,timeout=30) as r:parser.feed(r.read().decode())
    assert parser.found
    return parser.found

def unused():
    # Detect live file, working-directory and memory-map references, as well as symlinks.
    targets=set()
    for pid in Path('/proc').glob('[0-9]*'):
        for loc in [pid/'cwd',*(pid/'fd').glob('*')]:
            try:targets.add(os.readlink(loc))
            except OSError:pass
        try:
            for line in (pid/'maps').read_text().splitlines():
                fields=line.split(None,5)
                if len(fields)==6:targets.add(fields[-1])
        except OSError:pass
    for d,ds,fs in os.walk(HOME_DATA):
        for name in ds+fs:
            p=Path(d)/name
            if p.is_symlink():targets.add(os.path.realpath(p))
    return targets

def plan():
    candidates={}
    tags={'github_upload_stages_20261123':'routeclock-stages-20261123','github_upload_refine_20261121':'routeclock-refine-20261121','github_upload_ch6_complete_20261119':'ch6-fixed-history-20261119','github_upload_fixed_history_20261119':'ch6-fixed-history-20261119','github_upload_20261119':'ch6-20261119'}
    for folder,tag in tags.items():
        hashes=release_index(tag)
        for p in (HOME_DATA/folder/'assets').glob('*'):
            if p.is_file() and not p.is_symlink() and p.name.endswith(('.zip','.tar.gz','.tar.zst')) and p.name in hashes:
                candidates[p]=(hashes[p.name], 'https://github.com/mingc5961-alt/five-mpc/releases/download/'+tag+'/'+urllib.parse.quote(p.name))
    # Keep published cache archives while pruning historical unpacked cache, or point to a verified remote copy.
    import csv
    with (HOME_DATA/'github_upload_stages_20261123/assets/files.csv').open() as f:
        for r in csv.DictReader(f):
            p=HOME_DATA/r['workspace_path']
            if p.parent==HOME_DATA/'routeclock_runtime_cache/paired600' and p.name.endswith('.pkl.gz'):
                archive=HOME_DATA/'github_upload_stages_20261123/assets'/r['asset']
                if archive in candidates:
                    candidates[p]=(r['sha256'],candidates[archive][1]+'#'+r['member'])
    refs=unused()
    def validate(item):
        p,(sha,backup)=item
        if str(p) in refs or p.is_symlink() or not p.is_file():return
        st=p.stat()
        if digest(p)==sha:return dict(path=str(p),sha256=sha,restore=backup,bytes=st.st_size,blocks=st.st_blocks*512 if st.st_nlink==1 else 0,mtime=st.st_mtime_ns,inode=st.st_ino)
    with ThreadPoolExecutor(8) as pool:rows=[v for v in pool.map(validate,candidates.items()) if v]
    # GNU tar --compare checks per-member contents and modes. Remove only archived staging files.
    staging=HOME_DATA/'迁移快照_Bjg5fFi9/staging'
    archive=staging.parent/'RouteClock-resume.tar.zst'
    if staging.exists() and digest(archive)==(archive.with_suffix('.zst.sha256')).read_text().split()[0]:
        result=subprocess.run(['tar','--zstd','--compare','-f',str(archive),'-C',str(staging)],capture_output=True,text=True)
        if result.returncode==0:
            names=subprocess.check_output(['tar','--zstd','-tf',str(archive)],text=True).splitlines()
            for name in names:
                p=staging/name
                if p.is_symlink() or not p.is_file() or str(p) in refs:continue
                st=p.stat()
                rows.append(dict(path=str(p),restore=str(archive)+'#'+name,bytes=st.st_size,blocks=st.st_blocks*512 if st.st_nlink==1 else 0,mtime=st.st_mtime_ns,inode=st.st_ino))
    return rows

def clean():
    rows=plan()
    manifest=ROOT/'receipts/storage-plan.json'
    put(manifest,rows)
    refs=unused()
    done=[]
    for r in rows:
        p=Path(r['path'])
        if str(p) in refs:continue
        st=p.lstat()
        if st.st_ino!=r['inode'] or st.st_mtime_ns!=r['mtime'] or st.st_size!=r['bytes']:continue
        p.unlink()
        done.append(r)
    put(ROOT/'receipts/storage-cleaned.json',dict(files=len(done),logical_bytes=sum(r['bytes'] for r in done),released_allocated_bytes=sum(r['blocks'] for r in done),removed=[r['path'] for r in done]))
if __name__=='__main__':clean()
