from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HOME_DATA = ROOT.parent
LEGACY = HOME_DATA / 'routeclock_runs/confirm_0db'
ENGINE = LEGACY / 'work/code/routeclock_refine'
ED = ROOT / 'release/editions/chronos-route-849-20261128'
G1 = ROOT / 'release/editions/g1-icc-server-20261128'
BACKBONE = (HOME_DATA / 'routeclock_inputs_20261120/chronos').resolve()
PYTHON = HOME_DATA / 'server_assessment/venv/bin/python'
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.update(CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
sys.dont_write_bytecode = True
sys.path.insert(0,str(ENGINE))

def read(path):
    return json.loads(Path(path).read_bytes())

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def write(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
    os.replace(f.name,path)

def put(path,obj):
    write(path,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False).encode())

def signature(arr):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
