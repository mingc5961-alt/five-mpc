#!/usr/bin/env python3
"""Run a real research phase or read the queue. Execute with the pinned scientific Python."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from settings import *
import argparse
import fcntl
import subprocess
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('phase',choices=('preflight','smoke','profile','bank','upper-bank','fit','replay-fit','value-labels','development','freeze','final-smoke','confirmation-e1','confirmation-e2','report','status','watch','morning-check'))
    phase=a.parse_args().phase
    if phase in ('status','watch'):
        from progress import plain
        import time
        while True:
            print(plain(),flush=True)
            if phase=='status':return
            time.sleep(5);print('\033[2J\033[H',end='')
    if sys.prefix!=str(HOME_DATA/'server_assessment/venv'):
        os.execv(str(PYTHON),[str(PYTHON),'-B',str(Path(__file__)),phase])
    guard=(ROOT/'queue'/('stage-'+phase+'.lock')).open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if phase=='preflight':
        from manifest import preflight
        preflight()
    elif phase=='smoke':
        for s in ('scenes','native_regression','accept','panels'):
            subprocess.run([str(PYTHON),'-B',str(ROOT/f'src/{s}.py')],check=True)
    elif phase in ('bank','upper-bank'):
        if not (ROOT/'receipts/bank-1024.json').is_file():
            from bank import main as small
            small()
        from upper_bank import expand
        expand()
    elif phase=='profile':
        from estimate import estimate
        estimate()
    elif phase=='morning-check':
        from progress import overview
        put(ROOT/'receipts/morning-check.json',overview())
    else:
        import stagework
        from experiment_stats import report
        methods={'fit':stagework.fit,'replay-fit':stagework.fit,'value-labels':stagework.value_stage,'development':stagework.development,'freeze':stagework.freeze,'final-smoke':stagework.smoke,'confirmation-e1':stagework.confirmation_e1,'confirmation-e2':stagework.confirmation_e2,'report':report}
        methods[phase]()
if __name__=='__main__':main()
