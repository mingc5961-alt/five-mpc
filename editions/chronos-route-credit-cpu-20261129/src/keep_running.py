from settings import *
from pathlib import Path
import time,fcntl,subprocess
def active(path):
    with path.open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def main():
    lock=(ROOT/'queue/keep-running.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        if not active(ROOT/'queue/controller.lock'):
            with (ROOT/'logs/controller.log').open('ab',buffering=0) as log:
                p=subprocess.Popen(['python3','-B','src/controller.py'],cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
                p.wait()
        time.sleep(10)
if __name__=='__main__':main()
