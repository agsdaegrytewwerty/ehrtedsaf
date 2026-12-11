"""Stop ComfyUI if its resident memory reaches the configured limit."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

limit = int(os.environ.get('PROJECTSWIFT_H3_RSS_LIMIT_GIB', '29')) * 1024 * 1024
child = subprocess.Popen(sys.argv[1:])

def stop(_signum, _frame):
    if child.poll() is None:
        child.terminate()

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
while child.poll() is None:
    try:
        for line in Path(f'/proc/{child.pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:') and int(line.split()[1]) >= limit:
                print('H3 RAM guard reached; stopping ComfyUI', flush=True)
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                break
    except FileNotFoundError:
        break
    time.sleep(0.2)
sys.exit(child.wait())
