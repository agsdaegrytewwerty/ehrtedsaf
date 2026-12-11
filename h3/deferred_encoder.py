"""Fetch the optional H3 encoder only after the worker begins sampling."""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request


def has_running_sampler(queue):
    for job in queue.get('queue_running', []):
        if not isinstance(job, list) or len(job) < 3 or not isinstance(job[2], dict):
            continue
        if any(isinstance(node, dict) and node.get('class_type') == 'SamplerCustomAdvanced'
               for node in job[2].values()):
            return True
    return False


def main():
    url = f"http://127.0.0.1:{sys.argv[1]}/queue"
    while True:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                sampling = has_running_sampler(json.load(response))
        except (OSError, ValueError, urllib.error.URLError):
            sampling = False
        if sampling:
            result = subprocess.run([sys.executable, '/opt/projectswift-h3/prepare_bf16_worker.py', '--encoder-only'])
            if result.returncode == 0:
                return
            print('Deferred encoder download failed; retrying in 60 seconds', flush=True)
            time.sleep(60)
        else:
            time.sleep(5)


if __name__ == '__main__':
    main()
