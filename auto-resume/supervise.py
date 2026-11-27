import os
import re
import select
import sys
from pathlib import Path

root = Path.cwd()
work = root / 'runs/wikiReviewed5090-fulltext'
prefix = 'wikiReviewed_32_-5(0.95)_ep'
log = work / 'train-fulltext.log'
pidfile = root / 'pid'
def write_pid(pid):
    tmp = pidfile.with_suffix('.auto-next')
    tmp.write_text(f'{pid}\n')
    tmp.replace(pidfile)

def workers():
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args = (proc/'cmdline').read_bytes().decode(errors='replace').rstrip('\0').split('\0')
            if '-m' not in args or '--working_dir' not in args:
                continue
            if args[args.index('-m')+1] != 'kana2kanji.learn' or (proc/'cwd').resolve(strict=True) != root:
                continue
            if (root/args[args.index('--working_dir')+1]).resolve() == work:
                yield int(proc.name)
        except (OSError, IndexError):
            continue

def latest():
    found = []
    for p in work.glob(prefix+'*'):
        m = re.fullmatch(re.escape(prefix)+r'(\d+)(?:_s(\d+))?',p.name)
        if m and p.is_dir():
            found.append((int(m[1]), int(m[2]) if m[2] else float('inf'), p))
    epoch, shard, cp = max(found)
    files = ['model.safetensors','config.json','optimizer.pt'] + (['rng.pt'] if shard != float('inf') else [])
    if not all((cp/n).stat().st_size for n in files):
        raise RuntimeError(f'Incomplete checkpoint {cp}')
    for _, s, other in found:
        if s != float('inf') and other != cp:
            archive = root/'auto-resume/superseded'
            archive.mkdir(exist_ok=True)
            other.rename(archive/other.name)
    return epoch, shard, cp

def main():
    current = list(workers())
    if current:
        worker, = current
        fd = os.pidfd_open(worker)
        write_pid(worker)
        print(f'Monitoring existing trainer PID {worker}',flush=True)
        poll = select.poll()
        poll.register(fd,select.POLLIN)
        poll.poll()
        os.close(fd)
        return 1
    epoch, shard, cp = latest()
    loss = work/'loss.txt'
    history = loss.read_text() if loss.exists() else ''
    if shard == float('inf') and epoch >= 4 and not re.search(rf'^Epoch {epoch} \(grand\): [0-9.eE+-]+$',history,re.M):
        import subprocess
        print(f'Recovering validation for epoch {epoch}',flush=True)
        with log.open('ab') as stream:
            subprocess.run([str(root.parent/'learn/.venv/bin/python'),'-u',str(root/'auto-resume/validate.py'),str(cp),str(epoch)],stdout=stream,stderr=subprocess.STDOUT,check=True)
    if epoch == 30 and shard == float('inf'):
        return 42
    print(f'Resuming from {cp.name}',flush=True)
    write_pid(os.getpid())
    with log.open('ab',buffering=0) as stream:
        os.dup2(stream.fileno(),1)
        os.dup2(stream.fileno(),2)
    os.execl('/bin/bash','bash',str(root/'rollout-1fb909c/resume-fulltext.sh'))

if __name__ == '__main__':
    sys.exit(main())
