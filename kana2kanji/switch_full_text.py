"""On the training host, fork the running trainer after its current epoch's validation."""
import argparse
import json
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile
import time

import psutil


def option(args, key):
    if args.count(key) != 1:
        raise ValueError(f'Expected one {key} in the running trainer command')
    return args.index(key) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--epoch', type=int, required=True, help='Currently running epoch number')
    parser.add_argument('--data', type=Path, required=True)
    opts = parser.parse_args()
    process = psutil.Process(opts.pid)
    args = process.cmdline()
    if args[option(args, '-m')] != 'kana2kanji.learn' or process.children():
        raise ValueError('Select the actual kana2kanji.learn worker PID')
    cwd = Path(process.cwd())
    env = process.environ()
    data = opts.data.resolve(strict=True)
    manifest = json.loads((data/'manifest.json').read_text(encoding='utf8'))
    if manifest['training_format'] != 'alternating_full_text_v1':
        raise ValueError('Unexpected dataset format')
    work_arg = option(args, '--working_dir')
    old = (cwd/args[work_arg]).resolve(strict=True)
    new = old.with_name(old.name+'-fulltext')
    if new.exists():
        raise FileExistsError(new)
    args[work_arg] = str(new)
    for flag, split in [('--train_df','train'),('--test_df','val')]:
        i = option(args, flag)
        if Path(args[i]).name != split or (cwd/args[i]).parent.resolve().name != manifest['parent']:
            raise ValueError(f'Dataset parent mismatch for {flag}')
        if i+1 < len(args) and not args[i+1].startswith('--'):
            raise ValueError(f'Expected one dataset for {flag}')
        if not (data/(split+'_1.pkl')).is_file():
            raise FileNotFoundError(split)
        args[i] = str(data/split)
    if '--epoch3_readings' in args:
        i = option(args,'--epoch3_readings')
        del args[i-1:i+1]
    # Use the same venv as the watcher when the original argv starts with a bare python.
    if not Path(args[0]).is_absolute():
        import sys
        args[0] = sys.executable
    probe = ("from kana2kanji.learn import epoch_dataset; "
             "d=dict(input=['a'],target=['A'],context_input=['ba'],context_target=['BA'],context_phase=[1]); "
             "assert epoch_dataset(d,0,True).labels==['BA']")
    subprocess.run([args[0],'-c',probe],cwd=cwd,env=env,check=True)
    ep = opts.epoch
    snapshots = [p for p in old.iterdir() if p.is_dir() and re.search(r'_ep\d+(?:_s\d+)?$',p.name)]
    if not snapshots or max(int(re.search(r'_ep(\d+)',p.name)[1]) for p in snapshots) != ep:
        raise ValueError('Epoch differs from the latest saved checkpoint')
    print(f'Waiting for epoch {ep} validation in {old}',flush=True)
    while True:
        if not process.is_running():
            raise RuntimeError('Original trainer exited before handover')
        loss = old/'loss.txt'
        if loss.exists() and re.search(rf'^Epoch {ep} \(grand\): [\d.eE+-]+$',loss.read_text().strip(),re.M):
            break
        time.sleep(3)
    checkpoint, = old.glob(f'*_ep{ep}')
    if not all((checkpoint/f).is_file() for f in ('model.safetensors','config.json','optimizer.pt')):
        raise ValueError('Incomplete epoch checkpoint')
    new.mkdir()
    # Publish the clone before stopping the old process.
    with tempfile.TemporaryDirectory(dir=new) as tmp:
        clone = Path(tmp)/checkpoint.name
        shutil.copytree(checkpoint,clone)
        clone.rename(new/checkpoint.name)
    process.terminate()
    process.wait(timeout=60)
    kw = dict(cwd=cwd,env=dict(env,PYTHONUNBUFFERED='1'),stdin=subprocess.DEVNULL,stderr=subprocess.STDOUT)
    if os.name == 'nt':
        kw['creationflags'] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw['start_new_session'] = True
    with (new/'train-fulltext.log').open('ab') as log:
        job = subprocess.Popen(args,stdout=log,**kw)
    print(f'Started PID {job.pid}. Log: {new}/train-fulltext.log',flush=True)


if __name__ == '__main__':
    main()
