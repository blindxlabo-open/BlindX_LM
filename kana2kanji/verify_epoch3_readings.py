"""Verify all aligned training columns before handing the overlay to another machine."""
import hashlib
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from kana2kanji.epoch3_readings import apply_reading_patch

def check(args):
    path, archive=args
    with path.open('rb') as f:
        data=pickle.load(f)
        before={k:list(v) for k,v in data.items()}
        apply_reading_patch(data,f,archive)
    assert before['target']==data['target'] and before['context_phase']==data['context_phase']
    changed=0
    for old,new,c,d in zip(before['input'],data['input'],before['context_input'],data['context_input'],strict=True):
        if old!=new:
            changed+=1
            if c is None:
                assert d is None
            else:
                suffix='<extra_id_0>'+old+'<extra_id_1>'
                assert c.endswith(suffix)
                assert d==c[:-len(suffix)]+'<extra_id_0>'+new+'<extra_id_1>' and len(d)<=256
        else:
            assert c==d
    return len(data['target']),changed

if __name__=='__main__':
    base,archive=map(Path,sys.argv[1:])
    with ZipFile(archive) as z:
        summary=json.loads(z.read('summary.json'))
    with ProcessPoolExecutor(16) as pool:
        results=list(pool.map(check,((p,archive) for p in base.glob('train_*.pkl'))))
    rows,changed=map(sum,zip(*results))
    assert len(results)==344 and rows==17162453 and changed==summary['applied']
    print('Verified',len(results),'shards,',rows,'rows,',changed,'changed readings')
