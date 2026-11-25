"""Build full-reading/full-surface windows from reviewed shards and audited sentence IDs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import pickle
import re

from kana2kanji.epoch3_readings import apply_reading_patch

START, END = '<extra_id_0>', '<extra_id_1>'
FORMAT = 'alternating_full_text_v1'


def identity(target, context):
    return target, (context or '').partition(START)[0]


def convert(source, template, ids, split):
    # V7 has filtered/reordered rows. Use the original shard only for provenance.
    positions = {}
    if template is not None:
        for pos, (target, context) in enumerate(zip(template['target'], template['context_input'], strict=True)):
            key = identity(target, context)
            positions[key] = None if key in positions else pos
    pairs = []
    by_id = {}
    for i, (raw, target) in enumerate(zip(source['input'], source['target'], strict=True)):
        if split == 'train':
            reading = raw
            pos = positions.get(identity(target, source['context_input'][i])) if template is not None else i
        else:
            prefix, marker, tail = raw.partition(START)
            if marker and not tail.endswith(END):
                raise ValueError('Malformed legacy evaluation input')
            reading = tail[:-len(END)] if marker else raw
            pos = i
        key = ids[pos] if pos is not None else None
        pairs.append((key, reading, target))
        if key is not None:
            if key in by_id:
                raise ValueError('Duplicate sentence ID')
            by_id[key] = reading, target
    out = {'input': [], 'target': []}
    if split == 'train':
        out.update(context_phase=source['context_phase'], context_input=[], context_target=[])
    multi = 0
    for key, reading, target in pairs:
        x, y = reading, target
        if key is not None:
            para, n = key
            while (para, n-1) in by_id:
                px, py = by_id[para, n-1]
                if len(px)+len(x)>256 or len(py)+len(y)>256:
                    break
                x, y = px+x, py+y
                n -= 1
        grouped = x != reading
        multi += grouped
        if split == 'train':
            out['context_input'].append(x if grouped else None)
            out['context_target'].append(y if grouped else None)
        out['input'].append(reading if split == 'train' else x)
        out['target'].append(target if split == 'train' else y)
    return out, multi


def shard(root, destinations, patch, split, name, ids):
    def load(folder):
        with (folder/name).open('rb') as f:
            data = pickle.load(f)
            if folder == root and patch and split == 'train':
                apply_reading_patch(data, f, patch)
            return data
    base = load(root)
    if len(ids) != len(base['target']):
        raise ValueError(name)
    stats = []
    for folder, dest in destinations:
        source = base if folder == root else load(folder)
        template = base if folder != root and split == 'train' else None
        if folder != root and split != 'train' and source != base:
            raise ValueError('Expected shared validation/test rows')
        out, multi = convert(source, template, ids, split)
        with (dest/name).open('wb') as f:
            pickle.dump(out, f, protocol=4)
        stats.append((len(out['target']), multi))
    return split, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'filtered', 'audit', 'out'):
        p.add_argument(arg, type=Path)
    p.add_argument('--reading-patch', type=Path)
    p.add_argument('--workers', type=int, default=16)
    a = p.parse_args()
    dests = [(folder, a.out/(folder.name+'-fulltext')) for folder in (a.base,a.filtered)]
    for _, dest in dests:
        dest.mkdir(parents=True, exist_ok=False)
    totals = [Counter(),Counter()]
    windows = [Counter(),Counter()]
    def collect(job):
        split, stats = job.result()
        for i,(rows, multi) in enumerate(stats):
            totals[i][split] += rows
            windows[i][split] += multi
    with ProcessPoolExecutor(a.workers) as pool:
        for split in ('val','test','train'):
            pending = []
            with gzip.open(a.audit/(split+'.groups.jsonl.gz'),'rb') as stream:
                files = sorted(a.base.glob(split+'_*.pkl'),key=lambda q:int(q.stem.split('_')[-1]))
                for path in files:
                    ids = []
                    for _ in range(50000):
                        line = stream.readline()
                        if not line:
                            break
                        match = re.match(rb'\{"id": "([^"]+):(\d+)"',line)
                        if not match:
                            raise ValueError('Unexpected audited ID')
                        ids.append((match[1],int(match[2])))
                    pending.append(pool.submit(shard,a.base,dests,a.reading_patch,split,path.name,ids))
                    if len(pending)>=a.workers:
                        collect(pending.pop(0))
                    if len(ids) and int(path.stem.split('_')[-1])%50==0:
                        print(split,path.name,flush=True)
                if stream.readline():
                    raise ValueError('Extra audit rows')
            for job in pending:
                collect(job)
    for i,(folder,dest) in enumerate(dests):
        expected = json.loads((folder/'manifest.json').read_text(encoding='utf8'))['exported']
        if totals[i] != expected:
            raise ValueError((totals[i],expected))
        manifest = dict(training_format=FORMAT, exported=totals[i], multi_available=windows[i],
                        parent=folder.name, reading_patch=a.reading_patch.name if i==0 and a.reading_patch else None)
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
        print(manifest,flush=True)


if __name__ == '__main__':
    main()
