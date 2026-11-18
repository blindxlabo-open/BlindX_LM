"""Copy paired Wiki data while repairing high-confidence reading errors."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import shutil

import pandas as pd


EXACT_FIXES = {
    ('ふじわら', 'ふじわらむーびっく'): 'ふじわら',
    ('みお', 'みおしゅごうがーる'): 'みお',
    ('ワフー', 'わふーじょーじれゔぃんでぃくそんー'): 'わふー',
}
CHECK_LABELS = {'一人', '上手', '下手', *[surface for surface, _ in EXACT_FIXES]}
HAN = re.compile(r'[々〆\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]')
COUNTER_AFTER = ('きり', '用', '横綱', '当たり', 'あたり')
SUMO_AFTER = ('投げ', '投', '出し投げ', '出し投', '捻り', 'ひねり', 'まわし', '廻し')


def correction(surface, reading, before, after):
    if fix := EXACT_FIXES.get((surface, reading)):
        return fix, 'unrelated_dictionary_alias'
    if surface == '一人' and reading == 'かずと':
        if (after.startswith(COUNTER_AFTER)
                or (before.endswith('の') and after.startswith(('、', '・', 'を', 'の', 'で', 'に', 'が', 'だった', 'である')))
                or (before.endswith('お') and after.startswith(('お一人', 'の')))
                or (before.endswith('ただ') and after.startswith(('、', '曠野', 'で', 'が')))
                or (before.endswith('項羽には') and after.startswith('、范増'))
                or (before.endswith('君が') and after.startswith('越ゆらむ'))
                or after.startswith(('なのか？みんな', 'で突っ込みを入れる'))):
            return 'ひとり', 'person_counter'
    if surface in {'上手', '下手'} and reading in {'じょうず', 'へた'}:
        full_grip = ((before.endswith('低く当たってすぐに右') and after.startswith('と左上手をとり'))
                     or (before.endswith('右下手と左') and after.startswith('をとり、胸を')))
        if after.startswith(SUMO_AFTER) or full_grip:
            return ('うわて' if surface == '上手' else 'したて'), 'sumo_grip'
    return reading, None


def fix_pair(readings, labels):
    fixes = []
    if CHECK_LABELS.isdisjoint(labels):
        return readings, fixes
    revised = list(readings)
    for position, (reading, surface) in enumerate(zip(readings, labels)):
        if surface not in CHECK_LABELS:
            continue
        before = ''.join(labels[max(0, position - 12):position])
        after = ''.join(labels[position + 1:position + 13])
        fixed, rule = correction(surface, reading, before, after)
        if rule is not None:
            revised[position] = fixed
            fixes.append((position, surface, reading, fixed, rule))
    return (revised if fixes else readings), fixes


def process(job):
    source, target = job
    frame = pd.read_pickle(source)
    if list(frame.columns) != ['input', 'target'] or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError(f'Unknown dataset format: {source}')
    revisions, flagged, examples = Counter(), Counter(), []
    changed_rows = 0
    column = frame.columns.get_loc('input')
    stride = max(1, len(frame) // 2500)
    for row, (readings, labels) in enumerate(frame.itertuples(index=False, name=None)):
        if not isinstance(readings, (list, tuple)) or not isinstance(labels, (list, tuple)) or len(readings) != len(labels):
            raise ValueError(f'Unaligned dataset row: {source.name}:{row}')
        revised, fixes = fix_pair(readings, labels)
        if fixes:
            frame.iat[row, column] = revised
            changed_rows += 1
            for position, surface, old, new, rule in fixes:
                revisions[rule] += 1
                if len(examples) < 30:
                    context = ''.join(labels[max(0, position - 7):position + 8])
                    examples.append(dict(row=row, surface=surface, old=old, new=new, rule=rule, context=context))
        if row % stride == 0:
            flagged.update((surface, reading) for reading, surface in zip(revised, labels) if HAN.search(reading))
    tmp = target.with_suffix('.pkl.tmp')
    if changed_rows:
        frame.to_pickle(tmp)
    else:
        shutil.copyfile(source, tmp)
    tmp.rename(target)
    return dict(file=source.name, rows=len(frame), changed_rows=changed_rows, fixes=dict(revisions),
                example_changes=examples,
                unconverted_kanji_sample=[dict(surface=key[0], reading=key[1], count=count)
                                          for key, count in flagged.most_common(30)])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--file', action='append', default=[])
    args = parser.parse_args()
    sources = sorted(args.source.glob('*.pkl'))
    if args.file:
        sources = [path for path in sources if path.name in args.file]
        if {path.name for path in sources} != set(args.file):
            parser.error('One or more requested files are missing')
    if not sources or args.workers <= 0:
        parser.error('No data files or invalid worker count')
    if args.source.resolve() == args.output.resolve():
        parser.error('The output must use a separate directory')
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(path, args.output / path.name) for path in sources]
    results = []
    with (args.output / 'audit-progress.jsonl').open('x', encoding='utf-8') as log:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(process, jobs):
                results.append(result)
                log.write(json.dumps(result, ensure_ascii=False) + '\n')
                log.flush()
                print(f"{result['file']}: {result['rows']:,} rows checked, {result['changed_rows']:,} changed", flush=True)
    counts = Counter()
    for result in results:
        counts.update(result['fixes'])
    summary = dict(source=str(args.source), files=len(results), rows=sum(r['rows'] for r in results),
                   changed_rows=sum(r['changed_rows'] for r in results), fixes=dict(counts))
    (args.output / 'audit-summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
