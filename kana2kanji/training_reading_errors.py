"""Find specific, auditable reading mismatches in exported BlindX training examples."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import pickle
import re
import tempfile


# Surface, observed erroneous reading, expected reading. Avoid unrestricted
# homograph rules (e.g. 上方); include disambiguating context in the surface.
RULES = {
    '収穫高': ('しゅうかくこう', 'しゅうかくだか'),
    '海岸沿い': ('かいがんそい', 'かいがんぞい'),
    '過眠症': ('かねむりしょう', 'かみんしょう'),
    '今自分が': ('こんじぶんが', 'いまじぶんが'),
    '医歯薬学': ('いはやくがく', 'いしやくがく'),
    '半身で構え': ('はんしんでかまえ', 'はんみでかまえ'),
    '指称する': ('ゆびしょうする', 'ししょうする'),
    '清に朝貢': ('きよしにちょうこう', 'しんにちょうこう'),
    '間に子供は': ('まにこどもは', 'あいだにこどもは'),
    '一軒家': ('いちけんや', 'いっけんや'),
    '四重奏曲': ('よんえそうきょく', 'しじゅうそうきょく'),
    '高架下': ('こうかか', 'こうかした'),
    'ユダヤ人': ('ゆだやにん', 'ゆだやじん'),
    'スキー場': ('すきｰば', 'すきｰじょう'),
    '年間にわたり': ('ねんまにわたり', 'ねんかんにわたり'),
    '硫酸基': ('りゅうさんもと', 'りゅうさんき'),
    '上腕骨の上方': ('じょうわんこつのかみがた', 'じょうわんこつのじょうほう'),
    '親台派閥': ('おやだいはばつ', 'しんたいはばつ'),
    '日本語字幕': ('にっぽんごじまく', 'にほんごじまく'),
}
for day, stem in zip('月火水木金土日', ('げつ','か','すい','もく','きん','ど','にち')):
    RULES[day+'曜日'] = (stem+'ようひ', stem+'ようび')
TERMS = re.compile('|'.join(map(re.escape, RULES)))
KANA = re.compile('[ぁ-ゖ]{1,3}')


COUNTER_ERRORS = {'年間': ('ねんあいだ', 'ねんかん'), '巻': ('まき', 'かん'),
                  '話で登場': ('はなしでとうじょう', 'わでとうじょう'),
                  '分の': ('ふんの', 'ぶんの')}
NUMBERED_TERM = re.compile(r'(?P<n>[0-9０-９]+)(?P<unit>年間|巻|話で登場|分の(?=[0-9０-９]))')
FULLWIDTH_DIGITS = str.maketrans('０１２３４５６７８９', '0123456789')


def reading_flags(target, reading):
    """Require a surface and its bad reading; use adjacent hiragana as anchors."""
    flags = []
    for match in TERMS.finditer(target):
        term = match[0]
        bad, good = RULES[term]
        if term == 'ユダヤ人' and target.startswith(('人形', '人間', '人類'), match.end()-1):
            continue
        if bad not in reading:
            continue
        start, end = match.span()
        left = re.search('[ぁ-ゖ]{1,3}$', target[max(0, start-3):start])
        right = KANA.match(target, end)
        prefix = left[0] if left else ''
        suffix = right[0] if right else ''
        # Repeated unanchored readings cannot reliably be assigned to one
        # particular occurrence; report only a sentence-level review candidate.
        if prefix + bad + suffix in reading:
            flags.append(dict(surface=term, start=start, end=end, observed=bad,
                              alternatives=[good]))
    # Match the same literal number on both sides to avoid confusing counts
    # elsewhere in the sentence. The spoken-number variants need separate alignment.
    for match in NUMBERED_TERM.finditer(target):
        number = match['n']
        unit = match['unit']
        if unit == '巻' and target[max(0, match.start()-1):match.start()] != '第':
            continue
        observed, correct = COUNTER_ERRORS[unit]
        number = number.translate(FULLWIDTH_DIGITS)
        if re.search(r'(?<![0-9])' + number + observed, reading):
            flags.append(dict(surface=match[0], start=match.start(), end=match.end(),
                              observed=number+observed, alternatives=[number+correct]))
    return flags


def scan_shard(args):
    path, folder = args
    with path.open('rb') as stream:
        data = pickle.load(stream)
    counts = Counter()
    total = 0
    with gzip.open(folder / (path.stem + '.jsonl.gz'), 'wt', encoding='utf8') as out:
        for index, (target, reading) in enumerate(zip(data['target'], data['input'], strict=True)):
            flags = reading_flags(target, reading)
            if flags:
                row = dict(shard=path.name, row_index=index, target=target, input=reading, evidence=flags)
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
                counts.update({term: 1 for term in {f['surface'] for f in flags}})
                total += 1
    return dict(shard=path.name, examined=len(data['target']), candidates=total, terms=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=16, choices=range(1,17))
    args = parser.parse_args()
    paths = sorted(args.dataset.glob('train_*.pkl'), key=lambda p: int(p.stem.split('_')[-1]))
    if not paths or args.output.exists():
        parser.error('Expected training shards and a new output directory')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / 'results'
        stage.mkdir()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            reports = list(pool.map(scan_shard, ((p,stage) for p in paths)))
        summary = dict(examined=sum(r['examined'] for r in reports),
                       candidates=sum(r['candidates'] for r in reports), shards=reports)
        (stage/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
        stage.rename(args.output)
        print(summary['examined'], summary['candidates'])


if __name__ == '__main__':
    main()
