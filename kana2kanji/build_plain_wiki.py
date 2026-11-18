"""Build audited single-sentence Wiki pairs with literal and kana input variants."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from jaconv import kata2hira
import pandas as pd

from kana2kanji.audit_wiki_readings import HAN
from kana2kanji.create_context_data import BRACKETS, TERMINATORS


ASCII_FORM = re.compile(r'[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*\Z')
ASCII_NUMBER = re.compile(r'[+−-]?[0-9]+(?:[.,][0-9]+)*\Z')
ASCII_IN_TEXT = re.compile(r'[0-9A-Za-z０-９Ａ-Ｚａ-ｚ]')
NUMBER_COUNTER = re.compile(r'(0|[1-9][0-9]{0,3})(年|月|日|時|分|人|円)\Z')
BAD_READING = re.compile(r'[^\x20-\x7e\u3041-\u309f\u30fb-\u30fc\u2000-\u206f\u2212\u3000-\u303f\uff01-\uff5e￥°×±・]')
MARKER = re.compile(r'<extra_id_[0-9]+>')
COUNTERS = {'年': 'ねん', '月': 'がつ', '日': 'にち', '時': 'じ', '分': 'ふん', '人': 'にん', '円': 'えん'}
LETTER_NAMES = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', (
    'えー', 'びー', 'しー', 'でぃー', 'いー', 'えふ', 'じー', 'えいち', 'あい', 'じぇい',
    'けー', 'える', 'えむ', 'えぬ', 'おー', 'ぴー', 'きゅー', 'あーる', 'えす', 'てぃー', 'ゆー',
    'ゔぃー', 'だぶりゅー', 'えっくす', 'わい', 'ぜっと',
)))
INITIALISMS = frozenset('AI API BBC CD CPU DVD GPU GPS HTML IC IP IT JR LED NHK PDF PC SNS TV URL USB'.split())
EXTRA_NAMES = {'NHK': ('えぬえいちけい',), 'JR': ('じぇーあーる',), 'NASA': ('なさ',),
               'NATO': ('なとー',), 'UNESCO': ('ゆねすこ',), 'iPhone': ('あいふぉーん',),
               'iPad': ('あいぱっど',), 'Wi-Fi': ('わいふぁい',), 'WiFi': ('わいふぁい',),
               'Google': ('ぐーぐる',), 'YouTube': ('ゆーちゅーぶ',)}
DAY = {1: 'ついたち', 2: 'ふつか', 3: 'みっか', 4: 'よっか', 5: 'いつか', 6: 'むいか',
       7: 'なのか', 8: 'ようか', 9: 'ここのか', 10: 'とおか', 14: 'じゅうよっか',
       20: 'はつか', 24: 'にじゅうよっか'}
DIGITS = ('れい', 'いち', 'に', 'さん', 'よん', 'ご', 'ろく', 'なな', 'はち', 'きゅう')
SUSPECT_ALIAS = {('デイヴィス', 'でいゔぃすあんどりゅー'): 'でいゔぃす'}


def cardinal(number):
    if number < 10:
        return DIGITS[number]
    thousands, rest = divmod(number, 1000)
    hundreds, rest = divmod(rest, 100)
    tens, ones = divmod(rest, 10)
    return (('', 'せん', 'にせん', 'さんぜん', 'よんせん', 'ごせん', 'ろくせん', 'ななせん', 'はっせん', 'きゅうせん')[thousands]
            + ('', 'ひゃく', 'にひゃく', 'さんびゃく', 'よんひゃく', 'ごひゃく', 'ろっぴゃく', 'ななひゃく', 'はっぴゃく', 'きゅうひゃく')[hundreds]
            + (('' if tens == 1 else DIGITS[tens]) + 'じゅう' if tens else '')
            + (DIGITS[ones] if ones else ''))


@lru_cache(maxsize=8192)
def counter_names(number, unit, date=False, duration=False, minute=False):
    spoken = cardinal(number)
    if unit == '人':
        return {1: ('ひとり',), 2: ('ふたり',), 4: ('よにん',), 7: ('ななにん', 'しちにん')}.get(number, (spoken + 'にん',))
    if unit == '月':
        if not 1 <= number <= 12:
            return ()
        return ({4: 'し', 7: 'しち', 9: 'く'}.get(number, spoken) + 'がつ',)
    if unit == '時':
        if not 0 <= number <= 24:
            return ()
        if number == 7:
            return ('しちじ', 'ななじ')
        return ({4: 'よ', 9: 'く'}.get(number, spoken) + 'じ',)
    if unit == '日':
        if not 1 <= number <= 31:
            return ()
        if date:
            return (DAY.get(number, spoken + 'にち'),)
        if duration:
            return ('いちにち' if number == 1 else DAY.get(number, spoken + 'にち'),)
        return ()
    if unit == '分':
        if not minute or number > 59:
            return ()
        rest = number % 10
        if not rest and number:
            prefix = spoken.removesuffix('じゅう')
            return (prefix + 'じゅっぷん', prefix + 'じっぷん')
        endings = {1: ('いち', 'いっぷん'), 3: ('さん', 'さんぷん'), 4: ('よん', 'よんぷん'),
                   6: ('ろく', 'ろっぷん'), 8: ('はち', 'はっぷん')}
        if rest in endings:
            start, end = endings[rest]
            return (spoken.removesuffix(start) + end,)
        return (spoken + 'ふん',)
    if unit == '年' and number % 10 == 4:
        return (spoken.removesuffix('よん') + 'よねん', spoken + 'ねん')
    if unit == '円' and number == 0:
        return ('れいえん', 'ぜろえん')
    return (spoken + COUNTERS[unit],)


def boundaries(tokens):
    start = 0
    brackets = []
    for index, token in enumerate(tokens):
        if token in BRACKETS:
            brackets.append(BRACKETS[token])
        elif brackets and token == brackets[-1]:
            brackets.pop()
        if token in TERMINATORS and not brackets and (index + 1 == len(tokens) or tokens[index + 1] not in TERMINATORS):
            yield start, index + 1
            start = index + 1
    if start < len(tokens):
        yield start, len(tokens)


def reading_options(readings, surfaces):
    """Return a baseline spelling and single-span replacements for a sentence."""
    index = 0
    base, choices = [], []
    while index < len(surfaces):
        surface = surfaces[index]
        original = readings[index]
        span = 1
        if not ASCII_IN_TEXT.search(surface) and (surface, original) not in SUSPECT_ALIAS:
            base.append(original)
            index += 1
            continue
        form = unicodedata.normalize('NFKC', surface)
        matched = NUMBER_COUNTER.fullmatch(form)
        if (matched is None and form.isascii() and form.isdecimal() and index + 1 < len(surfaces)
                and surfaces[index + 1] in COUNTERS):
            matched = NUMBER_COUNTER.fullmatch(form + surfaces[index + 1])
            if matched:
                span = 2
                original += readings[index + 1]
        options = ()
        category = None
        if matched:
            digits, unit = matched.groups()
            before = ''.join(surfaces[max(0, index - 5):index])[-18:]
            after = ''.join(surfaces[index + span:index + span + 5])[:18]
            adjacent_numeric = bool(before) and before[-1] in '0123456789０１２３４５６７８９.,:−-'
            spoken = () if adjacent_numeric else counter_names(
                int(digits), unit, date=bool(re.search(r'月\s*$', before)),
                duration=after.startswith(('間', '当たり', 'あたり')),
                minute=bool(re.search(r'時\s*$', before)),
            )
            glyphs = ''.join(char for char in surface if char in '0123456789０１２３４５６７８９')
            options = (digits + COUNTERS[unit], glyphs + COUNTERS[unit], *spoken)
            category = 'number_counter'
        elif ASCII_FORM.fullmatch(form):
            options = (surface,)
            lexical = EXTRA_NAMES.get(form, ())
            spelled = form in INITIALISMS
            if form == 'UTC':
                nearby = ''.join(surfaces[max(0, index - 8):index + 8])
                spelled = bool(re.search(r'協定世界時|世界標準時|\d[時分:：]|UTC[+−-]\d', nearby))
            if form in LETTER_NAMES and index + 1 < len(surfaces):
                spelled = surfaces[index + 1].startswith(('型', '組', '班', '級', '案', '判', '線', '列', '面'))
            if spelled:
                options += (''.join(LETTER_NAMES[ch] for ch in form),)
            options += lexical
            category = 'letters'
        elif ASCII_NUMBER.fullmatch(form):
            # A bare number may be a code, digit string or identifier.
            options = (surface,)
            category = 'literal_number'
        elif fix := SUSPECT_ALIAS.get((surface, original)):
            options = (fix,)
            category = 'dictionary_alias'
        options = tuple(dict.fromkeys(options))
        base_reading = original if not options or original in options else options[0]
        if options and (base_reading != original or len(options) > 1):
            choices.append((len(base), category, base_reading != original, options))
        base.append(base_reading)
        index += span
    return base, choices


def process(job):
    source, target, partition, slot, max_variants = job
    frame = pd.read_pickle(source)
    if list(frame.columns) != ['input', 'target']:
        raise ValueError(f'Unexpected dataset schema: {source}')
    stats = Counter(source_rows=len(frame))
    buffer, reports, files = [], [], []

    def flush():
        if not buffer:
            return
        part = slot * 1000 + len(files) + 1
        filename = f'{partition}_{part}.pkl'
        pd.DataFrame(buffer, columns=['input', 'target']).to_pickle(target / filename)
        files.append(filename)
        buffer.clear()

    for row, (readings, labels) in enumerate(frame.itertuples(index=False, name=None)):
        if not isinstance(readings, (list, tuple)) or not isinstance(labels, (list, tuple)) or len(readings) != len(labels):
            raise ValueError(f'Unaligned row in {source.name}: {row}')
        for start, end in boundaries(labels):
            stats['segments'] += 1
            surfaces = labels[start:end]
            original = readings[start:end]
            sentence = ''.join(surfaces).strip()
            if (not 2 <= len(sentence) <= 256 or not HAN.search(sentence) or MARKER.search(sentence)):
                stats['excluded_target'] += 1
                continue
            if ASCII_IN_TEXT.search(sentence) or 'デイヴィス' in sentence:
                base, options = reading_options(original, surfaces)
            else:
                base, options = original, []
            reading = kata2hira(''.join(base)).strip()
            if (not 2 <= len(reading) <= 256 or HAN.search(reading)
                    or BAD_READING.search(reading) or MARKER.search(reading)):
                stats['excluded_reading'] += 1
                if len(reports) < 30:
                    reports.append(dict(row=row, target=sentence, reading=reading))
                continue
            buffer.append((reading, sentence))
            stats['base_pairs'] += 1
            stats['corrected_spans'] += sum(updated for _, _, updated, _ in options)
            if partition == 'train' and max_variants and options:
                variants = {}
                for index, category, _, alternatives in options:
                    for alt in alternatives:
                        variant = kata2hira(''.join(base[:index]) + alt + ''.join(base[index + 1:])).strip()
                        if variant != reading and len(variant) <= 256 and not BAD_READING.search(variant):
                            variants.setdefault(variant, category)
                if variants:
                    offset = int.from_bytes(hashlib.blake2s(sentence.encode(), digest_size=2).digest(), 'big') % len(variants)
                    candidates = list(variants.items())
                    selected = (candidates[offset:] + candidates[:offset])[:max_variants]
                    for variant, category in selected:
                        buffer.append((variant, sentence))
                        stats['variant_' + category] += 1
            if len(buffer) >= 100_000:
                flush()
    flush()
    return dict(source=source.name, counts=dict(stats), files=files, review=reports)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--variants-per-sentence', type=int, default=2)
    parser.add_argument('--file', action='append', default=[])
    args = parser.parse_args()
    sources = sorted(args.source.glob('*.pkl'))
    if args.file:
        sources = [path for path in sources if path.name in args.file]
        if {path.name for path in sources} != set(args.file):
            parser.error('One or more requested files are missing')
    if not sources or args.workers < 1 or args.variants_per_sentence < 0:
        parser.error('No data or invalid worker or variant limit')
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for slot, source in enumerate(sources):
        match = re.fullmatch(r'wikicirrus250901_(train|val|test)256(?:_\d+)?\.pkl', source.name)
        if match is None:
            raise ValueError(f'Unexpected source filename: {source}')
        jobs.append((source, args.output, match[1], slot, args.variants_per_sentence))
    totals = {}
    files = []
    with (args.output / 'audit.jsonl').open('x', encoding='utf-8') as audit:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for job, result in zip(jobs, pool.map(process, jobs)):
                partition = job[2]
                totals.setdefault(partition, Counter()).update(result['counts'])
                files.extend(result['files'])
                audit.write(json.dumps(result, ensure_ascii=False) + '\n')
                audit.flush()
                print(result['source'], json.dumps(result['counts']), flush=True)
    manifest = dict(source=str(args.source), source_files=len(jobs), output_files=files,
                    counts=totals, variants_per_sentence=args.variants_per_sentence)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
