"""Build article-disjoint kana-kanji data from ordered JSONL articles."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from fugashi import Tagger
from jaconv import kata2hira
import pandas as pd

from kana2kanji.audit_wiki_readings import fix_pair


START, END = '<extra_id_0>', '<extra_id_1>'
HAN = re.compile(r'[々〆\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]')
BRACKETS = {'「': '」', '『': '』', '（': '）', '(': ')', '【': '】'}
TERMINATORS = frozenset('。！？!?')
PRONOUN_READINGS = ('わたし', 'わたくし')
SPELLINGS = {
    ('わたし', '代名詞'): ('私', 'わたし'),
    ('わたくし', '代名詞'): ('私', 'わたくし'),
    ('こと', '名詞'): ('事', 'こと'),
    ('できる', '動詞'): ('出来る', 'できる'),
}


@dataclass(frozen=True)
class Unit:
    surface: str
    reading: str
    space: str
    pos: str
    subpos: str


def sentences(paragraph):
    start = 0
    closing = []
    for index, char in enumerate(paragraph):
        if char in BRACKETS:
            closing.append(BRACKETS[char])
        elif closing and char == closing[-1]:
            closing.pop()
        if (char in TERMINATORS and not closing
                and paragraph[index + 1:index + 2] not in TERMINATORS):
            yield paragraph[start:index + 1].strip()
            start = index + 1
    if tail := paragraph[start:].strip():
        yield tail


def read_units(sentence, tagger):
    units = []
    for word in tagger(sentence):
        feature = word.feature
        surface = word.surface
        # Use the spelling of particles (は・へ・を), rather than their pronunciation.
        if not word.is_unk and feature.pos1 == '助詞' and surface in {'は', 'へ', 'を'}:
            reading = surface
        else:
            kana = feature.kana if not word.is_unk else None
            reading = kata2hira(kana if kana and kana != '*' else surface)
        units.append(Unit(surface, reading, word.white_space, feature.pos1, feature.pos2))
    readings, fixes = fix_pair([unit.reading for unit in units], [unit.surface for unit in units])
    if fixes:
        units = [replace(unit, reading=reading) for unit, reading in zip(units, readings)]
    return units


def spelling_alternatives(units):
    """Change one aligned token at a time, keeping its meaning and reading."""
    spelling_variants = set()
    surfaces = [unit.space + unit.surface for unit in units]
    for index, unit in enumerate(units):
        if unit.reading == 'こと' and unit.subpos != '普通名詞':
            continue
        forms = SPELLINGS.get((unit.reading, unit.pos), ())
        if unit.surface in forms:
            for form in forms:
                if form != unit.surface:
                    spelling_variants.add(''.join(
                        surfaces[:index] + [unit.space + form] + surfaces[index + 1:]
                    ))
    return sorted(spelling_variants)


def alternative_readings(units, sentence, max_input):
    for index, unit in enumerate(units):
        if unit.surface != '私' or unit.pos != '代名詞' or unit.reading not in PRONOUN_READINGS:
            continue
        reading = next(variant for variant in PRONOUN_READINGS if variant != unit.reading)
        changed = units[:index] + [replace(unit, reading=reading)] + units[index + 1:]
        source = ''.join(item.space + item.reading for item in changed)
        if len(source) <= max_input:
            yield dict(input=source, acceptable=[sentence, *spelling_alternatives(changed)])


def contextual_input(previous, reading, max_input, max_context):
    available = min(max_context, max_input - len(reading) - len(START) - len(END))
    if previous and available > 0:
        return previous[-available:] + START + reading + END
    return None


def article_split(article_id, seed):
    key = f'{seed}\0{article_id}'.encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % 100
    return 'train' if bucket < 80 else 'val' if bucket < 90 else 'test'


class Shards:
    def __init__(self, destination, size):
        self.destination = destination
        self.size = size
        self.buffers = defaultdict(list)
        self.shards = Counter()
        self.rows = Counter()

    def add(self, prefix, source, target):
        self.rows[prefix] += 1
        self.buffers[prefix].append((source, target))
        if len(self.buffers[prefix]) >= self.size:
            self.flush(prefix)

    def flush(self, prefix):
        buffer = self.buffers[prefix]
        if buffer:
            self.shards[prefix] += 1
            path = self.destination / f'{prefix}_{self.shards[prefix]}.pkl'
            pd.DataFrame(buffer, columns=['input', 'target']).to_pickle(path)
            buffer.clear()


def load_corrections(path):
    corrections = {}
    if path is None:
        return corrections
    with path.open(encoding='utf-8') as lines:
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row['article_id'], row['paragraph'], row['sentence'])
            target, reading = row['target'], row['reading']
            if (key in corrections or not target or not reading or reading != reading.strip()
                    or HAN.search(reading) or START in reading or END in reading):
                raise ValueError(f'Invalid or duplicate correction on line {line_number}')
            corrections[key] = (target, reading)
    return corrections


def build_articles(source, output, seed=70, max_input=256, max_context=96, shard_size=50_000,
                   corrections_path=None):
    tagger = Tagger()
    outputs = Shards(output, shard_size)
    articles, skipped = Counter(), Counter()
    corrections = load_corrections(corrections_path)
    corrected_count = len(corrections)
    seen = set()
    with source.open(encoding='utf-8') as lines, (output / 'references.jsonl').open('w', encoding='utf-8') as refs:
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            article = json.loads(line)
            article_id, paragraphs = article['id'], article['paragraphs']
            if (not isinstance(article_id, str) or not article_id or article_id in seen
                    or not isinstance(paragraphs, list)
                    or not all(isinstance(item, str) for item in paragraphs)):
                raise ValueError(f'Invalid or duplicate article on line {line_number}')
            seen.add(article_id)
            split = article.get('split', article_split(article_id, seed))
            if split not in ('train', 'val', 'test'):
                raise ValueError(f'Invalid split for {article_id}: {split}')
            articles[split] += 1
            for paragraph_index, paragraph in enumerate(paragraphs):
                previous = None
                for sentence_index, sentence in enumerate(sentences(paragraph)):
                    context, previous = previous, sentence
                    if (len(sentence) > max_input or START in sentence or END in sentence
                            or not HAN.search(sentence)):
                        skipped['target'] += 1
                        continue
                    units = read_units(sentence, tagger)
                    reading = ''.join(unit.space + unit.reading for unit in units)
                    recovered = ''.join(unit.space + unit.surface for unit in units)
                    correction = corrections.pop((article_id, paragraph_index, sentence_index), None)
                    if correction is not None:
                        target, corrected_reading = correction
                        if sentence != target or len(corrected_reading) > max_input:
                            raise ValueError(f'Correction does not match {article_id}: {target}')
                    else:
                        corrected_reading = reading
                    if (not corrected_reading or HAN.search(corrected_reading)
                            or len(corrected_reading) > max_input or recovered != sentence):
                        skipped['reading'] += 1
                        continue
                    if corrected_reading == reading:
                        reading_variants = list(alternative_readings(units, sentence, max_input))
                        spelling_variants = spelling_alternatives(units)
                    else:
                        reading_variants, spelling_variants = [], []
                    reading = corrected_reading
                    if context and (START in context or END in context):
                        context = None
                    with_context = contextual_input(context, reading, max_input, max_context)
                    outputs.add(f'{split}_original', reading, sentence)
                    if with_context:
                        outputs.add(f'{split}_context', with_context, sentence)
                    if split == 'train':
                        for variant in reading_variants:
                            outputs.add('train_reading', variant['input'], sentence)
                        for variant in spelling_variants:
                            outputs.add('train_spelling', reading, variant)
                    else:
                        group = dict(
                            split=split, article_id=article_id, paragraph=paragraph_index,
                            sentence=sentence_index, input=reading, context_input=with_context,
                            preferred=sentence, acceptable=[sentence, *spelling_variants],
                            reading_variants=reading_variants,
                        )
                        refs.write(json.dumps(group, ensure_ascii=False) + '\n')
    for prefix in outputs.buffers:
        outputs.flush(prefix)
    if not outputs.rows['train_original']:
        raise ValueError('No training examples generated')
    if corrections:
        raise ValueError(f'Unmatched reading correction: {next(iter(corrections))}')
    return dict(articles=articles, rows=outputs.rows, shards=outputs.shards, skipped=skipped,
                seed=seed, max_input_chars=max_input, max_context_chars=max_context,
                reading_corrections=corrected_count)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('articles', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=70)
    parser.add_argument('--max-input-chars', type=int, default=256)
    parser.add_argument('--max-context-chars', type=int, default=96)
    parser.add_argument('--shard-size', type=int, default=50_000)
    parser.add_argument('--reading-corrections', type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f'Output already exists: {args.output}')
    if min(args.max_input_chars, args.max_context_chars, args.shard_size) <= 0:
        parser.error('Limits and shard size must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.context-data-', dir=args.output.parent) as temp:
        staged = Path(temp) / 'data'
        staged.mkdir()
        manifest = build_articles(args.articles, staged, args.seed, args.max_input_chars,
                                  args.max_context_chars, args.shard_size, args.reading_corrections)
        (staged / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        staged.rename(args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
