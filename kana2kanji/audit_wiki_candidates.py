"""Validate reading forms and publish grouped data without split overlap."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import unicodedata

from kana2kanji.download_wiki import write_json
from kana2kanji.wiki_readings import INPUT_CHARACTERS


BITS = dict(train=1, val=2, test=4)


def text_hash(text):
    normalized = ' '.join(unicodedata.normalize('NFKC', text).split())
    return hashlib.sha256(normalized.encode()).digest()


def groups(paths):
    for path in paths:
        with gzip.open(path, 'rt', encoding='utf-8') as source:
            for line in source:
                yield json.loads(line)


def finish_manifest(output, counts, started):
    write_json(output / 'manifest.json', dict(
        schema='blindx-wiki-groups-v1', counts=counts,
        reading_quality='automatic_unreviewed',
        input_contract='hiragana + ASCII + halfwidth Japanese punctuation and prolonged sound mark',
        target_contract='original extracted spelling',
        split='page ID hash, seed 70, 90/5/5; cross-split target/context text excluded',
        sampling='sample groups uniformly, then select an input variant; do not flatten all variants with equal row weight',
        context='at most 3 complete preceding sentences in the same paragraph; 128 context characters; 256 total input characters',
        limitations=['Morphological readings are automatic and require quality review.',
                     'Exact normalized overlap checked; near duplicates are not detected.',
                     'Not yet exported to the legacy pickle training loader; no training launched.'],
        started_unix=started, completed_unix=time.time()))


def audit(paths, output, workers=1):
    if workers > 1:
        from kana2kanji.parallel_wiki_audit import audit_parallel
        return audit_parallel(paths, output, workers)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    started = time.time()
    database = sqlite3.connect(output / 'overlap.sqlite3')
    database.execute('PRAGMA journal_mode=WAL')
    database.execute('CREATE TABLE texts (hash BLOB PRIMARY KEY, mask INTEGER NOT NULL) WITHOUT ROWID')
    database.execute('CREATE TABLE emitted (hash BLOB PRIMARY KEY) WITHOUT ROWID')
    def progress(phase):
        write_json(output / 'status.json', dict(status=phase, counts=counts,
                    started_unix=started, updated_unix=time.time()))
    progress('indexing_overlap')
    try:
        batch = []
        for group in groups(paths):
            bit = BITS[group['split']]
            for value in [group['input'], *[alt['input'] for alt in group['alternatives']]]:
                if not value or not INPUT_CHARACTERS.fullmatch(value):
                    raise ValueError(f"Invalid input characters in {group['id']}")
            if any(item['sentence'] >= group['sentence'] for item in group['context']):
                raise ValueError(f"Future context in {group['id']}")
            batch.extend((text_hash(text), bit) for text in
                         [group['target'], *[item['text'] for item in group['context']]])
            counts['examined_groups'] += 1
            if len(batch) >= 10000:
                database.executemany('INSERT INTO texts VALUES (?,?) ON CONFLICT(hash) DO UPDATE SET mask=mask|excluded.mask', batch)
                database.commit()
                batch.clear()
                progress('indexing_overlap')
        database.executemany('INSERT INTO texts VALUES (?,?) ON CONFLICT(hash) DO UPDATE SET mask=mask|excluded.mask', batch)
        database.commit()
        counts['texts_occurring_across_splits'] = database.execute('SELECT COUNT(*) FROM texts WHERE mask NOT IN (1,2,4)').fetchone()[0]
        outputs = {split: gzip.open(output / f'{split}.groups.jsonl.gz', 'wt', encoding='utf-8', compresslevel=1) for split in BITS}
        try:
            for group in groups(paths):
                bit = BITS[group['split']]
                values = [group['target'], *[item['text'] for item in group['context']]]
                hashes = [text_hash(value) for value in values]
                if any(database.execute('SELECT mask FROM texts WHERE hash=?', (key,)).fetchone()[0] != bit for key in hashes):
                    counts['excluded_cross_split_target_or_context'] += 1
                    continue
                # Distinct contexts remain distinct examples; identical targets
                # with identical context are emitted once across the corpus.
                key = hashlib.sha256(b''.join(hashes)).digest()
                if not database.execute('INSERT OR IGNORE INTO emitted VALUES (?)', (key,)).rowcount:
                    counts['excluded_duplicate_group'] += 1
                    continue
                outputs[group['split']].write(json.dumps(group, ensure_ascii=False) + '\n')
                counts['published_groups'] += 1
                counts['published_' + group['split']] += 1
                counts['published_alternatives'] += len(group['alternatives'])
                counts['published_with_context'] += bool(group['context'])
                counts['published_with_multiple_context_sentences'] += len(group['context']) > 1
                if counts['published_groups'] % 10000 == 0:
                    database.commit()
                    progress('filtering_overlap')
        finally:
            for stream in outputs.values():
                stream.close()
        database.commit()
        finish_manifest(output, counts, started)
        progress('complete_pending_reading_review')
    except Exception as error:
        write_json(output / 'failure.json', dict(error=repr(error)))
        progress('failed')
        raise
    finally:
        database.close()
