"""Stream grouped reading candidates with multiple preceding sentences.

These are reviewable data, not a declaration that dictionary readings are
correct. All variants stay attached to their article and target sentence.
"""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
import gzip
import hashlib
import os
import json
from pathlib import Path
import time

from kana2kanji.download_wiki import write_json
from kana2kanji.wiki_readings import Reader, Unreadable, RULE_VERSION


START, END = '<extra_id_0>', '<extra_id_1>'


def split_article(identifier, seed=70):
    bucket = int.from_bytes(hashlib.sha256(f'{seed}\0{identifier}'.encode()).digest()[:8], 'big') % 100
    return 'train' if bucket < 90 else 'val' if bucket < 95 else 'test'


def select_context(previous, longest_reading, max_input=256, max_context=128, max_sentences=3):
    remaining = min(max_context, max_input - longest_reading - len(START) - len(END))
    selected = []
    for item in reversed(previous[-max_sentences:]):
        if len(item['text']) > remaining:
            break
        selected.insert(0, item)
        remaining -= len(item['text'])
    return selected


def make_group(article, paragraph, index, reader, max_input=256):
    sentence = paragraph['sentences'][index]
    target = sentence['text']
    if len(target) > max_input or '<extra_id_' in target:
        raise Unreadable('target_length_or_marker')
    reading = reader.candidates(target)
    if not reading['input'] or len(reading['input']) > max_input:
        raise Unreadable('reading_length')
    reading['alternatives'] = [item for item in reading['alternatives'] if len(item['input']) <= max_input]
    longest = max([len(reading['input']), *[len(item['input']) for item in reading['alternatives']]])
    previous = [dict(sentence=i, text=item['text']) for i, item in enumerate(paragraph['sentences'][:index])]
    context = select_context(previous, longest, max_input=max_input)
    joined_context = ''.join(item['text'] for item in context)
    # No later sentence or sentence from another paragraph is ever included.
    group = dict(
        id=f"{article['id']}:{paragraph['paragraph']}:{index}", article_id=article['id'],
        revision_id=article['revision_id'], revision_url=article['revision_url'],
        source_dump=article.get('source_dump'), split=split_article(article['id']),
        paragraph=paragraph['paragraph'], section_path=paragraph['section_path'],
        sentence=index, start=sentence['start'], end=sentence['end'], target=target,
        input=reading['input'], alternatives=reading['alternatives'], context=context,
        context_input=joined_context + START + reading['input'] + END if context else None,
        quality=reading['quality'], review_flags=reading['review_flags'], rules=RULE_VERSION,
        reading_spans=[piece for piece in reading['pieces'] if len(piece['options']) > 1
                       or 'correction' in piece['rule']],
    )
    return group


_worker_reader = None


def _article_batch(articles):
    global _worker_reader
    if _worker_reader is None:
        _worker_reader = Reader()
    reader = _worker_reader
    counts, skipped = Counter(), Counter()
    records, excluded = [], []
    for line in articles:
        article = json.loads(line)
        counts['articles'] += 1
        for paragraph in article['paragraphs']:
            for index, sentence in enumerate(paragraph['sentences']):
                counts['source_sentences'] += 1
                try:
                    group = make_group(article, paragraph, index, reader)
                except Unreadable as error:
                    reason = str(error)
                    skipped[reason.partition(':')[0]] += 1
                    excluded.append(json.dumps(dict(article_id=article['id'], paragraph=paragraph['paragraph'],
                                sentence=index, target=sentence['text'], reason=reason), ensure_ascii=False) + '\n')
                    continue
                records.append(json.dumps(group, ensure_ascii=False) + '\n')
                counts['groups'] += 1
                counts[group['split']] += 1
                counts['alternatives'] += len(group['alternatives'])
                counts['with_context'] += bool(group['context'])
                counts['with_multiple_context_sentences'] += len(group['context']) > 1
                counts['proper_noun_review'] += bool(group['review_flags'])
    def compress(lines):
        return gzip.compress(''.join(lines).replace('\n', os.linesep).encode('utf-8'), compresslevel=1, mtime=0)
    return compress(records), compress(excluded), counts, skipped


def _ordered_batches(articles, workers):
    blocks = batched(articles, 16)
    if workers == 1:
        yield from map(_article_batch, blocks)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for block in blocks:
            pending.append(pool.submit(_article_batch, block))
            if len(pending) >= workers * 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def build(source, output, workers=1):
    output.mkdir(parents=True, exist_ok=False)
    counts, skipped = Counter(), Counter()
    started = time.time()
    def progress(status):
        write_json(output / 'status.json', dict(status=status, counts=counts, skipped=skipped,
                    workers=workers, rules=RULE_VERSION, started_unix=started, updated_unix=time.time()))
    progress('building')
    try:
        with (gzip.open(source, 'rt', encoding='utf-8') as articles,
              (output / 'groups.jsonl.gz').open('wb') as records,
              (output / 'excluded.jsonl.gz').open('wb') as audit):
            last_report = started
            for kept, rejected, delta, reasons in _ordered_batches(articles, workers):
                records.write(kept)
                audit.write(rejected)
                counts.update(delta)
                skipped.update(reasons)
                if time.time() - last_report >= 5:
                    progress('building')
                    last_report = time.time()
        progress('complete_pending_audit')
    except Exception as error:
        write_json(output / 'failure.json', dict(error=repr(error)))
        progress('failed')
        raise
