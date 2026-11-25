"""Rank likely MeCab reading errors without making any API calls.

Scores are review priorities, not calibrated probabilities. Input is the
original sentence and the MeCab reading; an API answer is never a feature.
The first 100 benchmark sentences are development examples, not a test set.
"""
from argparse import ArgumentParser
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import os
import zlib
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata

from kana2kanji.wiki_readings import Reader, Unreadable, HAN, normalize_reading
from kana2kanji.download_wiki import write_json

from kana2kanji.training_reading_errors import reading_flags

VERSION = 'mecab-risk-v4'
ANNOTATION = re.compile(
    r'(?P<term>[一-龯々]+(?:[ぁ-ゖ]{1,2}[一-龯々]+)*[ぁ-ゖ]{0,2}'
    r'(?:[ 　][一-龯々ぁ-ゖ]+)*)[」』]?[（(]'
    r'(?P<kana>[ぁ-ゖ]+(?:[ ・･　][ぁ-ゖ]+)*)(?=[）)、,])')
ANNOTATION_NOTES = {'など', 'ほか', 'のみ', 'つづく', 'おわり', 'ひみつ', 'なし'}
# Small, explicit language rules. These are diagnostic, not automatic edits.
LEXICAL_READINGS = {
    '誕生日': {'たんじょうび'}, '老若男女': {'ろうにゃくなんにょ'},
    '一本化': {'いっぽんか'}, '一元化': {'いちげんか'},
    '主たる': {'しゅたる'},
}
ACCEPTED_VARIANTS = {'日本', '私', '今日', '明日', '昨日', '一日', '一人', '二人'}
UNVOICE = str.maketrans('がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ',
                       'かきくけこさしすせそたちつてとはひふへほはひふへほ')


def token_rows(nodes, target):
    result, offset = [], 0
    for node in nodes:
        # fugashi's N-best node lists do not retain white_space consistently.
        # Recover positions from the source and reject non-whitespace gaps.
        start = target.find(node.surface, offset)
        if start < 0 or target[offset:start].strip():
            raise ValueError('N-best source token alignment failed')
        offset = start
        end = start + len(node.surface)
        value = node.feature.kana
        if node.feature.pos1 == '助詞' and node.surface in {'は', 'へ', 'を'}:
            value = node.surface
        try:
            reading = normalize_reading(value) if value and value != '*' else None
        except Unreadable:
            reading = None
        result.append(dict(start=offset, end=end, surface=node.surface, reading=reading,
                           pos=node.feature.pos1, pos2=node.feature.pos2,
                           pos3=node.feature.pos3, unknown=node.is_unk))
        offset = end
    if target[offset:].strip():
        raise ValueError('N-best source suffix alignment failed')
    return result


def span_reading(parts, start, end, field='reading'):
    selected = [p for p in parts if p['end'] > start and p['start'] < end]
    if not selected or selected[0]['start'] != start or selected[-1]['end'] != end:
        return None
    if any(p.get(field) is None for p in selected):
        return None
    return ''.join(p[field] for p in selected).replace(' ', '')


class Screener:
    def __init__(self, reader=None, nbest=3):
        self.reader = reader or Reader()
        self.nbest = nbest

    def assess(self, target, candidate=None, expected_reading=None):
        evidence = []

        def add(kind, score, start, end, observed=None, alternatives=None):
            record = dict(kind=kind, score=score, start=start, end=end,
                          surface=target[start:end], observed=observed)
            if alternatives:
                record['alternatives'] = sorted(set(alternatives))
            if record not in evidence:
                evidence.append(record)

        failure = None
        if candidate is None:
            try:
                candidate = self.reader.candidates(target)
            except Unreadable as error:
                failure = str(error)
                add('baseline_generation_failure', 100, 0, len(target), failure)
        parts = []
        if candidate:
            parts = [dict(p, reading=p['options'][0]) for p in candidate['pieces']]
            if expected_reading is not None and candidate['input'] != expected_reading:
                add('baseline_version_mismatch', 100, 0, len(target), expected_reading)

        parses = [token_rows(nodes, target) for nodes in
                  self.reader.tagger.nbestToNodeList(target, self.nbest)]
        first = parses[0] if parses else []
        for i, word in enumerate(first):
            if not HAN.search(word['surface']):
                continue
            start, end = word['start'], word['end']
            observed = span_reading(parts, start, end)
            if word['unknown'] or word['reading'] is None:
                add('unknown_kanji', 95, start, end, observed)
            if word['pos2'] == '固有名詞':
                add('person_name' if word['pos3'] == '人名' else 'proper_name',
                    50 if word['pos3'] == '人名' else 15, start, end, observed)
            # The preprocessing splits at literal numbers/letters. Compare
            # against a full-sentence parse to detect loss of that context.
            corrected = any('correction' in p['rule'] and p['start'] < end and p['end'] > start
                            for p in parts)
            if observed and word['reading'] and observed != word['reading'] and not corrected:
                add('segmentation_context_changes_reading', 80, start, end,
                    observed, [word['reading']])
            variants = {span_reading(parse, start, end) for parse in parses}
            variants.discard(None)
            if len(variants) > 1 and word['surface'] not in ACCEPTED_VARIANTS \
                    and word['pos'] in {'名詞', '接尾辞', '形状詞', '副詞'}:
                add('nbest_noun_reading_disagreement', 50, start, end, observed, variants)
                # A voiced compound form at an independent noun boundary is
                # a stronger signal than mere availability of another reading.
                boundary = i == 0 or first[i-1]['pos'] in {'助詞', '補助記号'}
                if boundary and observed and observed[:1].translate(UNVOICE) != observed[:1]:
                    unvoiced = observed[:1].translate(UNVOICE) + observed[1:]
                    if unvoiced in variants:
                        add('standalone_voiced_noun', 75, start, end, observed, [unvoiced])

        reading = expected_reading if expected_reading is not None else (candidate or {}).get('input')
        if reading:
            for flag in reading_flags(target, reading):
                add('known_reading_mismatch', 90, flag['start'], flag['end'],
                    flag['observed'], flag['alternatives'])

        for match in ANNOTATION.finditer(target):
            supplied = normalize_reading(match['kana']).replace(' ', '').replace('･', '')
            if supplied in ANNOTATION_NOTES or not 2 <= len(supplied) <= 32:
                continue
            start, end = match.span('term')
            observed = span_reading(parts, start, end)
            # Parenthetical kana can also be a gloss; route to review only.
            if observed and observed != supplied:
                add('source_kana_annotation_disagreement', 90, start, end, observed, [supplied])
        for term, accepted in LEXICAL_READINGS.items():
            for match in re.finditer(re.escape(term), target):
                observed = span_reading(parts, *match.span())
                if observed and observed not in accepted:
                    add('lexical_reading_rule', 85, *match.span(), observed, accepted)
        for match in re.finditer(r'主(?=と(?:し|する|した|して))', target):
            observed = span_reading(parts, *match.span())
            if observed and observed != 'しゅ':
                add('main_role_reading_rule', 85, *match.span(), observed, ['しゅ'])

        score = max((e['score'] for e in evidence), default=0)
        priority = 'high' if score >= 75 else 'medium' if score >= 50 else 'low' if score else 'none'
        return dict(version=VERSION, score=score, priority=priority, evidence=evidence,
                    generation_failure=failure,
                    interpretation='Review priority, not probability or a correctness label.')


def open_lines(path, mode):
    return gzip.open(path, mode + 't', encoding='utf-8') if str(path).endswith('.gz') \
        else Path(path).open(mode, encoding='utf-8')


def source_rows(stream, article_source=False):
    if not article_source:
        yield from map(json.loads, stream)
        return
    from kana2kanji.build_wiki_candidates import split_article
    for line in stream:
        article = json.loads(line)
        for paragraph in article['paragraphs']:
            for index, sentence in enumerate(paragraph['sentences']):
                target = sentence['text']
                if not 1 <= len(target) <= 256 or '<extra_id_' in target:
                    continue
                previous = paragraph['sentences'][max(0, index-3):index]
                context = []
                for item in reversed(previous):
                    if sum(map(len, context)) + len(item['text']) > 512:
                        break
                    context.insert(0, item['text'])
                yield dict(id=f"{article['id']}:{paragraph['paragraph']}:{index}",
                           article_id=article['id'], title=article.get('title'),
                           revision_id=article['revision_id'], revision_url=article['revision_url'],
                           target=target, context=context, split=split_article(article['id']),
                           split_audit_required=True)


_worker_screener = None


def _screen_chunk(rows, article_source):
    global _worker_screener
    if _worker_screener is None:
        _worker_screener = Screener()
    screener = _worker_screener
    results = []
    for row in rows:
        reading = row.get('current_reading', row.get('input'))
        candidate = None
        if article_source:
            try:
                candidate = screener.reader.candidates(row['target'])
                reading = candidate['input']
            except Unreadable:
                pass
        risk = screener.assess(row['target'], candidate, expected_reading=reading)
        results.append((row, reading, risk))
    return results


def assessed_rows(rows, article_source, workers):
    # Ordered bounded submission keeps source order and limits IPC memory.
    if workers == 1:
        while chunk := list(islice(rows, 256)):
            yield from _screen_chunk(chunk, article_source)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        while True:
            chunk = list(islice(rows, 256))
            if chunk:
                pending.append(pool.submit(_screen_chunk, chunk, article_source))
            if pending and (not chunk or len(pending) >= workers * 2):
                yield from pending.popleft().result()
            if not chunk and not pending:
                return


def complete_gzip_lines(path, size=None):
    """Read complete JSONL records from a fixed prefix of a growing gzip file."""
    remaining = path.stat().st_size if size is None else size
    decoder = zlib.decompressobj(31)
    pending = b''
    with path.open('rb') as source:
        while remaining:
            block = source.read(min(1024*1024, remaining))
            if not block:
                raise RuntimeError('Source shrank during snapshot')
            remaining -= len(block)
            pending += decoder.decompress(block)
            lines = pending.split(b'\n')
            pending = lines.pop()
            for line in lines:
                if line:
                    yield json.loads(line)
    # Unfinished last record/member is expected for the active screening file.


def resume_rows(rows, old, article_source, workers, minimum_score):
    if old is not None:

        high = complete_gzip_lines(old/'api-candidates.jsonl.gz')
        for decision in complete_gzip_lines(old/'decisions.jsonl.gz'):
            row = next(rows)
            if row['id'] != decision['id']:
                raise ValueError('Resume decision/source ID mismatch')
            risk = decision['screening']
            reading = None
            if risk['score'] >= minimum_score:
                saved = next(high, None)
                if saved is None:
                    # Candidate stream can lag decisions at interruption.
                    yield from _screen_chunk([row], article_source)
                    break
                if saved['id'] != row['id'] or saved['screening'] != risk:
                    raise ValueError('Resume candidate/decision mismatch')
                reading = saved['mecab_reading']
            yield row, reading, risk
    yield from assessed_rows(rows, article_source, workers)


def screen_file(source, output, minimum_score=75, article_source=False, workers=1, old=None):
    """Write priorities and a source-ordered API queue; never submit API jobs."""
    if not 0 <= minimum_score <= 100:
        raise ValueError('Minimum score must be in 0..100')
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    started = time.time()
    ranked = []
    write_json(output / 'status.json', dict(status='running', counts=counts,
               started_unix=started, version=VERSION, minimum_score=minimum_score))
    with open_lines(source, 'r') as incoming, \
            gzip.open(output / 'decisions.jsonl.gz', 'wt', encoding='utf-8', compresslevel=1) as decisions, \
            gzip.open(output / 'api-candidates.jsonl.gz', 'wt', encoding='utf-8', compresslevel=1) as candidates:
        for row, reading, risk in resume_rows(source_rows(incoming, article_source), old,
                                              article_source, workers, minimum_score):
            record = dict(id=row['id'], screening=risk)
            decisions.write(json.dumps(record, ensure_ascii=False) + '\n')
            counts['sentences'] += 1
            counts[risk['priority']] += 1
            if risk['score'] >= minimum_score:
                # Keep full original context, provenance, and the suspected
                # spans. The reader must not receive a replacement guess alone.
                payload = {k: row[k] for k in ('id', 'article_id', 'revision_id',
                           'revision_url', 'title', 'context', 'target', 'split',
                           'split_audit_required') if k in row}
                payload.update(mecab_reading=reading, screening=risk)
                candidates.write(json.dumps(payload, ensure_ascii=False) + '\n')
            # Bounded deterministic control sample outside the review queue.
            if risk['score'] < minimum_score:
                digest = hashlib.sha256(('control\0' + row['id']).encode()).hexdigest()
                if len(ranked) < 100 or digest < ranked[-1][0]:
                    ranked.append((digest, row['id']))
                    ranked.sort()
                    del ranked[100:]
            if counts['sentences'] % 10000 == 0:
                write_json(output / 'status.json', dict(status='running', counts=counts,
                           started_unix=started, updated_unix=time.time(), version=VERSION,
                           minimum_score=minimum_score))
    write_json(output / 'status.json', dict(status='complete', counts=counts,
               started_unix=started, updated_unix=time.time(), version=VERSION,
               api_calls=0, source=str(source), control_sample_ids=[v[1] for v in ranked],
               minimum_score=minimum_score, article_source=article_source,
               split_audit_required=article_source,
               queue_order='Source order; filter/sort by screening.score before API submission.'))


def screen_rebuild_sources(root, output, workers=1, resume=False):
    """Consume complete source shards, including sentences MeCab cannot read.

    These queues precede the corpus-wide split/deduplication audit. Apply that
    audit before selecting API jobs or joining results back into training data.
    """
    output.mkdir(parents=True, exist_ok=resume)
    manifest = json.loads((root / 'download-manifest.json').read_text(encoding='utf-8'))
    state = dict(status='waiting_for_source', completed_parts=[], started_unix=time.time(),
                 version=VERSION, minimum_score=75, api_calls=0, split_audit_required=True, workers=workers)

    def report():
        state['updated_unix'] = time.time()
        write_json(output / 'status.json', state)

    report()
    try:
        for filename in manifest['files']:
            source = root / 'parts' / filename.removesuffix('.xml.bz2') / 'source'
            destination = output / filename
            prior = destination / 'status.json'
            old = None
            if resume and prior.exists():
                saved = json.loads(prior.read_text(encoding='utf-8'))
                if saved['version'] != VERSION or saved['minimum_score'] != 75:
                    raise ValueError('Incompatible screening results')
                if saved['status'] == 'complete':
                    state['completed_parts'].append(filename)
                    continue
                old = destination
            state.update(status='waiting_for_source', current_part=filename)
            report()
            deadline = time.monotonic() + 24 * 3600
            while True:
                path = source / 'status.json'
                current = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
                if current.get('status') == 'complete':
                    break
                rebuild = json.loads((root / 'rebuild-status.json').read_text(encoding='utf-8'))
                if current.get('status') == 'failed' or rebuild['status'] == 'failed':
                    raise RuntimeError('Source rebuild failed; screening stopped')
                if time.monotonic() > deadline:
                    raise RuntimeError('Timed out waiting for complete source')
                time.sleep(20)
            state['status'] = 'screening'
            report()
            target = destination if old is None else output.parent / ('resume-' + filename + '-' + str(time.time_ns()))
            state['active_output'] = str(target)
            report()
            screen_file(source / 'articles.jsonl.gz', target, minimum_score=75,
                        article_source=True, workers=workers, old=old)
            if old is not None:
                for name in ('decisions.jsonl.gz', 'api-candidates.jsonl.gz', 'status.json'):
                    for attempt in range(300):
                        try:
                            os.replace(target / name, destination / name)
                            break
                        except PermissionError:
                            if attempt == 299:
                                raise
                            time.sleep(1)
                target.rmdir()
            state['completed_parts'].append(filename)
            report()
        state['status'] = 'complete_pending_split_audit_and_review'
        report()
    except Exception as error:
        state.update(status='failed', error=repr(error))
        report()
        raise


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--minimum-score', type=int, default=75)
    parser.add_argument('--article-source', action='store_true')
    parser.add_argument('--rebuild-sources', action='store_true')
    parser.add_argument('--workers', type=int, choices=range(1, 17), default=16)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.rebuild_sources:
        screen_rebuild_sources(args.source, args.output, args.workers, args.resume)
    else:
        screen_file(args.source, args.output, args.minimum_score, args.article_source, args.workers)
