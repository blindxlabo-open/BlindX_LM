"""Budgeted Sol Batch annotation of locally screened Wikipedia candidates.

No results are applied to training data automatically. The global split audit
must still be joined before adoption. A durable submission intent prevents
blindly repeating an ambiguous paid POST after a network failure.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
import urllib.error
import urllib.request
import uuid
import zlib

from kana2kanji.benchmark_api_readings import api_key, request_body, validate_result
from kana2kanji.download_wiki import write_json
from kana2kanji.audit_wiki_candidates import text_hash
from kana2kanji.wiki_readings import normalize_reading, Unreadable
from kana2kanji.reading_output_review import review_result, BATCH_INSTRUCTIONS, VERSION as REVIEW_VERSION

MODEL = 'gpt-6.2-sol'
# Published short-context Batch prices per million tokens, checked 2026-11-23.
INPUT_RATE, CACHED_RATE, OUTPUT_RATE = 1.0, 0.05, 5.0
TERMINAL = {'completed', 'failed', 'expired', 'cancelled'}


def request_reservation(body):
    # Text-only requests: reserve one token per serialized UTF-8 byte plus
    # ample framing allowance, and the full output cap (including reasoning).
    # This is deliberately far above measured input/output usage.
    input_bound = len(json.dumps(body, ensure_ascii=False).encode('utf-8')) + 8192
    return dict(input_token_bound=input_bound,
                max_output_tokens=body['max_output_tokens'],
                reserved_usd=(input_bound*INPUT_RATE + body['max_output_tokens']*OUTPUT_RATE)/1e6)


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


def connect(root):
    db = sqlite3.connect(root/'queue.sqlite3')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS queue (id TEXT PRIMARY KEY, digest TEXT UNIQUE, score INTEGER, tie TEXT, row TEXT, wave INTEGER)')
    db.execute('CREATE TABLE IF NOT EXISTS excluded (id TEXT PRIMARY KEY)')
    db.execute('CREATE INDEX IF NOT EXISTS queue_priority ON queue(wave,score DESC,tie)')
    return db


def ingest(root, config, db):
    paths = sorted(Path(config['screening_root']).glob('*/api-candidates.jsonl.gz'))
    snapshots, counts = [], Counter()
    for path in paths:
        size = path.stat().st_size
        snapshots.append(dict(path=str(path), bytes=size, mtime_ns=path.stat().st_mtime_ns))
        for row in complete_gzip_lines(path, size):
            counts['seen'] += 1
            if row.get('split') != 'train':
                counts['excluded_non_train'] += 1
                continue
            if row['screening']['score'] < 75:
                continue
            if db.execute('SELECT 1 FROM excluded WHERE id=?', (row['id'],)).fetchone():
                counts['excluded_previous_benchmark'] += 1
                continue
            contexts = [c['text'] if isinstance(c, dict) else c for c in row.get('context', [])]
            row['context'] = contexts
            row['title'] = row.get('title') or ''
            digest = hashlib.sha256(b''.join(text_hash(t) for t in [row['target'], *contexts])).hexdigest()
            tie = hashlib.sha256(('batch-70\0'+row['id']).encode()).hexdigest()
            changed = db.execute('INSERT OR IGNORE INTO queue VALUES (?,?,?,?,?,NULL)',
                (row['id'], digest, row['screening']['score'], tie, json.dumps(row, ensure_ascii=False))).rowcount
            counts['inserted'] += changed
        db.commit()
    write_json(root/'source-snapshot.json', dict(files=snapshots, counts=counts, updated_unix=time.time(),
               global_split_audit='pending; train-ID partition only, exact target/context group deduplication within queue'))


def select_rows(db, limit, pilot=False):
    if pilot:
        source = []
        scores = [r[0] for r in db.execute('SELECT DISTINCT score FROM queue WHERE wave IS NULL')]
        for score in scores:
            source.extend(db.execute('SELECT row FROM queue WHERE wave IS NULL AND score=? ORDER BY tie LIMIT ?',
                                     (score,limit)).fetchall())
    else:
        source = db.execute('SELECT row FROM queue WHERE wave IS NULL ORDER BY score DESC,tie LIMIT ?',
                            (max(limit*5, 20000),))
    buckets = defaultdict(deque)
    for (value,) in source:
        row = json.loads(value)
        buckets[row['screening']['score']].append(row)
    selected, article_counts = [], Counter()
    # Pilot covers available priority levels; production takes highest first.
    while buckets and len(selected) < limit:
        for score in sorted(list(buckets), reverse=True):
            take = 1 if pilot else limit
            for _ in range(take):
                if not buckets.get(score) or len(selected) >= limit:
                    break
                row = buckets[score].popleft()
                if article_counts[row['article_id']] >= 8:
                    continue
                selected.append(row)
                article_counts[row['article_id']] += 1
            if not buckets[score]:
                del buckets[score]
    return selected


def prepare_wave(root, config, ledger, db):
    available = config['budget_usd'] - ledger['accounted_cost_usd']
    pilot = not ledger['waves']
    review_pilot = config.get('review_pilot_wave') == len(ledger['waves'])
    measured = config.get('sizing') == 'measured_final_wave' and not (pilot or review_pilot)
    limit = 1000 if pilot or review_pilot else 24000
    if measured:
        recent = [w for w in ledger['waves'] if w.get('structural_gate_passed') and w.get('accounted_cost_usd', 0) > 0][-3:]
        unit_cost = sum(w['accounted_cost_usd'] for w in recent) / sum(w['sentences'] for w in recent)
        limit = min(48000, max(1, int(available / unit_cost)))
    rows = select_rows(db, limit, pilot)
    requests, mapping, reservation = [], [], 0.0
    wave_id = len(ledger['waves'])
    for offset in range(0, len(rows), 8):
        subset = rows[offset:offset+8]
        body = request_body(subset, MODEL)
        body['instructions'] += BATCH_INSTRUCTIONS
        bound = request_reservation(body)
        if not measured and reservation + bound['reserved_usd'] > available:
            break
        custom_id = f"w{wave_id:04d}-r{len(requests):05d}"
        requests.append(dict(custom_id=custom_id, method='POST', url='/v1/responses', body=body))
        mapping.append(dict(custom_id=custom_id, rows=subset, **bound))
        reservation += bound['reserved_usd']
    if not requests:
        return None
    directory = root/'waves'/f'{wave_id:04d}'
    directory.mkdir(parents=True, exist_ok=False)
    for name, values in [('input.jsonl', requests), ('mapping.jsonl', mapping)]:
        with (directory/name).open('w', encoding='utf-8', newline='\n') as stream:
            for value in values:
                stream.write(json.dumps(value, ensure_ascii=False)+'\n')
    wave = dict(number=wave_id, status='prepared', sentences=sum(len(r['rows']) for r in mapping),
                requests=len(requests), reserved_usd=reservation,
                input_sha256=hashlib.sha256((directory/'input.jsonl').read_bytes()).hexdigest(),
                estimated_usd_from_previous_benchmark=sum(len(r['rows']) for r in mapping)*1.867776/2000)
    if measured:
        wave['estimated_usd_at_submission'] = wave['sentences'] * unit_cost
        wave['last_planned_wave'] = available - wave['estimated_usd_at_submission'] < 0.07
    else:
        assert ledger['accounted_cost_usd'] + reservation <= config['budget_usd'] + 1e-9
    ledger['waves'].append(wave)
    write_json(root/'ledger.json', ledger)
    db.executemany('UPDATE queue SET wave=? WHERE id=?',
                   [(wave_id, row['id']) for group in mapping for row in group['rows']])
    db.commit()
    return wave


def api(method, path, payload=None, data=None, content_type=None):
    headers = {'Authorization': 'Bearer '+api_key()}
    if payload is not None:
        data = json.dumps(payload).encode()
        content_type = 'application/json'
    if content_type:
        headers['Content-Type'] = content_type
    request = urllib.request.Request('https://api.openai.com/v1'+path,
                                     data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            body = response.read()
            return body if path.endswith('/content') else json.loads(body)
    except urllib.error.HTTPError as error:
        try:
            detail = json.loads(error.read()).get('error', {})
        except (ValueError, AttributeError):
            detail = {}
        # Do not print HTTP request headers, credentials, or arbitrary bodies.
        raise RuntimeError(f"API {method} {path}: HTTP {error.code}; code={detail.get('code')}; type={detail.get('type')}") from None


def submit(root, config, ledger, wave):
    directory = root/'waves'/f"{wave['number']:04d}"
    if wave['status'] == 'submission_intent' and not wave.get('batch_id'):
        raise RuntimeError('Ambiguous batch submission preserved; reconcile before any retry')
    if not wave.get('input_file_id'):
        boundary = 'blindx-'+uuid.uuid4().hex
        data = (f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="blindx-input.jsonl"\r\nContent-Type: application/jsonl\r\n\r\n').encode()
        data += (directory/'input.jsonl').read_bytes() + f'\r\n--{boundary}--\r\n'.encode()
        uploaded = api('POST', '/files', data=data, content_type='multipart/form-data; boundary='+boundary)
        wave['input_file_id'] = uploaded['id']
        write_json(root/'ledger.json', ledger)
    wave['status'] = 'submission_intent'
    write_json(root/'ledger.json', ledger)
    result = api('POST', '/batches', payload=dict(input_file_id=wave['input_file_id'],
        endpoint='/v1/responses', completion_window='24h',
        metadata=dict(blindx_run=config['run_id'], wave=str(wave['number']),
                      source_sha256=wave['input_sha256'])))
    wave.update(batch_id=result['id'], status=result['status'], submitted_unix=time.time())
    write_json(directory/'batch.json', result)
    write_json(root/'ledger.json', ledger)


def collect(root, ledger, wave, remote):
    directory = root/'waves'/f"{wave['number']:04d}"
    mapping = {r['custom_id']: r for r in map(json.loads,(directory/'mapping.jsonl').read_text(encoding='utf-8').splitlines())}
    outputs, errors = [], []
    for key, name, target in [('output_file_id','output.jsonl',outputs), ('error_file_id','errors.jsonl',errors)]:
        if remote.get(key):
            path = directory/name
            if not path.exists():
                data = api('GET', '/files/'+remote[key]+'/content')
                temporary = path.with_suffix('.part')
                temporary.write_bytes(data)
                temporary.replace(path)
            target.extend(map(json.loads, path.read_text(encoding='utf-8').splitlines()))
    counts, seen, cost, records = Counter(), set(), 0.0, []
    for output in [*outputs, *errors]:
        custom_id = output['custom_id']
        if custom_id not in mapping or custom_id in seen:
            raise ValueError('Unknown or duplicate Batch custom_id; results preserved')
        seen.add(custom_id)
        expected = mapping[custom_id]
        response = (output.get('response') or {}).get('body') or {}
        usage = response.get('usage')
        if usage:
            incoming, outgoing = usage['input_tokens'], usage['output_tokens']
            cached = usage.get('input_tokens_details',{}).get('cached_tokens',0)
            cost += ((incoming-cached)*INPUT_RATE+cached*CACHED_RATE+outgoing*OUTPUT_RATE)/1e6
            if incoming > expected['input_token_bound'] or outgoing > expected['max_output_tokens']:
                raise ValueError('Token reservation bound exceeded; halt spending')
        elif response:
            cost += expected['reserved_usd']
            counts['usage_unknown_requests'] += 1
        if output.get('error') or (output.get('response') or {}).get('status_code') != 200:
            counts['failed_requests'] += 1
            continue
        try:
            results = validate_result(response, expected['rows'])
        except (ValueError, KeyError, TypeError) as error:
            counts['invalid_response_requests'] += 1
            records.append(dict(custom_id=custom_id, validation_error=str(error)))
            continue
        originals = {r['id']: r for r in expected['rows']}
        for result in results:
            counts['returned_sentences'] += 1
            checked = review_result(originals[result['id']]['target'], result)
            counts['normalization_failed'] += checked['normalized_primary'] is None
            counts['uncertain'] += result['uncertain']
            flags = checked['literal_flags']
            counts['literal_review_flags'] += bool(flags)
            counts['punctuation_changed'] += 'punctuation_changed' in checked['issues']
            counts['quarantined'] += checked['disposition'] == 'quarantined'
            counts['rejected_alternatives'] += len(checked['rejected_alternatives'])
            records.append(dict(id=result['id'], api=result, review_flags=flags,
                                review=checked,
                                annotation=None if checked['disposition'] == 'quarantined' else dict(
                                    input=checked['normalized_primary'],
                                    alternatives=checked['normalized_alternatives']),
                                split_audit_required=True, adoption_status=(
                                    'quarantined' if checked['disposition'] == 'quarantined'
                                    else 'pending_content_and_split_review')))
    missing = set(mapping)-seen
    for custom_id in missing:
        # Retain the full reservation for any result whose usage is unavailable.
        cost += mapping[custom_id]['reserved_usd']
    counts['missing_requests'] = len(missing)
    with (directory/'validated.jsonl').open('w',encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    total = max(1, counts['returned_sentences'])
    passed = (remote['status']=='completed' and not counts['missing_requests']
              and not counts['usage_unknown_requests']
              and (counts['failed_requests']+counts['invalid_response_requests']) <= len(mapping)*0.01
              and counts['normalization_failed'] <= total*0.05
              and counts['literal_review_flags'] <= total*0.05
              and counts['punctuation_changed'] <= total*0.05)
    for name, quarantine in [('quarantined.jsonl', True), ('candidate_annotations.jsonl', False)]:
        with (directory/name).open('w', encoding='utf-8') as stream:
            for record in records:
                held = record.get('review', {}).get('disposition', 'quarantined') == 'quarantined'
                if held == quarantine:
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    review = dict(version=REVIEW_VERSION, counts=counts, accounted_cost_usd=cost, structural_gate_passed=passed,
                  interpretation='Automatic gates do not establish reading correctness. No training adoption.')
    write_json(directory/'review.json', review)
    wave.update(status='collected', remote_status=remote['status'], accounted_cost_usd=cost,
                structural_gate_passed=passed, counts=counts)
    ledger['accounted_cost_usd'] = sum(w.get('accounted_cost_usd',0) for w in ledger['waves'])
    write_json(root/'ledger.json', ledger)
    return passed


def run(root):
    config = json.loads((root/'run-config.json').read_text(encoding='utf-8'))
    lock = root/'worker.lock'
    descriptor = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode()); os.close(descriptor)
    db = connect(root)
    ledger_path = root/'ledger.json'
    ledger = json.loads(ledger_path.read_text(encoding='utf-8')) if ledger_path.exists() else dict(waves=[],accounted_cost_usd=0.0)
    state = dict(status='starting', started_unix=time.time(), budget_usd=config['budget_usd'])

    def report():
        state.update(updated_unix=time.time(), accounted_cost_usd=ledger['accounted_cost_usd'],
                     submitted_sentences=sum(w['sentences'] for w in ledger['waves'] if w.get('batch_id')),
                     waves=len(ledger['waves']))
        write_json(root/'status.json',state)
        print(json.dumps(state),flush=True)

    try:
        previous = Path(config['previous_benchmark'])/'sample.jsonl'
        db.executemany('INSERT OR IGNORE INTO excluded VALUES (?)',
                      [(json.loads(line)['id'],) for line in previous.read_text(encoding='utf-8').splitlines()])
        db.commit()
        while True:
            if time.time() > config['stop_unix']:
                state['status']='stopped_time_limit'; report(); return
            wave = ledger['waves'][-1] if ledger['waves'] and ledger['waves'][-1]['status'] != 'collected' else None
            if wave is None:
                if ledger['waves'] and not ledger['waves'][-1]['structural_gate_passed']:
                    state['status']='stopped_for_result_review'; report(); return
                if (ledger['waves'] and ledger['waves'][-1].get('last_planned_wave')) or config['budget_usd']-ledger['accounted_cost_usd'] < 0.07:
                    state['status']='complete_budget_limit'; report(); return
                state['status']='preparing'; report()
                ingest(root,config,db)
                wave = prepare_wave(root,config,ledger,db)
                if wave is None:
                    screen_state=json.loads((Path(config['screening_root'])/'status.json').read_text(encoding='utf-8'))
                    if screen_state['status'].startswith('complete'):
                        state['status']='complete_available_candidates'; report(); return
                    if screen_state['status']=='failed':
                        raise RuntimeError('Source screening failed')
                    state['status']='waiting_for_candidates'; report(); time.sleep(30); continue
            if not wave.get('batch_id'):
                state.update(status='submitting',wave=wave['number'],reserved_usd=wave['reserved_usd'])
                report(); submit(root,config,ledger,wave)
            remote=api('GET','/batches/'+wave['batch_id'])
            write_json(root/'waves'/f"{wave['number']:04d}"/'batch.json',remote)
            if remote['status'] in TERMINAL:
                collect(root,ledger,wave,remote)
                state.update(status='collected',batch_id=wave['batch_id'],reserved_usd=0)
                report()
                if config.get('pilot_only'):
                    state['status']='pilot_complete_pending_review'; report(); return
                continue
            state.update(status=remote['status'],batch_id=wave['batch_id'],request_counts=remote.get('request_counts'))
            report(); time.sleep(30)
    except Exception as error:
        if config.get('sizing') == 'measured_final_wave' and 'code=credit_balance_exhausted;' in str(error):
            state.update(status='complete_credit_limit',error=str(error)); report(); return
        state.update(status='stopped_error',error=str(error)); report()
        raise
    finally:
        db.close()
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    run(args.root)
