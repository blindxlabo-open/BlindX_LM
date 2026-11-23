"""Run source extraction, grouped reading generation, and corpus-wide audit.

The downloader is an independent resumable process. This worker consumes
only checksum-verified source shards and publishes status files throughout.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from kana2kanji.download_wiki import write_json
from kana2kanji.extract_wiki import extract_file
from kana2kanji.build_wiki_candidates import build
from kana2kanji.audit_wiki_candidates import audit


def process(root, filename, checksum, reading_workers=1):
    state_path = root / 'download-status' / (filename + '.json')
    deadline = time.monotonic() + 12 * 3600
    while True:
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if state.get('phase') == 'verified':
            if state['expected_sha1'] != checksum:
                raise ValueError('Pinned checksum changed')
            break
        manifest = json.loads((root / 'download-manifest.json').read_text())
        if state.get('phase') == 'failed' or manifest['status'] == 'failed' or time.monotonic() > deadline:
            raise RuntimeError(f'Download failed or timed out: {filename}')
        time.sleep(10)
    part = root / 'parts' / filename.removesuffix('.xml.bz2')
    part.mkdir(parents=True, exist_ok=True)
    source, candidates = part / 'source', part / 'candidates'
    if not source.exists():
        extract_file(root / 'downloads' / filename, source, state['url'])
    if json.loads((source / 'status.json').read_text())['status'] != 'complete':
        raise RuntimeError(f'Incomplete extraction preserved for investigation: {source}')
    if not candidates.exists():
        build(source / 'articles.jsonl.gz', candidates, workers=reading_workers)
    if json.loads((candidates / 'status.json').read_text())['status'] != 'complete_pending_audit':
        raise RuntimeError(f'Incomplete candidates preserved for investigation: {candidates}')
    return candidates / 'groups.jsonl.gz'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--reading-workers', type=int, choices=range(1,17), help='Reading processes per active shard (default: share 16 across shard workers)')
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error('Workers must be 1..4')
    reading_workers = args.reading_workers or 16 // args.workers
    root = args.root
    manifest = json.loads((root / 'download-manifest.json').read_text())
    state = dict(status='extracting_and_generating', started_unix=time.time(),
                 files=list(manifest['files']), completed_parts=[], workers=args.workers, reading_workers=reading_workers)
    def report():
        state['updated_unix'] = time.time()
        write_json(root / 'rebuild-status.json', state)
    report()
    try:
        paths = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process, root, name, checksum, reading_workers) for name, checksum in manifest['files'].items()]
            for future in futures:
                path = future.result()
                paths.append(path)
                state['completed_parts'].append(str(path.parent.parent.name))
                report()
        state['status'] = 'auditing'
        report()
        audit(paths, root / 'dataset', workers=16)
        state['status'] = 'complete_pending_reading_review'
        report()
    except Exception as error:
        state.update(status='failed', error=repr(error))
        report()
        raise


if __name__ == '__main__':
    main()
