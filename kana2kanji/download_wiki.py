"""Download a pinned Japanese Wikipedia snapshot with resume and SHA-1 checks."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for attempt in range(50):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.1)


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha1').hexdigest()


def download(root, date, filename, expected):
    destination = root / 'downloads' / filename
    partial = destination.with_suffix(destination.suffix + '.part')
    status = root / 'download-status' / (filename + '.json')
    url = f'https://dumps.wikimedia.org/jawiki/{date}/{filename}'
    state = dict(file=filename, url=url, expected_sha1=expected)
    def report(phase, **values):
        state.update(values, phase=phase, updated_unix=time.time())
        write_json(status, state)
    if destination.exists():
        if digest(destination) != expected:
            raise ValueError(f'Existing file checksum mismatch: {destination}')
        report('verified', bytes=destination.stat().st_size)
        return state
    for attempt in range(1, 9):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {'User-Agent': 'BlindX-corpus-rebuild/0.1'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        try:
            report('downloading', bytes=offset, attempt=attempt)
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                content_range = response.headers.get('Content-Range', '')
                if offset:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', content_range)
                    if response.status != 206 or match is None or int(match[1]) != offset:
                        raise ValueError(f'Invalid resume response: {response.status} {content_range}')
                    total = int(match[3])
                else:
                    total = int(response.headers.get('Content-Length', '0'))
                last_report = 0
                with partial.open('ab' if offset else 'wb') as output:
                    while block := response.read(1024 * 1024):
                        output.write(block)
                        offset += len(block)
                        if time.monotonic() - last_report > 5:
                            output.flush()
                            report('downloading', bytes=offset, total_bytes=total)
                            last_report = time.monotonic()
                if total and offset != total:
                    raise OSError(f'Incomplete response: {offset}/{total}')
            break
        except (OSError, TimeoutError) as error:
            report('retrying', bytes=partial.stat().st_size if partial.exists() else 0, error=str(error))
            if attempt == 8:
                raise
            time.sleep(min(5 * attempt, 30))
    report('verifying', bytes=partial.stat().st_size)
    actual = digest(partial)
    if actual != expected:
        report('failed', actual_sha1=actual, error='Checksum mismatch; partial file preserved')
        raise ValueError(f'Checksum mismatch: {filename}')
    partial.rename(destination)
    report('verified', actual_sha1=actual)
    print(json.dumps(state, ensure_ascii=False), flush=True)
    return state


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--date', default='20261101')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if not re.fullmatch(r'\d{8}', args.date) or not 1 <= args.workers <= 4:
        parser.error('Invalid snapshot date or workers (1..4)')
    root = args.output
    for directory in ('downloads', 'download-status'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf'jawiki-{args.date}-pages-articles-multistream\d+\.xml-p\d+p\d+\.bz2')
    files = []
    for line in (root / 'source-sha1sums.txt').read_text().splitlines():
        checksum, filename = line.split()
        if pattern.fullmatch(filename):
            if not re.fullmatch('[0-9a-f]{40}', checksum):
                raise ValueError('Invalid source checksum')
            files.append((filename, checksum))
    if not files:
        raise ValueError('No matching source shards in checksum manifest')
    manifest = dict(snapshot=args.date, status='downloading', files=dict(files), started_unix=time.time())
    write_json(root / 'download-manifest.json', manifest)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda item: download(root, args.date, *item), files))
        manifest['status'] = 'verified'
    except Exception as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        manifest['updated_unix'] = time.time()
        write_json(root / 'download-manifest.json', manifest)


if __name__ == '__main__':
    main()
