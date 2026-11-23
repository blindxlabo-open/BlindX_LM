"""Corpus-wide overlap audit partitioned by digest, preserving source order."""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import time

from kana2kanji.audit_wiki_candidates import BITS, finish_manifest, text_hash
from kana2kanji.download_wiki import write_json
from kana2kanji.wiki_readings import INPUT_CHARACTERS

BLOCK = 1024
POST = struct.Struct("<32sQB")
GROUP = struct.Struct("<32sQ")


def batches(paths):
    def lines():
        for path in paths:
            with gzip.open(path, "rb") as stream:
                yield from stream
    source = lines()
    while batch := list(islice(source, BLOCK)):
        yield batch


def ordered(pool, func, tasks, workers):
    tasks = iter(tasks)
    pending = deque(pool.submit(func, *task) for task in islice(tasks, 2 * workers))
    while pending:
        yield pending.popleft().result()
        task = next(tasks, None)
        if task is not None:
            pending.append(pool.submit(func, *task))


def postings(start, batch, shards):
    texts = [bytearray() for _ in range(shards)]
    keys = [bytearray() for _ in range(shards)]
    for row, line in enumerate(batch, start):
        group = json.loads(line)
        bit = BITS[group["split"]]
        for value in [group["input"], *[alt["input"] for alt in group["alternatives"]]]:
            if not value or not INPUT_CHARACTERS.fullmatch(value):
                raise ValueError(f"Invalid input characters in {group['id']}")
        if any(item["sentence"] >= group["sentence"] for item in group["context"]):
            raise ValueError(f"Future context in {group['id']}")
        hashes = [text_hash(group["target"]), *[text_hash(item["text"]) for item in group["context"]]]
        for digest in set(hashes):
            texts[digest[0] % shards].extend(POST.pack(digest, row, bit))
        key = hashlib.sha256(b"".join(hashes)).digest()
        keys[key[0] % shards].extend(GROUP.pack(key, row))
    return len(batch), texts, keys


def records(path, layout):
    with path.open("rb") as source:
        while data := source.read(layout.size * 32768):
            yield from layout.iter_unpack(data)


def check_shard(folder, shard, total):
    size = (total + 7) // 8
    cross = bytearray(size)
    duplicates = bytearray(size)
    source = folder / f"texts-{shard}"
    masks = {}
    for digest, _, bit in records(source, POST):
        masks[digest] = masks.get(digest, 0) | bit
    overlaps = {digest for digest, mask in masks.items() if mask not in (1, 2, 4)}
    del masks
    if overlaps:
        for digest, row, _ in records(source, POST):
            if digest in overlaps:
                cross[row // 8] |= 1 << (row % 8)
    seen = set()
    for key, row in records(folder / f"keys-{shard}", GROUP):
        if key in seen:
            duplicates[row // 8] |= 1 << (row % 8)
        else:
            seen.add(key)
    return len(overlaps), cross, duplicates


def publish_block(batch, cross, duplicates):
    counts = Counter()
    streams = {s: bytearray() for s in BITS}
    for i, line in enumerate(batch):
        flag = 1 << (i % 8)
        if cross[i // 8] & flag:
            counts["excluded_cross_split_target_or_context"] += 1
        elif duplicates[i // 8] & flag:
            counts["excluded_duplicate_group"] += 1
        else:
            group = json.loads(line)
            split = group["split"]
            streams[split].extend((json.dumps(group, ensure_ascii=False) + "\n").encode())
            counts["published_groups"] += 1
            counts["published_" + split] += 1
            counts["published_alternatives"] += len(group["alternatives"])
            counts["published_with_context"] += bool(group["context"])
            counts["published_with_multiple_context_sentences"] += len(group["context"]) > 1
    return counts, {s: gzip.compress(data, compresslevel=1, mtime=0) for s, data in streams.items() if data}


def audit_parallel(paths, output, workers):
    paths = tuple(paths)
    counts = Counter()
    started = time.time()
    output.mkdir(parents=True, exist_ok=False)

    def progress(phase):
        write_json(output / "status.json", dict(status=phase, workers=workers, counts=counts,
                   started_unix=started, updated_unix=time.time()))

    try:
        progress("indexing_overlap")
        with TemporaryDirectory(dir=output) as temp, ProcessPoolExecutor(max_workers=workers) as pool:
            folder = Path(temp)
            with ExitStack() as files:
                writers = [[files.enter_context((folder / f"{name}-{i}").open("wb"))
                            for i in range(workers)] for name in ("texts", "keys")]
                tasks = ((i * BLOCK, batch, workers) for i, batch in enumerate(batches(paths)))
                for n, texts, keys in ordered(pool, postings, tasks, workers):
                    for streams, chunks in zip(writers, (texts, keys)):
                        for stream, chunk in zip(streams, chunks):
                            stream.write(chunk)
                    counts["examined_groups"] += n
                    if counts["examined_groups"] % (16 * BLOCK) == 0:
                        progress("indexing_overlap")
            progress("checking_overlap")
            total = counts["examined_groups"]
            cross_bits = duplicate_bits = 0
            for overlaps, cross, dup in ordered(pool, check_shard, ((folder, i, total) for i in range(workers)), workers):
                counts["texts_occurring_across_splits"] += overlaps
                cross_bits |= int.from_bytes(cross, "little")
                duplicate_bits |= int.from_bytes(dup, "little")
            size = (total + 7) // 8
            cross = cross_bits.to_bytes(size, "little")
            dup = duplicate_bits.to_bytes(size, "little")
            progress("filtering_overlap")
            with ExitStack() as files:
                outputs = {s: files.enter_context((output / f"{s}.groups.jsonl.gz").open("wb")) for s in BITS}
                tasks = ((batch, cross[i*BLOCK//8:(i+1)*BLOCK//8], dup[i*BLOCK//8:(i+1)*BLOCK//8])
                         for i, batch in enumerate(batches(paths)))
                for i, (stats, compressed) in enumerate(ordered(pool, publish_block, tasks, workers)):
                    counts.update(stats)
                    for split, data in compressed.items():
                        outputs[split].write(data)
                    if i % 16 == 0:
                        progress("filtering_overlap")
                for stream in outputs.values():
                    if stream.tell() == 0:
                        stream.write(gzip.compress(b"", mtime=0))
        if total != sum(counts[k] for k in ("published_groups", "excluded_duplicate_group", "excluded_cross_split_target_or_context")):
            raise ValueError("Audit row accounting mismatch")
        finish_manifest(output, counts, started)
        progress("complete_pending_reading_review")
    except Exception as error:
        write_json(output / "failure.json", dict(error=repr(error)))
        progress("failed")
        raise
