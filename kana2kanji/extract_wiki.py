"""Extract ordered prose from Wikipedia XML, retaining source and exclusions.

Unknown templates and non-prose blocks are excluded conservatively rather
than silently deleting inline content. This is not a MediaWiki renderer.
"""
from argparse import ArgumentParser
import bz2
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import mwparserfromhell as mw
from mwparserfromhell import nodes

from kana2kanji.download_wiki import write_json


SCHEMA = 'blindx-wiki-source-v1'
UNKNOWN = '\ue000'
JAPANESE = re.compile(r'[ぁ-んァ-ヶ一-龯々]')
EXCLUDED_SECTIONS = {'脚注', '注釈', '出典', '参考文献', '関連文献', '外部リンク', '関連項目', '参考資料'}
DISAMBIG = {'aimai', 'disambig', 'disambiguation', '曖昧さ回避', 'hndis', 'geodis'}
PAIRS = {'「': '」', '『': '』', '（': '）', '(': ')', '【': '】', '[': ']'}


def template_name(node):
    return str(node.name).strip().replace('_', ' ').lower().removeprefix('template:')


def render(code):
    result = []
    original = str(code)
    offset = 0
    for node in code.nodes:
        end = offset + len(str(node))
        isolated = (not original[original.rfind('\n', 0, offset) + 1:offset].strip()
                    and not original[end:original.find('\n', end) if '\n' in original[end:] else len(original)].strip())
        unknown = '\n\n' + UNKNOWN + '\n\n' if isolated else UNKNOWN
        offset = end
        if isinstance(node, nodes.Text):
            result.append(str(node))
        elif isinstance(node, nodes.Comment):
            pass
        elif isinstance(node, nodes.HTMLEntity):
            result.append(node.normalize())
        elif isinstance(node, nodes.Wikilink):
            title = str(node.title).strip()
            if re.match(r'(?i)^(?:file|image|ファイル|画像|category|カテゴリ)\s*:', title):
                result.append(unknown)
            else:
                result.append(render(node.text if node.text is not None else node.title))
        elif isinstance(node, nodes.ExternalLink):
            result.append(render(node.title) if node.title is not None else str(node.url))
        elif isinstance(node, nodes.Template):
            name = template_name(node)
            # Only transparent wrappers; no guessed template expansion.
            parameter = ('2' if name in {'lang', '仮リンク'} else
                         '1' if name in {'nowrap', 'nobr', 'small', 'smaller', 'large',
                                         'lang-ja', 'lang-en', 'ruby', 'ルビ', '読み仮名'} else None)
            if name == '仮リンク':
                parameter = '1'
            result.append(render(node.get(parameter).value) if parameter and node.has(parameter) else unknown)
        elif isinstance(node, nodes.Tag):
            tag = str(node.tag).lower().strip()
            if tag in {'ref', 'references'}:
                continue
            if tag == 'br':
                result.append('\n')
            elif tag in {'p', 'div'}:
                result.append('\n\n' + render(node.contents) + '\n\n')
            elif tag in {'b', 'i', 'u', 's', 'strong', 'em', 'span', 'small', 'big', 'sub', 'sup', 'nowiki'}:
                result.append(render(node.contents))
            else:
                result.append(unknown)
        else:
            result.append(UNKNOWN)
    return ''.join(result)


def sentence_spans(text):
    start, closing = 0, []
    for index, char in enumerate(text):
        if char in PAIRS:
            closing.append(PAIRS[char])
        elif closing and char == closing[-1]:
            closing.pop()
        if char in '。！？!?' and not closing and text[index + 1:index + 2] not in '。！？!?':
            raw = text[start:index + 1]
            left = start + len(raw) - len(raw.lstrip())
            if raw.strip():
                yield dict(start=left, end=index + 1, text=raw.strip())
            start = index + 1
    if text[start:].strip():
        raw = text[start:]
        yield dict(start=start + len(raw) - len(raw.lstrip()), end=len(text.rstrip()), text=raw.strip())


def extract_article(wikitext):
    code = mw.parse(wikitext)
    if any(template_name(node) in DISAMBIG for node in code.filter_templates()):
        return [], Counter(disambiguation_article=1)
    paragraphs, excluded = [], Counter()
    heading_path, section_index, block_index = [], 0, 0
    section_nodes = []

    def flush():
        nonlocal block_index
        if not section_nodes:
            return
        if any(title in EXCLUDED_SECTIONS for _, title in heading_path):
            excluded['reference_section'] += 1
            section_nodes.clear()
            return
        # Parse whole sections before separating blank lines: template/table
        # internals must not be mistaken for prose paragraphs.
        rendered = render(mw.wikicode.Wikicode(list(section_nodes)))
        section_nodes.clear()
        for raw in re.split(r'\n[ \t]*\n+', rendered):
            if not raw.strip():
                continue
            current_block = block_index
            block_index += 1
            reason = None
            if UNKNOWN in raw:
                reason = 'unresolved_template_or_nonprose_markup'
            elif re.search(r'^\s*[*#;:|!]|^\s*\{\|', raw, re.M):
                reason = 'list_table_or_indentation'
            elif re.search(r'\{\{|\}\}|\[\[|\]\]|<extra_id_|__[A-Z_]+__', raw):
                reason = 'residual_markup'
            elif not JAPANESE.search(raw) or not re.search(r'[。！？!?]', raw):
                reason = 'not_japanese_sentence_prose'
            if reason:
                excluded[reason] += 1
                continue
            text = re.sub(r'[\s\u00a0]+', ' ', raw).strip()
            spans = list(sentence_spans(text))
            if spans:
                paragraphs.append(dict(paragraph=len(paragraphs), section=section_index,
                                       section_path=[name for _, name in heading_path],
                                       source_block=current_block, text=text, sentences=spans))

    for node in code.nodes:
        if isinstance(node, nodes.Heading):
            flush()
            section_index += 1
            title = render(node.title).strip()
            while heading_path and heading_path[-1][0] >= node.level:
                heading_path.pop()
            heading_path.append((node.level, title))
        else:
            section_nodes.append(node)
    flush()
    return paragraphs, excluded


def iter_page_elements(stream, chunk_size=65536, max_page_bytes=64 * 1024 * 1024):
    """Parse official MediaWiki exports with a fresh parser for each page.

    Exported wikitext escapes XML delimiters, so literal </page> frames a
    complete article. Preserve the original root namespace declarations.
    Windows Expat builds can limit cumulative input to 2 GiB even on x64;
    clearing ElementTree nodes does not reset that byte counter.
    """
    buffer = b''
    while b'<page>' not in buffer:
        block = stream.read(chunk_size)
        if not block:
            root = ET.fromstring(buffer)  # Also detects truncated headers.
            if root.tag.rsplit('}', 1)[-1] != 'mediawiki' or any(
                    child.tag.rsplit('}', 1)[-1] == 'page' for child in root):
                raise ValueError('Unsupported MediaWiki export framing')
            return
        buffer += block
        if len(buffer) > 1024 * 1024:
            raise ValueError('MediaWiki export header exceeds 1 MiB')
    header, buffer = buffer.split(b'<page>', 1)
    buffer = b'<page>' + buffer
    root_match = re.search(rb'<mediawiki(?:\s[^<>]*?)?>', header)
    if root_match is None:
        raise ValueError('Missing MediaWiki export root')
    opening = root_match.group()
    ET.fromstring(header + b'</mediawiki>')
    end_tag = b'</page>'
    while True:
        end = buffer.find(end_tag)
        if end >= 0:
            end += len(end_tag)
            if end > max_page_bytes:
                raise ValueError('MediaWiki page exceeds bounded parser size')
            root = ET.fromstring(opening + buffer[:end] + b'</mediawiki>')
            if (len(root) != 1 or root[0].tag.rsplit('}', 1)[-1] != 'page'
                    or (root.text or '').strip()):
                raise ValueError('Unexpected content between MediaWiki pages')
            yield root[0]
            buffer = buffer[end:]
            continue
        if len(buffer) > max_page_bytes:
            raise ValueError('MediaWiki page exceeds bounded parser size')
        block = stream.read(chunk_size)
        if not block:
            root = ET.fromstring(opening + buffer)
            if len(root) or (root.text or '').strip():
                raise ValueError('Incomplete MediaWiki page at end of export')
            return
        buffer += block


def iter_pages(path):
    with bz2.open(path, 'rb') as stream:
        for page in iter_page_elements(stream):
            ns = page.tag.partition('}')[0] + '}'
            revision = page.find(ns + 'revision')
            if page.findtext(ns + 'ns') == '0' and page.find(ns + 'redirect') is None and revision is not None:
                if revision.findtext(ns + 'model') == 'wikitext':
                    record = dict(id='jawiki:' + page.findtext(ns + 'id'),
                                  title=page.findtext(ns + 'title'),
                                  revision_id=revision.findtext(ns + 'id'),
                                  timestamp=revision.findtext(ns + 'timestamp'),
                                  wikitext=revision.findtext(ns + 'text') or '')
                    record['revision_url'] = 'https://ja.wikipedia.org/w/index.php?oldid=' + record['revision_id']
                    yield record


def extract_file(source, output, source_url, progress_every=500):
    output.mkdir(parents=True, exist_ok=False)
    counts, excluded = Counter(), Counter()
    started = time.time()
    def progress(status):
        write_json(output / 'status.json', dict(status=status, counts=counts, excluded=excluded,
                                              started_unix=started, updated_unix=time.time()))
    progress('extracting')
    try:
        with gzip.open(output / 'original.jsonl.gz', 'wt', encoding='utf-8', compresslevel=1) as originals, \
             gzip.open(output / 'articles.jsonl.gz', 'wt', encoding='utf-8', compresslevel=1) as articles, \
             (output / 'exclusions.jsonl').open('w', encoding='utf-8') as audit:
            for record in iter_pages(source):
                record.update(schema=SCHEMA, source_dump=source_url)
                originals.write(json.dumps(record, ensure_ascii=False) + '\n')
                counts['source_articles'] += 1
                paragraphs, reasons = extract_article(record['wikitext'])
                excluded.update(reasons)
                if reasons:
                    audit.write(json.dumps(dict(id=record['id'], reasons=reasons), ensure_ascii=False) + '\n')
                if paragraphs:
                    clean = {key: value for key, value in record.items() if key != 'wikitext'}
                    clean['paragraphs'] = paragraphs
                    articles.write(json.dumps(clean, ensure_ascii=False) + '\n')
                    counts['retained_articles'] += 1
                    counts['paragraphs'] += len(paragraphs)
                    counts['sentences'] += sum(len(p['sentences']) for p in paragraphs)
                    counts['paragraphs_with_multiple_sentences'] += sum(len(p['sentences']) > 1 for p in paragraphs)
                else:
                    counts['articles_without_retained_prose'] += 1
                if counts['source_articles'] % progress_every == 0:
                    progress('extracting')
        progress('complete')
    except Exception as error:
        write_json(output / 'failure.json', dict(error=repr(error)))
        progress('failed')
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-url', required=True)
    args = parser.parse_args()
    extract_file(args.source, args.output, args.source_url)


if __name__ == '__main__':
    main()
