"""Content-loss, boundary, reading-form, and provenance regressions."""
import unittest
import gzip
import json
import io
import bz2
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

from kana2kanji.extract_wiki import extract_article, iter_page_elements, iter_pages
from kana2kanji.wiki_readings import Reader, INPUT_CHARACTERS, normalize_reading
from kana2kanji.build_wiki_candidates import make_group
from kana2kanji.audit_wiki_candidates import audit


class WikiRebuildTest(unittest.TestCase):
    def test_page_parsers_preserve_namespaces_text_and_order(self):
        opening = '<mediawiki xmlns="urn:wiki" xmlns:xsi="urn:xsi" xsi:schemaLocation="urn:wiki schema">'
        pages = ''.join('<page><title>記事%d</title><ns>%d</ns><id>%d</id>%s'
                        '<revision><id>9</id><timestamp>2026</timestamp><model>wikitext</model>'
                        '<text>一文。\n\n次の段落。&lt;/page&gt; &amp; 記号。</text>'
                        '</revision></page>' % (i, 1 if i == 2 else 0, i,
                                               '<redirect title="先"/>' if i == 3 else '')
                        for i in range(5))
        document = (opening + '<siteinfo><sitename>Wiki</sitename></siteinfo>' + pages + '</mediawiki>').encode()
        expected = list(ET.fromstring(document))[1:]
        for size in (3, 17, 65536):
            actual = list(iter_page_elements(io.BytesIO(document), chunk_size=size))
            self.assertEqual([ET.tostring(p) for p in actual], [ET.tostring(p) for p in expected])
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / 'source.bz2'
            source.write_bytes(bz2.compress(document))
            rows = list(iter_pages(source))
            self.assertEqual([r['id'] for r in rows], ['jawiki:0', 'jawiki:1', 'jawiki:4'])
            self.assertEqual(rows[0]['wikitext'], '一文。\n\n次の段落。</page> & 記号。')

    def test_page_parser_rejects_truncation_and_malformed_articles(self):
        for document in (b'<mediawiki><page>', b'<mediawiki><page></page>',
                         b'<mediawiki><page><text></page></mediawiki>',
                         b'<mediawiki><page></page><page/></mediawiki>'):
            with self.assertRaises((ET.ParseError, ValueError)):
                list(iter_page_elements(io.BytesIO(document), chunk_size=3))
        with self.assertRaisesRegex(ValueError, 'bounded parser size'):
            list(iter_page_elements(io.BytesIO(b'<mediawiki><page>' + b'x' * 100 +
                                              b'</page></mediawiki>'), max_page_bytes=40))

    def test_template_boundaries_and_reference_sections(self):
        text = ('{{Infobox|x=1}}\n最初の説明です。次の説明です。\n\n'
                '不明な{{unknown|内容}}を含みます。\n\n'
                '別の段落です。<ref>出典の文。</ref>\n'
                '== 参考文献 ==\n本文に入れない文です。\n'
                '=== 小節 ===\nこれも文献です。\n'
                '== 歴史 ==\n[[歴史|過去]]の話です。')
        paragraphs, skipped = extract_article(text)
        self.assertEqual([p['text'] for p in paragraphs],
                         ['最初の説明です。次の説明です。', '別の段落です。', '過去の話です。'])
        self.assertGreater(skipped['unresolved_template_or_nonprose_markup'], 0)
        self.assertEqual(paragraphs[-1]['section_path'], ['歴史'])
        for paragraph in paragraphs:
            for sentence in paragraph['sentences']:
                self.assertEqual(paragraph['text'][sentence['start']:sentence['end']], sentence['text'])

    def test_input_halfwidth_and_numeric_letters(self):
        self.assertEqual(normalize_reading('ＡＰＩ、５０％。「コーヒー」'), 'API､50%｡｢こｰひｰ｣')
        reader = Reader()
        result = reader.candidates('APIで50%増えた。')
        self.assertIn('API', result['input'])
        options = [result['input'], *[v['input'] for v in result['alternatives']]]
        self.assertTrue(any('えｰぴｰあい' in value and 'ごじゅうぱｰせんと' in value for value in options))
        self.assertTrue(all(INPUT_CHARACTERS.fullmatch(value) for value in options))
        for piece in reader.candidates('CMを配信する。')['pieces']:
            self.assertNotIn('こんぴゅｰたみゅｰじっくまがじん', ''.join(piece['options']))

    def test_codes_and_contextual_dates(self):
        reader = Reader()
        date = reader.candidates('4月1日に開始する。')
        self.assertIn('しがつついたち', date['alternatives'][0]['input'])
        code = reader.candidates('番号は007です。')
        self.assertTrue(all('007' in v for v in [code['input'], *[x['input'] for x in code['alternatives']]]))
        decimal = reader.candidates('3.5%増えた。')
        self.assertTrue(any('さんてんごぱｰせんと' in item['input'] for item in decimal['alternatives']))

    def test_multiple_context_no_paragraph_or_future_leak(self):
        paragraphs, _ = extract_article('駅に着いた。雨が降った。傘を開いた。家に帰った。\n\n翌日の朝だ。')
        article = dict(id='jawiki:123', revision_id='456', revision_url='test')
        reader = Reader()
        group = make_group(article, paragraphs[0], 2, reader)
        self.assertEqual([c['text'] for c in group['context']], ['駅に着いた。', '雨が降った。'])
        self.assertNotIn('家に帰った', group['context_input'])
        self.assertEqual(group['target'], '傘を開いた。')
        first = make_group(article, paragraphs[1], 0, reader)
        self.assertIsNone(first['context_input'])
        self.assertEqual(first['split'], group['split'])

    def test_audit_removes_cross_split_context_and_duplicates(self):
        def group(identifier, target, split='train', context=None):
            return dict(id=identifier, target=target, split=split, input='よみ｡', alternatives=[],
                        sentence=1, context=context or [])
        rows = [group('a', '共有する文。'), group('b', '共有する文。', 'test'),
                group('c', '文脈から漏れる文。'),
                group('d', '評価側の文。', 'val', [dict(sentence=0, text='文脈から漏れる文。')]),
                group('e', '残す文。'), group('f', '残す文。')]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'groups.gz'
            with gzip.open(source, 'wt', encoding='utf-8') as stream:
                for row in rows:
                    stream.write(json.dumps(row) + '\n')
            audit([source], root / 'audit')
            with gzip.open(root / 'audit' / 'train.groups.jsonl.gz', 'rt', encoding='utf-8') as stream:
                output = [json.loads(line) for line in stream]
            self.assertEqual([row['id'] for row in output], ['e'])
            counts = json.loads((root / 'audit' / 'manifest.json').read_text())['counts']
            self.assertEqual(counts['excluded_cross_split_target_or_context'], 4)
            self.assertEqual(counts['excluded_duplicate_group'], 1)


if __name__ == '__main__':
    unittest.main()
