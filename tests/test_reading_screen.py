import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kana2kanji.screen_wiki_readings import Screener, screen_file


class ReadingScreenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.screen = Screener()

    def test_nbest_spans_remain_aligned_after_ascii_spaces(self):
        target = '新作の ONE PIECE を東京で発表した。'
        result = self.screen.assess(target)
        for evidence in result['evidence']:
            self.assertEqual(evidence['surface'], target[evidence['start']:evidence['end']])
        self.assertFalse(any(e['kind'] == 'segmentation_context_changes_reading'
                             for e in result['evidence']))

    def test_parenthetical_reading_is_evidence_not_an_automatic_edit(self):
        target = '魔奴狸（まぬけ）が登場した。'
        candidate = self.screen.reader.candidates(target)
        before = candidate['input']
        result = self.screen.assess(target, candidate)
        flags = [e for e in result['evidence'] if e['kind'] == 'source_kana_annotation_disagreement']
        self.assertEqual(len(flags), 1)
        self.assertEqual(flags[0]['surface'], '魔奴狸')
        self.assertEqual(flags[0]['alternatives'], ['まぬけ'])
        self.assertEqual(candidate['input'], before)
        normal = self.screen.assess('東京（とうきょう）に行った。')
        self.assertFalse(any(e['kind'] == 'source_kana_annotation_disagreement'
                             for e in normal['evidence']))

    def test_mixed_kana_annotation_and_named_person(self):
        result = self.screen.assess('「長か岬（ながか・みさき）」という。')
        self.assertTrue(any(e['kind'] == 'source_kana_annotation_disagreement'
                            and e['surface'] == '長か岬' for e in result['evidence']))

    def test_missed_common_word_errors_receive_priority(self):
        for text in ['誕生日プレゼントを買った。', '箱に入らない。',
                     '教育を主としている。', '全国1位になった。']:
            with self.subTest(text=text):
                self.assertGreaterEqual(self.screen.assess(text)['score'], 75)

    def test_common_place_name_alone_does_not_force_api_review(self):
        self.assertLess(self.screen.assess('東京に行った。')['score'], 50)

    def test_stream_output_preserves_context_and_failure(self):
        rows = [dict(id='a', target='誕生日プレゼントを買った。', context=['店に入った。']),
                dict(id='b', target='東京に行った。', context=[]),
                dict(id='c', target='未登録の𠮷を調べる。', context=[])]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'sample.jsonl'
            source.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
            screen_file(source, root / 'out')
            with gzip.open(root/'out/api-candidates.jsonl.gz', 'rt', encoding='utf-8') as stream:
                selected = {r['id']: r for r in map(json.loads, stream)}
            self.assertEqual(selected['a']['context'], rows[0]['context'])
            self.assertNotIn('b', selected)
            self.assertEqual(selected['c']['screening']['priority'], 'high')
            status = json.loads((root/'out/status.json').read_text(encoding='utf-8'))
            self.assertEqual(status['api_calls'], 0)
            self.assertEqual(status['counts']['sentences'], 3)

    def test_article_source_keeps_unreadable_sentences_and_prior_context(self):
        article = dict(id='jawiki:1', title='検証', revision_id='2', revision_url='source',
                       paragraphs=[dict(paragraph=0, sentences=[
                           dict(text='最初の文だ。'), dict(text='未登録の𠮷を調べる。'),
                           dict(text='後続の文だ。')])])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'articles.jsonl'
            source.write_text(json.dumps(article, ensure_ascii=False)+'\n', encoding='utf-8')
            screen_file(source, root/'out', article_source=True)
            with gzip.open(root/'out/api-candidates.jsonl.gz', 'rt', encoding='utf-8') as stream:
                rows = {r['id']: r for r in map(json.loads, stream)}
            row = rows['jawiki:1:0:1']
            self.assertEqual(row['context'], ['最初の文だ。'])
            self.assertTrue(row['split_audit_required'])
            self.assertIsNone(row['mecab_reading'])


if __name__ == '__main__':
    unittest.main()
