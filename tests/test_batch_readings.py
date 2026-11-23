import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kana2kanji.batch_wiki_readings import complete_gzip_lines, connect, prepare_wave, collect, submit
from kana2kanji.reading_output_review import fold_latin, literal_flags, review_result


class BatchReadingsTest(unittest.TestCase):
    def test_accent_folding_preserves_ascii_spelling_and_symbol_identity(self):
        self.assertEqual(fold_latin('Julián ＡＰＩ pe\u030dh ā ℃ ① が'), 'Julian API peh a ℃ ① が')
        self.assertEqual(literal_flags('Juliánの本。', 'Julianのほん｡'), [])
        self.assertEqual(literal_flags('Juliánの本。', 'Julinのほん｡'), ['letters_changed'])
        self.assertIn('letters_changed', literal_flags('API。', 'えｰぴｰあい｡'))
        self.assertEqual(literal_flags('℃。', 'ど｡'), [])

    def test_bad_alternative_does_not_discard_primary(self):
        checked = review_result('Écoleの本。', dict(primary='Écoleのほん｡',
                                alternatives=['漢字', 'Ecoleのほん｡'], uncertain=False))
        self.assertEqual(checked['normalized_primary'], 'Ecoleのほん｡')
        self.assertEqual(checked['rejected_alternatives'], ['漢字'])
        self.assertEqual(checked['normalized_alternatives'], [])
        self.assertEqual(checked['issues'], [])

    def test_changed_digits_truncation_and_uncertainty_are_quarantined(self):
        for target, primary, uncertain, reason in [
            ('1日です。', 'ついたちです｡', False, 'digits_changed'),
            ('第二です。', 'だい2です｡', False, 'digits_changed'),
            ('文。次の文。', 'ぶん｡', False, 'punctuation_changed'),
            ('固有名。', 'こゆうめい｡', True, None),
            ('文。', '', False, 'normalization_failed')]:
            checked = review_result(target, dict(primary=primary, alternatives=[], uncertain=uncertain))
            self.assertEqual(checked['disposition'], 'quarantined')
            if reason:
                self.assertIn(reason, checked['issues'])

    def test_repeated_katakana_cannot_hide_omission(self):
        flags = literal_flags('クレルモンとクレルモン。', 'くれるもんとくれもん｡')
        self.assertEqual(flags, ['katakana_changed:クレルモン'])

    def test_review_pilot_retains_budget_and_new_instructions(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); db=connect(root)
            for i in range(1010):
                row=dict(id=str(i),article_id=str(i),title='見出し',target='文。',context=[],screening=dict(score=85))
                db.execute('INSERT INTO queue VALUES (?,?,?,?,?,NULL)',(str(i),str(i),85,str(i),json.dumps(row)))
            db.commit()
            ledger=dict(waves=[dict(number=0,accounted_cost_usd=1)],accounted_cost_usd=1)
            wave=prepare_wave(root,dict(budget_usd=163,review_pilot_wave=1),ledger,db)
            self.assertEqual(wave['sentences'],1000)
            request=json.loads((root/'waves/0001/input.jsonl').read_text(encoding='utf-8').splitlines()[0])
            self.assertIn('Julián',request['body']['instructions'])
            db.close()

    def test_active_gzip_prefix_returns_only_complete_json_records(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'active.gz'
            raw=gzip.compress(b'{"id":1}\n{"id":2}\n')
            p.write_bytes(raw)
            self.assertEqual(list(complete_gzip_lines(p,len(raw)-8)), [{'id':1},{'id':2}])

    def test_reservations_include_maximum_output_and_previous_cost(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); db=connect(root)
            for i in range(32):
                row=dict(id=str(i),article_id=str(i),title='見出し',target='誕生日です。',context=[],screening=dict(score=85))
                db.execute('INSERT INTO queue VALUES (?,?,?,?,?,NULL)',(str(i),str(i),85,str(i),json.dumps(row)))
            db.commit()
            ledger=dict(waves=[],accounted_cost_usd=0.95)
            wave=prepare_wave(root,dict(budget_usd=1.0),ledger,db)
            self.assertIsNotNone(wave)
            self.assertLessEqual(0.95+wave['reserved_usd'],1.0)
            self.assertLess(wave['sentences'],32)
            self.assertGreaterEqual(wave['reserved_usd'],wave['requests']*6000*5/1e6)
            db.close()

    def test_ambiguous_post_is_never_repeated(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'Ambiguous'):
                submit(Path(tmp),{}, {},dict(number=0,status='submission_intent'))

    def test_out_of_order_results_use_ids_and_missing_usage_stays_reserved(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); d=root/'waves/0000'; d.mkdir(parents=True)
            mapping=[dict(custom_id='a',rows=[dict(id='first',target='文。')],reserved_usd=0.05,input_token_bound=10000,max_output_tokens=6000),
                     dict(custom_id='b',rows=[dict(id='second',target='文。')],reserved_usd=0.05,input_token_bound=10000,max_output_tokens=6000)]
            (d/'mapping.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in mapping),encoding='utf-8')
            result=dict(items=[dict(id='second',primary='ぶん｡',alternatives=[],uncertain=False,note='')])
            response=dict(status='completed',usage=dict(input_tokens=100,output_tokens=100),
                          output=[dict(content=[dict(type='output_text',text=json.dumps(result))])])
            (d/'output.jsonl').write_text(json.dumps(dict(custom_id='b',response=dict(status_code=200,body=response),error=None))+'\n',encoding='utf-8')
            wave=dict(number=0); ledger=dict(waves=[wave],accounted_cost_usd=0)
            passed=collect(root,ledger,wave,dict(status='completed',output_file_id='existing'))
            self.assertFalse(passed)
            self.assertAlmostEqual(ledger['accounted_cost_usd'],0.0506)
            saved=json.loads((d/'validated.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(saved['id'],'second')


if __name__=='__main__':
    unittest.main()
