import hashlib
import json
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from kana2kanji.learn import _do_trainer
from kana2kanji.epoch3_readings import check_series_patch


class Epoch3ReadingsTest(unittest.TestCase):
    def test_only_training_from_epoch_three_uses_patch(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            shard=root/'train_1.pkl'
            d=dict(input=['old'], target=['表記'], context_input=['前<extra_id_0>old<extra_id_1>'], context_phase=[1])
            shard.write_bytes(pickle.dumps(d))
            archive=root/'readings.zip'
            with ZipFile(archive,'w') as z:
                z.writestr(shard.name+'.json',json.dumps(dict(rows=1,sha256=hashlib.sha256(shard.read_bytes()).hexdigest(),edits=[[0,'old','new']])))
            args=(1e-5,(None,None),1,0)
            for epoch,training,expected in [(1,args,'old'),(2,args,'前<extra_id_0>new<extra_id_1>'),(3,args,'new'),(2,None,'前<extra_id_0>old<extra_id_1>')]:
                with patch('kana2kanji.learn.Trainer') as trainer, patch('kana2kanji.learn.TrainingArguments'):
                    _do_trainer(str(shard),Mock(),Mock(),1,train_args=training,epoch_index=epoch,reading_patch=archive)
                    kw=trainer.call_args.kwargs
                    self.assertEqual(kw['train_dataset' if training else 'eval_dataset'].inputs,[expected])
            marker=root/'marker'
            marker.write_text(check_series_patch(marker,archive,2,0))
            self.assertEqual(check_series_patch(marker,archive,2,1),marker.read_text())
            with self.assertRaises(ValueError):
                check_series_patch(marker,None,2,1)
            marker.unlink()
            with self.assertRaises(ValueError):
                check_series_patch(marker,archive,2,1)
